from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from stocks.alerts import channel_name, deliver, format_alert
from stocks.config import get_settings
from stocks.features import FEATURE_VERSION
from stocks.indices import INDEX_SYMBOLS
from stocks.market_hours import US_EASTERN, current_market_phase, next_regular_open, phase_badge_color
from stocks.model import MIN_TRAIN_SAMPLES
from stocks.models import ScanRequest
from stocks.tickers import parse_watchlist
from stocks.scanner import run_scan
from stocks.storage import Storage
from stocks.timeutil import parse_ts
from stocks.training import evaluate_and_fit, gate_summary, save_candidate, stored_model_passes
from stocks.tradingview import DISPLAY_REGEX, tradingview_url

st.set_page_config(
    page_title="Stock Screening Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Persistence helpers ──────────────────────────────────────────────────────

PREFS_PATH = Path("data/app_preferences.json")

DEFAULT_WATCHLIST = "AAPL\nMSFT\nNVDA\nTSLA\nAMD"


def _load_prefs() -> dict:
    if PREFS_PATH.exists():
        try:
            return json.loads(PREFS_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_prefs(d: dict) -> None:
    prefs = _load_prefs()
    prefs.update(d)
    PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREFS_PATH.write_text(json.dumps(prefs, indent=2))


# ── Session state init ───────────────────────────────────────────────────────

def _init_state() -> None:
    prefs = _load_prefs()
    defaults = {
        "watchlist_raw": prefs.get("watchlist_raw", DEFAULT_WATCHLIST),
        "min_dollar_volume_m": prefs.get("min_dollar_volume_m", 5.0),
        "auto_refresh": prefs.get("auto_refresh", False),
        "refresh_seconds": prefs.get("refresh_seconds", 60),
        "allow_offhours": prefs.get("allow_offhours", False),
        "alerts_enabled": prefs.get("alerts_enabled", True),
        "alert_webhook": prefs.get("alert_webhook", ""),
        "auto_refresh_count_last": 0,
        "quotes_auto_refresh_count_last": 0,
        "paper_dialog_open": False,
        "paper_flash": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ── Signal color ─────────────────────────────────────────────────────────────

SIGNAL_COLORS = {
    "STRONG_BUY": "🟢",
    "BUY_CANDIDATE": "🔵",
    "WATCH_ONLY": "🟡",
    "AVOID": "⚫",
    "SHORT_CANDIDATE": "🟠",
    "STRONG_SHORT": "🔴",
}


def _signal_badge(signal: str) -> str:
    return f"{SIGNAL_COLORS.get(signal, '⚫')} {signal}"


def _tv_link_column(label: str = "Ticker"):
    """Ticker column rendered as a TradingView chart link (opens in a new tab).
    Pair with ``_tv_links`` on the column's values."""
    return st.column_config.LinkColumn(
        label, display_text=DISPLAY_REGEX,
        help="Click to open the chart in TradingView",
    )


def _tv_links(col: pd.Series) -> pd.Series:
    return col.map(lambda t: tradingview_url(t) if isinstance(t, str) and t else t)


# ── Market index header strip ────────────────────────────────────────────────

def _quote_cache_bucket() -> str:
    """Cache key for the price caches below. Streamlit reruns the whole script on
    every widget interaction; this lets a cached price live 30s in regular hours
    but a full hour otherwise, when prices barely move and a refetch is a wasted
    API hit."""
    now = datetime.now(US_EASTERN)
    if current_market_phase(now) == "REGULAR":
        return f"rt-{int(now.timestamp() // 30)}"
    return f"off-{now:%Y%m%d%H}"


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def _index_quotes_cached(bucket: str) -> list:
    """Index levels for the page header, refetched once per ``bucket``.
    Failures return [] and are cached too — an outage must not re-hit the API
    on every rerun."""
    from stocks.indices import fetch_index_quotes
    try:
        return [q.model_dump() for q in fetch_index_quotes()]
    except Exception:
        return []


def _render_index_metrics(cols) -> None:
    """Render one st.metric per index — current level, with points and percent
    up/down as the delta. Streamlit colors the delta green/red from its sign."""
    quotes = {q["ticker"]: q for q in _index_quotes_cached(_quote_cache_bucket())}
    for col, (sym, label) in zip(cols, INDEX_SYMBOLS):
        q = quotes.get(sym)
        if not q or q.get("last") is None:
            col.metric(label, "—", help="Index data unavailable")
            continue
        last, prev = q["last"], q.get("prev_close")
        delta = None
        if prev:
            delta = f"{last - prev:+,.2f} ({q['change_pct']:+.2f}%)"
        col.metric(label, f"{last:,.2f}", delta=delta)


def _page_header(title: str) -> None:
    """Page H1 with the index strip on the same row."""
    head_title, *head_idx = st.columns(
        [3] + [1] * len(INDEX_SYMBOLS), vertical_alignment="bottom"
    )
    with head_title:
        st.title(title)
    _render_index_metrics(head_idx)


# ── Paper trading ────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _position_quotes_cached(tickers: tuple, bucket: str) -> list:
    """Live prices for held tickers, cached like the index strip so mark-to-market
    doesn't re-hit Yahoo on every rerun. Takes a tuple — cache keys must hash."""
    from stocks.paper import fetch_position_quotes
    try:
        return [q.model_dump() for q in fetch_position_quotes(list(tickers))]
    except Exception:
        return []


def _last_prices(tickers) -> dict:
    """{ticker: last} for the given tickers, empty on any fetch failure."""
    unique = tuple(sorted({str(t).upper() for t in tickers if t}))
    return {q["ticker"]: q["last"] for q in _position_quotes_cached(unique, _quote_cache_bucket())}


def _fnum(v, fmt: str = "{:,.2f}", dash: str = "—") -> str:
    """Format a possibly-missing number without blowing up on None/NaN."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    if f != f:  # NaN
        return dash
    return fmt.format(f)


def _dialog_open() -> None:
    """Auto-refresh reruns the whole script and would tear down an open modal,
    losing whatever the user has typed. Suppress it while a ticket is up."""
    st.session_state.paper_dialog_open = True


def _dialog_done() -> None:
    st.session_state.paper_dialog_open = False


@st.dialog("Order Ticket")
def _dialog_order_ticket(sel: dict, direction: int) -> None:
    """Place a paper order, prefilled from the scanner's suggested levels."""
    from stocks.paper import position_cost
    from stocks.signals import trade_levels

    ticker = str(sel.get("ticker", ""))
    side_label = "Buy" if direction > 0 else "Sell / Short"
    st.markdown(f"**{side_label} {ticker}**")

    suggested = sel.get("suggested_entry") or sel.get("last") or 0.0
    c1, c2 = st.columns(2)
    qty = c1.number_input("Quantity (shares)", min_value=1, step=1, value=100, key="ot_qty")
    entry = c2.number_input(
        "Entry price", min_value=0.01, format="%.2f",
        value=float(suggested) if suggested else 0.01, key="ot_entry",
    )

    # Re-derive stop/target from the same ATR math the scanner used, so changing
    # the entry keeps the levels coherent instead of stranding the suggestion.
    atr14 = sel.get("atr14")
    levels = trade_levels("LONG" if direction > 0 else "SHORT", entry, atr14)
    def_stop = levels.get("suggested_stop") or sel.get("suggested_stop") or 0.0
    def_target = levels.get("suggested_target") or sel.get("suggested_target") or 0.0

    c3, c4 = st.columns(2)
    stop = c3.number_input("Stop price (0 = none)", min_value=0.0, format="%.2f",
                           value=float(def_stop or 0.0), key="ot_stop")
    target = c4.number_input("Target price (0 = none)", min_value=0.0, format="%.2f",
                             value=float(def_target or 0.0), key="ot_target")

    equity = st.session_state.get("paper_equity", 0.0) or 0.0
    risk = abs(entry - stop) * qty if stop else 0.0
    reward = abs(target - entry) * qty if target else 0.0
    cost = position_cost(qty, entry)

    m1, m2, m3 = st.columns(3)
    m1.metric("Position cost", f"${cost:,.2f}")
    m2.metric(
        "Risk", f"${risk:,.2f}" if stop else "—",
        help=f"{risk / equity * 100:.2f}% of equity" if stop and equity else None,
    )
    m3.metric("R:R", f"{reward / risk:.2f}" if risk else "—")
    if stop and equity:
        st.caption(f"Risking {risk / equity * 100:.2f}% of ${equity:,.2f} equity.")

    # A stop on the wrong side isn't a stop — it would fill instantly.
    bad_stop = bool(stop) and (
        (direction > 0 and stop >= entry) or (direction < 0 and stop <= entry)
    )
    if bad_stop:
        side = "below" if direction > 0 else "above"
        st.error(f"Stop must be {side} the entry for a {side_label.lower()}.")

    notes = st.text_input("Notes", key="ot_notes")

    b1, b2 = st.columns(2)
    if b1.button("Cancel", use_container_width=True, key="ot_cancel"):
        _dialog_done()
        st.rerun()
    if b2.button("Place Order", type="primary", use_container_width=True,
                 disabled=bad_stop, key="ot_place"):
        st.session_state.paper_storage.open_paper_position(
            ticker=ticker, direction=direction, qty=int(qty), price=float(entry),
            stop=float(stop) or None, target=float(target) or None,
            signal=str(sel.get("trade_signal") or ""), notes=notes,
        )
        _dialog_done()
        st.session_state.paper_flash = (
            f"{side_label} {int(qty)} {ticker} @ {entry:,.2f} — position opened."
        )
        st.rerun()


@st.dialog("Add to Position")
def _dialog_add_to_position(position: dict, last) -> None:
    """Scale into an open position and preview the new average cost."""
    from stocks.paper import scale_in

    ticker = position["ticker"]
    direction = int(position["direction"])
    side = "LONG" if direction > 0 else "SHORT"
    st.markdown(
        f"**Add to {ticker} ({side})** — holding {int(position['qty'])} sh "
        f"@ {position['avg_entry']:,.2f}"
    )

    c1, c2 = st.columns(2)
    qty = c1.number_input("Add quantity", min_value=1, step=1, value=50, key="add_qty")
    price = c2.number_input(
        "Fill price", min_value=0.01, format="%.2f",
        value=float(last) if last else float(position["avg_entry"]), key="add_price",
    )

    new_qty, new_avg = scale_in(
        int(position["qty"]), float(position["avg_entry"]), int(qty), float(price)
    )
    m1, m2 = st.columns(2)
    m1.metric("New size", f"{new_qty:,} sh")
    m2.metric("New avg cost", f"{new_avg:,.2f}",
              delta=f"{new_avg - float(position['avg_entry']):+,.2f}",
              delta_color="off")

    notes = st.text_input("Notes", key="add_notes")

    b1, b2 = st.columns(2)
    if b1.button("Cancel", use_container_width=True, key="add_cancel"):
        _dialog_done()
        st.rerun()
    if b2.button("Add", type="primary", use_container_width=True, key="add_go"):
        st.session_state.paper_storage.add_to_paper_position(
            int(position["id"]), int(qty), float(price), notes
        )
        _dialog_done()
        st.session_state.paper_flash = (
            f"Added {int(qty)} {ticker} @ {price:,.2f} — now {new_qty:,} sh @ {new_avg:,.2f}."
        )
        st.rerun()


@st.dialog("Close Position")
def _dialog_close_position(position: dict, last) -> None:
    """Close all or part of a position, previewing the P&L before committing."""
    from stocks.paper import position_r_multiple, realized_pnl

    ticker = position["ticker"]
    direction = int(position["direction"])
    open_qty = int(position["qty"])
    avg = float(position["avg_entry"])
    st.markdown(f"**Close {ticker}** — {open_qty} sh @ {avg:,.2f}")

    c1, c2 = st.columns(2)
    qty = c1.number_input("Quantity to close", min_value=1, max_value=open_qty,
                          step=1, value=open_qty, key="cl_qty")
    price = c2.number_input("Exit price", min_value=0.01, format="%.2f",
                            value=float(last) if last else avg, key="cl_price")

    pnl = realized_pnl(direction, avg, float(price), int(qty))
    r = position_r_multiple(direction, avg, float(price), position.get("stop_price"))
    m1, m2, m3 = st.columns(3)
    m1.metric("Realized P&L", f"${pnl:,.2f}", delta=f"{pnl:+,.2f}")
    m2.metric("R multiple", f"{r:+.2f}R" if r is not None else "—")
    m3.metric("Remaining", f"{open_qty - int(qty):,} sh")
    if int(qty) < open_qty:
        st.caption("Partial close — the position stays open with the remaining shares.")

    notes = st.text_input("Notes", key="cl_notes")

    b1, b2 = st.columns(2)
    if b1.button("Cancel", use_container_width=True, key="cl_cancel"):
        _dialog_done()
        st.rerun()
    if b2.button("Close Position", type="primary", use_container_width=True, key="cl_go"):
        st.session_state.paper_storage.close_paper_position(
            int(position["id"]), int(qty), float(price), notes
        )
        _dialog_done()
        st.session_state.paper_flash = (
            f"Closed {int(qty)} {ticker} @ {price:,.2f} — P&L ${pnl:,.2f}."
        )
        st.rerun()


def _render_paper_tab(storage: Storage) -> None:
    """Account equity, open positions marked to market, and the trade history."""
    from stocks.paper import pnl_pct, position_r_multiple, unrealized_pnl

    account = storage.paper_account()
    open_positions = storage.load_paper_positions("open")

    marks = _last_prices([p["ticker"] for p in open_positions])
    open_pnl = 0.0
    exposure = 0.0
    for p in open_positions:
        mark = marks.get(p["ticker"]) or p["avg_entry"]
        open_pnl += unrealized_pnl(
            int(p["direction"]), float(p["avg_entry"]), float(mark), int(p["qty"])
        )
        exposure += float(mark) * int(p["qty"])

    total = account["equity"] + open_pnl
    start = account["starting_equity"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Starting equity", f"${start:,.2f}")
    k2.metric("Realized P&L", f"${account['realized_pnl']:,.2f}",
              delta=f"{account['realized_pnl']:+,.2f}")
    k3.metric("Open P&L", f"${open_pnl:,.2f}", delta=f"{open_pnl:+,.2f}")
    k4.metric("Total equity", f"${total:,.2f}",
              delta=f"{(total - start) / start * 100:+.2f}%" if start else None)
    k5.metric("Exposure", f"${exposure:,.2f}",
              help="Market value of open positions at the current mark")

    st.subheader("Open Positions")
    if not open_positions:
        st.info("No open positions. Select a row in the Results tab and click Buy or Sell/Short.")
    else:
        rows = []
        for p in open_positions:
            direction = int(p["direction"])
            avg = float(p["avg_entry"])
            qty = int(p["qty"])
            mark = marks.get(p["ticker"])
            mark_px = float(mark) if mark else avg
            rows.append({
                "id": p["id"],
                "ticker": p["ticker"],
                "side": "LONG" if direction > 0 else "SHORT",
                "qty": qty,
                "avg_entry": avg,
                "mark": mark_px if mark else None,
                "stop": p.get("stop_price"),
                "target": p.get("target_price"),
                "open_pnl": unrealized_pnl(direction, avg, mark_px, qty),
                "pnl_pct": pnl_pct(direction, avg, mark_px),
                "R": position_r_multiple(direction, avg, mark_px, p.get("stop_price")),
                "realized": p.get("realized_pnl") or 0.0,
                "opened_at": p.get("opened_at"),
            })
        pos_df = pd.DataFrame(rows)

        def _pnl_row(row):
            try:
                v = float(row.get("open_pnl") or 0)
            except (TypeError, ValueError):
                v = 0
            if v > 0:
                return ["background-color: #d8f3d8; color: #000000"] * len(row)
            if v < 0:
                return ["background-color: #f3d8d8; color: #000000"] * len(row)
            return [""] * len(row)

        pos_view = pos_df.assign(ticker=_tv_links(pos_df["ticker"]))
        st.dataframe(
            pos_view.style.apply(_pnl_row, axis=1).format({
                "avg_entry": "{:,.2f}", "mark": "{:,.2f}", "stop": "{:,.2f}",
                "target": "{:,.2f}", "open_pnl": "{:+,.2f}", "pnl_pct": "{:+.2f}%",
                "R": "{:+.2f}", "realized": "{:+,.2f}", "qty": "{:,.0f}",
            }, na_rep="—"),
            use_container_width=True,
            hide_index=True,
            column_config={"ticker": _tv_link_column()},
        )
        st.caption(
            "Marks are live 1-minute prices (30s cache). Positions close only when "
            "you close them — nothing exits automatically."
        )

    st.subheader("Closed Trades")
    closed = storage.load_paper_positions("closed")
    if not closed:
        st.info("No closed trades yet.")
    else:
        cdf = pd.DataFrame([{
            "id": p["id"],
            "ticker": p["ticker"],
            "side": "LONG" if int(p["direction"]) > 0 else "SHORT",
            "avg_entry": p["avg_entry"],
            "realized": p.get("realized_pnl") or 0.0,
            "signal": p.get("signal"),
            "opened_at": p.get("opened_at"),
            "closed_at": p.get("closed_at"),
        } for p in closed])
        wins = int((cdf["realized"] > 0).sum())
        losses = int((cdf["realized"] < 0).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Closed trades", len(cdf))
        c2.metric("Wins / Losses", f"{wins} / {losses}")
        c3.metric("Win rate", f"{wins / len(cdf) * 100:.1f}%" if len(cdf) else "—")
        st.dataframe(
            cdf.assign(ticker=_tv_links(cdf["ticker"])).style.format(
                {"avg_entry": "{:,.2f}", "realized": "{:+,.2f}"}, na_rep="—"),
            use_container_width=True,
            hide_index=True,
            column_config={"ticker": _tv_link_column()},
        )

    with st.expander("Fill History"):
        fills = storage.load_paper_fills(limit=200)
        if not fills:
            st.caption("No fills yet.")
        else:
            fdf = pd.DataFrame(fills)[
                ["fill_ts", "ticker", "kind", "side", "qty", "price", "realized_pnl", "notes"]
            ]
            st.dataframe(
                fdf.style.format({"price": "{:,.2f}", "realized_pnl": "{:+,.2f}",
                                  "qty": "{:,.0f}"}, na_rep="—"),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("Account Settings"):
        st.caption(
            "Paper trades are stored separately from the model's forward-test record — "
            "they never affect the Performance tab or model training."
        )
        new_equity = st.number_input(
            "Starting equity ($)", min_value=100.0, step=1000.0,
            value=float(start), format="%.2f", key="paper_start_equity",
        )
        r1, r2 = st.columns([1, 3])
        if r1.button("Update starting equity"):
            storage.set_paper_starting_equity(float(new_equity))
            st.rerun()
        confirm = r2.checkbox("I understand this deletes all paper positions and fills",
                              key="paper_reset_confirm")
        if st.button("Reset paper account", type="secondary", disabled=not confirm):
            storage.reset_paper_account(float(new_equity))
            st.session_state.paper_flash = "Paper account reset."
            st.rerun()


def _render_trade_actions(storage: Storage, sel, key_prefix: str = "act") -> None:
    """Buy/Sell when flat, Add/Close when a position is open. Sits under the
    selected row's trade levels in the Results grid."""
    ticker = str(sel.get("ticker") or "")
    if not ticker:
        return
    position = storage.load_open_paper_position(ticker)
    last = sel.get("last")

    if not position:
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("🟢 Buy", key=f"{key_prefix}_buy", use_container_width=True):
            _dialog_open()
            _dialog_order_ticket(sel.to_dict(), 1)
        if b2.button("🔴 Sell / Short", key=f"{key_prefix}_sell", use_container_width=True):
            _dialog_open()
            _dialog_order_ticket(sel.to_dict(), -1)
        return

    from stocks.paper import unrealized_pnl

    direction = int(position["direction"])
    qty = int(position["qty"])
    avg = float(position["avg_entry"])
    mark = _last_prices([ticker]).get(ticker) or last or avg
    open_pnl = unrealized_pnl(direction, avg, float(mark), qty)

    b1, b2, b3 = st.columns([1, 1, 4])
    if b1.button("➕ Add", key=f"{key_prefix}_add", use_container_width=True):
        _dialog_open()
        _dialog_add_to_position(position, mark)
    if b2.button("✖ Close", key=f"{key_prefix}_close", use_container_width=True):
        _dialog_open()
        _dialog_close_position(position, mark)
    b3.markdown(
        f"**{'LONG' if direction > 0 else 'SHORT'}** {qty:,} sh @ {avg:,.2f} · "
        f"mark {float(mark):,.2f} · "
        f"{'🟢' if open_pnl >= 0 else '🔴'} **${open_pnl:,.2f}** open"
    )


# ── Alerts ───────────────────────────────────────────────────────────────────

def _push_url() -> str:
    """This session's push URL: the sidebar override, else STOCKS_ALERT_WEBHOOK_URL."""
    if not st.session_state.get("alerts_enabled", True):
        return ""
    return (st.session_state.get("alert_webhook") or "").strip() or get_settings().alert_webhook_url


def _render_alerts_tab(storage: Storage) -> None:
    st.subheader("Alerts")
    st.caption(
        "Every newly armed signal, from this dashboard or the headless runner "
        "(scripts/run_alerts.py), with its push outcome. Each setup alerts once — "
        "arming dedupes one open signal per ticker+direction with a 45-minute re-arm cooldown."
    )
    f1, f2 = st.columns(2)
    window = f1.selectbox(
        "Window", [("Last 24 hours", 1440), ("Last 3 days", 4320),
                   ("Last week", 10080), ("Everything", None)],
        format_func=lambda opt: opt[0], index=0, key="alerts_window",
    )
    status_filter = f2.selectbox(
        "Status", ["All", "Open", "Closed"], index=0, key="alerts_status",
    )
    rows = storage.load_alerts(limit=500, since_minutes=window[1])
    if status_filter != "All":
        rows = [r for r in rows if _alert_is_open(r) == (status_filter == "Open")]
    if not rows:
        if status_filter != "All":
            st.info(f"No {status_filter.lower()} alerts in this window.")
        else:
            st.info("No alerts in this window. Alerts are logged from the first scan that "
                    "arms a signal after this update.")
        return

    failed = [r for r in rows if r["delivery_error"]]
    if failed:
        st.warning(
            f"{len(failed)} alert(s) failed push delivery — listed below regardless. "
            f"Most recent error: {failed[0]['delivery_error']}"
        )
    closed = [r for r in rows if not _alert_is_open(r)]
    wins = sum(1 for r in closed if r.get("outcome") == "WIN")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Alerts", len(rows))
    c2.metric("Open", len(rows) - len(closed))
    c3.metric("Closed", len(closed),
              delta=f"{wins}W / {len(closed) - wins}L" if closed else None,
              delta_color="off")
    c4.metric("Pushed", sum(1 for r in rows if r["delivered"]))
    c5.metric("Failed", len(failed))

    df = pd.DataFrame(rows)
    df["When"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True).dt.tz_convert("America/New_York")
    df["Side"] = df["direction"].map(lambda d: "LONG" if d and d > 0 else "SHORT")
    df["Signal"] = df["signal"].map(_signal_badge)
    df["Status"] = [_alert_status_label(r) for r in rows]
    df["Push"] = [
        "✅ " + (r["channel"] or "") if r["delivered"]
        else (f"❌ {r['delivery_error']}" if r["delivery_error"] else "— not pushed")
        for r in rows
    ]
    # Live price per ticker (last close when the market is shut), and the move
    # since the alert's entry, signed so a favorable move is positive either side.
    marks = _last_prices(df["ticker"])
    df["Current"] = df["ticker"].map(lambda t: marks.get(str(t).upper()))
    df["Move %"] = [
        (cur - e) / e * 100 * (1 if d and d > 0 else -1) if cur and e else None
        for cur, e, d in zip(df["Current"], df["entry"], df["direction"])
    ]
    view = df[[
        "When", "ticker", "Status", "Side", "Signal", "entry", "stop", "target", "Current",
        "Move %", "exit_price", "r_multiple", "rr_ratio", "total_score", "Push", "source", "reason",
    ]].rename(columns={
        "ticker": "Ticker", "entry": "Entry", "stop": "Stop", "target": "Target",
        "exit_price": "Exit", "r_multiple": "Result R",
        "rr_ratio": "R:R", "total_score": "Score", "source": "Source", "reason": "Reason",
    })
    view["Ticker"] = _tv_links(view["Ticker"])
    st.dataframe(
        view, use_container_width=True, hide_index=True,
        column_config={
            "Ticker": _tv_link_column(),
            "When": st.column_config.DatetimeColumn("When (ET)", format="MMM DD HH:mm"),
            "Entry": st.column_config.NumberColumn(format="%.2f"),
            "Stop": st.column_config.NumberColumn(format="%.2f"),
            "Target": st.column_config.NumberColumn(format="%.2f"),
            "Current": st.column_config.NumberColumn(
                format="%.2f",
                help="Latest price (30s cache); the last close when the market is closed",
            ),
            "Move %": st.column_config.NumberColumn(
                format="%+.2f%%",
                help="Change from Entry in the alert's favor — positive = working, negative = against",
            ),
            "Exit": st.column_config.NumberColumn(
                format="%.2f", help="Price the tracked trade closed at (blank while open)",
            ),
            "Result R": st.column_config.NumberColumn(
                format="%+.2f", help="Net R multiple of the closed trade, after estimated costs",
            ),
            "R:R": st.column_config.NumberColumn(format="%.1f"),
            "Score": st.column_config.NumberColumn(format="%.0f"),
            "Status": st.column_config.TextColumn(
                help="Open = stop and target not yet hit. Closed = resolved by the "
                     "forward tracker: target hit, stop hit, or timed out after the max hold",
            ),
        },
    )


def _alert_is_open(row: dict) -> bool:
    """An alert stays open until its tracked signal resolves."""
    return row.get("trade_status") == "open"


_EXIT_LABELS = {"TARGET": "target hit", "STOP": "stop hit", "TIMEOUT": "timed out"}


def _alert_status_label(row: dict) -> str:
    if _alert_is_open(row):
        return "🟢 Open"
    outcome = row.get("outcome")
    reason = _EXIT_LABELS.get(row.get("exit_reason") or "", "")
    suffix = f" — {reason}" if reason else ""
    if outcome == "WIN":
        return f"✅ Closed · Win{suffix}"
    if outcome == "LOSS":
        return f"❌ Closed · Loss{suffix}"
    if outcome == "BREAKEVEN":
        return f"➖ Closed · Breakeven{suffix}"
    return "⚪ Closed"


# ── Sidebar ──────────────────────────────────────────────────────────────────

def _render_sidebar() -> tuple:
    st.sidebar.title("📈 Stock Screener")

    phase = current_market_phase()
    badge = phase_badge_color(phase)
    st.sidebar.markdown(f"**Market:** {badge} {phase.replace('_', ' ')}")
    if phase == "CLOSED":
        st.sidebar.warning("US market is closed. Manual scans use the last session's bars.")
    if phase != "REGULAR":
        st.sidebar.caption(f"Next regular session opens {next_regular_open():%a %b %d, %H:%M} ET")

    st.sidebar.divider()

    # Watchlist
    st.sidebar.subheader("Watchlist")
    watchlist_raw = st.sidebar.text_area(
        "Tickers (one per line or comma-separated)",
        value=st.session_state.watchlist_raw,
        height=160,
        placeholder="AAPL\nMSFT\nNVDA",
    )
    st.session_state.watchlist_raw = watchlist_raw
    selected_tickers = parse_watchlist(watchlist_raw)
    st.sidebar.caption(f"{len(selected_tickers)} tickers: {', '.join(selected_tickers) or '—'}")
    if len(selected_tickers) > 50:
        st.sidebar.warning("Over ~50 tickers may hit Yahoo Finance rate limits.")

    st.sidebar.divider()

    # Scan settings
    st.sidebar.subheader("Scan Settings")
    min_dollar_volume_m = st.sidebar.number_input(
        "Min avg $ volume (millions/day, 0 = off)",
        min_value=0.0,
        max_value=10000.0,
        value=float(st.session_state.min_dollar_volume_m),
        step=1.0,
    )
    st.session_state.min_dollar_volume_m = min_dollar_volume_m
    signal_mode = st.sidebar.selectbox(
        "Signal mode",
        ["All", "Momentum", "Mean Reversion", "Day Breakout"],
    )

    st.sidebar.divider()

    # Auto-refresh
    st.sidebar.subheader("Auto-Refresh")
    auto_refresh = st.sidebar.checkbox("Auto-refresh scanner", value=st.session_state.auto_refresh)
    refresh_secs = st.sidebar.number_input(
        "Interval (seconds)",
        min_value=60,
        max_value=1800,
        value=max(60, int(st.session_state.refresh_seconds)),
        step=30,
        help="Minimum 60s to stay friendly with Yahoo Finance rate limits.",
    )
    allow_offhours = st.sidebar.checkbox(
        "Allow scans outside regular hours",
        value=st.session_state.allow_offhours,
        help="When off, scanner and Live Quotes auto-refresh pause outside 09:30–16:00 ET "
             "on trading days (weekends and NYSE holidays included) to save API calls. "
             "Manual scans and Fetch Quotes always work.",
    )
    st.session_state.auto_refresh = auto_refresh
    st.session_state.refresh_seconds = refresh_secs
    st.session_state.allow_offhours = allow_offhours

    st.sidebar.divider()

    # Alerts
    st.sidebar.subheader("Alerts")
    alerts_enabled = st.sidebar.checkbox(
        "Push alerts on new signals",
        value=st.session_state.alerts_enabled,
        help="Each newly armed signal is pushed once. Off = dashboard toasts and the "
             "Alerts tab only. The headless runner (start_nasdaq_alerts.bat) pushes "
             "regardless, but a signal this dashboard armed while off is not re-pushed.",
    )
    webhook_url = st.sidebar.text_input(
        "Webhook URL (optional)",
        value=st.session_state.alert_webhook,
        type="password",
        placeholder="https://ntfy.sh/your-private-topic",
        help="ntfy topic URL (phone push via the ntfy app), Slack, Discord or any "
             "endpoint accepting JSON. Blank = STOCKS_ALERT_WEBHOOK_URL from .env.",
    )
    st.session_state.alerts_enabled = alerts_enabled
    st.session_state.alert_webhook = webhook_url
    push_url = _push_url()
    st.sidebar.caption(
        f"Pushing to: {channel_name(push_url)}" if push_url
        else "No push URL — dashboard alerts only."
    )

    _save_prefs({
        "watchlist_raw": watchlist_raw,
        "min_dollar_volume_m": min_dollar_volume_m,
        "auto_refresh": auto_refresh,
        "refresh_seconds": refresh_secs,
        "allow_offhours": allow_offhours,
        "alerts_enabled": alerts_enabled,
        "alert_webhook": webhook_url,
    })

    return selected_tickers, min_dollar_volume_m * 1_000_000, signal_mode, auto_refresh, refresh_secs, allow_offhours, phase


# ── Results grid (shared by Results + Today Picks) ───────────────────────────

def _insert_new_columns(order: list, new_cols: list, default_order: list) -> list:
    """Place each new column right after the nearest column that precedes it in
    ``default_order`` and is already visible; at the front if none is."""
    out = list(order)
    for col in new_cols:
        idx = default_order.index(col)
        anchor = next((c for c in reversed(default_order[:idx]) if c in out), None)
        out.insert(out.index(anchor) + 1 if anchor else 0, col)
    return out


def _render_results_view(
    storage: Storage,
    df: pd.DataFrame,
    signal_mode: str,
    last_run,
    *,
    prefix: str = "results",
    lead_cols: tuple = (),
    column_config: dict = None,
    extra_formats: dict = None,
    csv_name: str = "stock_scan.csv",
    rs_chart: bool = True,
) -> None:
    """The Results grid: RS chart, metrics, filters, arrangeable columns, row
    selection with trade levels + paper-trade actions, column guide, CSV export.

    Shared by the Results tab (watchlist scan) and the Today Picks tab (scan of the
    SQL Server picks). ``prefix`` namespaces every widget key and the saved column
    order so the two copies stay independent; ``lead_cols`` are extra columns shown
    first (e.g. the ML pick columns). ``rs_chart=False`` drops the RS chart, for a
    caller that draws its own."""

    # Relative Strength vs SPY
    if rs_chart and "rs_vs_spy" in df.columns and df["rs_vs_spy"].notna().any():
        with st.expander("Relative Strength vs SPY (day change % minus SPY's)", expanded=True):
            rs_df = (
                df[["ticker", "rs_vs_spy"]]
                .dropna()
                .rename(columns={"rs_vs_spy": "RS vs SPY (%)"})
                .sort_values("RS vs SPY (%)", ascending=False)
            )
            # Not st.bar_chart: it re-sorts the tickers alphabetically.
            st.altair_chart(
                alt.Chart(rs_df, height=220).mark_bar().encode(
                    x=alt.X("ticker:N", sort=None, title=None),
                    y=alt.Y("RS vs SPY (%):Q", title=None),
                    tooltip=["ticker:N", alt.Tooltip("RS vs SPY (%):Q", format="+.2f")],
                ),
                use_container_width=True,
            )
            spy_chg = df["spy_change_pct"].dropna()
            if len(spy_chg):
                st.caption(f"SPY day change: {spy_chg.iloc[0]:+.2f}%. Positive RS = outperforming the market today.")

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    last_ts = last_run.get("finished_at", "—") if last_run else "—"
    m1.metric("Tickers Scanned", len(df))
    m2.metric("Actionable", len(df[df["trade_signal"].isin(["STRONG_BUY", "BUY_CANDIDATE", "STRONG_SHORT", "SHORT_CANDIDATE"])]))
    m3.metric("Avg Score", f"{df['total_score'].mean():.1f}")
    m4.metric("Last Scan (UTC)", last_ts)

    # Data staleness caption
    if "as_of" in df.columns and df["as_of"].notna().any():
        try:
            newest = pd.to_datetime(df["as_of"], utc=True, format="ISO8601").max()
            age_min = (datetime.now(timezone.utc) - newest.to_pydatetime()).total_seconds() / 60
            st.caption(f"Last completed 5m bar: {newest.strftime('%Y-%m-%d %H:%M UTC')} ({age_min:.0f} min ago)")
        except Exception:
            pass

    # Filters
    fc1, fc2, fc3 = st.columns(3)
    all_tickers = sorted(df["ticker"].unique().tolist())
    all_signals = sorted(df["trade_signal"].unique().tolist())
    ticker_filter = fc1.multiselect("Filter tickers", all_tickers, default=[],
                                    key=f"{prefix}_ticker_filter")
    signal_filter = fc2.multiselect("Filter signals", all_signals, default=[],
                                    key=f"{prefix}_signal_filter")
    mtf_filter = fc3.selectbox("MTF Confluence", ["All", "Full Confluence Only", "Partial+"],
                               key=f"{prefix}_mtf_filter")

    filtered = df.copy()
    if ticker_filter:
        filtered = filtered[filtered["ticker"].isin(ticker_filter)]
    if signal_filter:
        filtered = filtered[filtered["trade_signal"].isin(signal_filter)]
    if mtf_filter == "Full Confluence Only" and "mtf_confluence" in filtered.columns:
        filtered = filtered[filtered["mtf_confluence"] == "FULL"]
    elif mtf_filter == "Partial+" and "mtf_confluence" in filtered.columns:
        filtered = filtered[filtered["mtf_confluence"].isin(["FULL", "PARTIAL"])]

    # Apply signal mode filter
    if signal_mode == "Momentum":
        filtered = filtered[filtered["momentum_score"] >= filtered["reversion_score"]]
    elif signal_mode == "Mean Reversion":
        filtered = filtered[filtered["reversion_score"] >= filtered["momentum_score"]]
    elif signal_mode == "Day Breakout":
        filtered = filtered[filtered["breakout_score"] > 0]

    display_cols = list(lead_cols) + [
        "ticker", "trade_signal", "total_score", "regime",
        "model_prob", "required_prob",
        "momentum_score", "reversion_score", "breakout_score",
        "mtf_score", "mtf_confluence",
        "last", "day_change_pct", "rs_vs_spy", "rs_assessment",
        "suggested_entry", "suggested_stop", "suggested_target",
        "stop_dollars", "target_dollars", "stop_pct", "rr_ratio",
        "cost_pct", "cost_ratio",
        "hourly_direction", "daily_direction",
        "sr_score", "at_key_level", "blocked_ahead",
        "nearest_support", "nearest_resistance",
        "avg_dollar_volume", "rel_volume",
        "rsi14", "adx14", "macd_histogram", "ema9", "ema20",
        "atr14", "extension_atr", "bb_width_pct",
        "day_high", "day_low", "or_high", "or_low",
        "market_phase", "signal_reason", "as_of",
    ]
    display_cols = list(dict.fromkeys(display_cols))  # lead_cols may repeat "ticker"
    available_cols = [c for c in display_cols if c in filtered.columns]

    # User-defined column order, persisted across sessions
    prefs = _load_prefs()
    saved_order = prefs.get(f"{prefix}_column_order") or available_cols
    saved_order = [c for c in saved_order if c in available_cols] or available_cols

    # Columns added to the app after the layout was saved would otherwise stay
    # hidden forever (indistinguishable from ones the user removed). Track which
    # columns have been offered; genuinely new ones are slotted in beside their
    # neighbour in the default order, while user-removed columns stay hidden.
    known = prefs.get(f"{prefix}_columns_known")
    if known is not None:
        new_cols = [c for c in available_cols if c not in known and c not in saved_order]
        if new_cols:
            saved_order = _insert_new_columns(saved_order, new_cols, available_cols)
            # An open session's widget state would otherwise override the default.
            if f"{prefix}_col_order" in st.session_state:
                st.session_state[f"{prefix}_col_order"] = saved_order
            _save_prefs({f"{prefix}_column_order": saved_order})
    if known is None or any(c not in known for c in available_cols):
        _save_prefs({f"{prefix}_columns_known": sorted(set(known or []) | set(available_cols))})

    def _reset_column_order():
        st.session_state[f"{prefix}_col_order"] = available_cols

    with st.expander("⚙️ Arrange Columns"):
        st.caption(
            "Columns display in the order you select them — remove one to hide it, "
            "re-add it to move it to the end. Your arrangement is saved between sessions."
        )
        ordered_cols = st.multiselect(
            "Visible columns (selection order = display order)",
            options=available_cols,
            default=saved_order,
            key=f"{prefix}_col_order",
        )
        st.button("Reset to default order", on_click=_reset_column_order,
                  key=f"{prefix}_col_reset")

    if not ordered_cols:
        ordered_cols = available_cols
    if ordered_cols != saved_order:
        _save_prefs({f"{prefix}_column_order": ordered_cols})

    data = filtered.reset_index(drop=True)
    display = data[ordered_cols].copy()
    if "trade_signal" in display.columns:
        display["trade_signal"] = display["trade_signal"].apply(_signal_badge)

    def _fmt2(x):
        try:
            return f"{x:.2f}" if x is not None and x == x else ""
        except (TypeError, ValueError):
            return ""

    def _fmt_mm(x):
        try:
            return f"${x/1e6:,.0f}M" if x is not None and x == x else ""
        except (TypeError, ValueError):
            return ""

    fmt_map = {c: _fmt2 for c in [
        "last", "close", "ema9", "ema20",
        "nearest_support", "nearest_resistance",
        "suggested_entry", "suggested_stop", "suggested_target",
        "stop_dollars", "target_dollars",
        "day_high", "day_low", "or_high", "or_low", "atr14",
    ] if c in display.columns}
    if "avg_dollar_volume" in display.columns:
        fmt_map["avg_dollar_volume"] = _fmt_mm
    for col, fmt in (extra_formats or {}).items():
        if col in display.columns:
            fmt_map[col] = fmt

    # Selection made on the previous rerun — used to paint the full row
    selected_set: set = set()
    grid_state = st.session_state.get(f"{prefix}_grid")
    if grid_state:
        selected_set = {
            r for r in grid_state.get("selection", {}).get("rows", [])
            if r < len(display)
        }

    # Key-level flags come from the full data so the highlight survives
    # even when the at_key_level column itself is hidden by the user.
    key_flags = data["at_key_level"] if "at_key_level" in data.columns else None

    def _style_row(row):
        if row.name in selected_set:
            return ["background-color: #cce0ff; color: #000000; font-weight: 600"] * len(row)
        flag = key_flags.iloc[row.name] if key_flags is not None else None
        if pd.notna(flag) and flag:
            return ["background-color: #fff3b0; color: #000000"] * len(row)
        return [""] * len(row)

    # Link a copy: `display` itself feeds the CSV export, which keeps plain tickers.
    grid = (display.assign(ticker=_tv_links(display["ticker"]))
            if "ticker" in display.columns else display)
    styled = grid.style.format(fmt_map, na_rep="").apply(_style_row, axis=1)

    event = st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        column_config={"ticker": _tv_link_column(), **(column_config or {})},
        on_select="rerun",
        selection_mode="single-row",
        key=f"{prefix}_grid",
    )

    sel_rows = [r for r in (event.selection.rows if event else []) if r < len(data)]
    if sel_rows:
        sel = data.iloc[sel_rows[0]]

        def _num(v):
            try:
                return f"{float(v):.2f}"
            except (TypeError, ValueError):
                return "—"

        st.markdown(f"**Selected:** {_signal_badge(sel.get('trade_signal', ''))} — **{sel.get('ticker', '')}**")
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Last", _num(sel.get("last")))
        d2.metric("Entry", _num(sel.get("suggested_entry")))
        d3.metric("Stop", _num(sel.get("suggested_stop")))
        d4.metric("Target", _num(sel.get("suggested_target")))
        d5.metric("R:R", _num(sel.get("rr_ratio")))
        if sel.get("signal_reason"):
            st.caption(sel["signal_reason"])

        _render_trade_actions(storage, sel, key_prefix=f"{prefix}_act")
    else:
        st.caption("Select a row (checkbox on the left) to highlight it and see its trade levels.")

    with st.expander("Column Guide"):
        st.markdown("""
| Column | Description |
|--------|-------------|
| trade_signal | Overall signal: STRONG_BUY, BUY_CANDIDATE, SHORT_CANDIDATE, STRONG_SHORT, WATCH_ONLY, AVOID |
| total_score | Combined score (base 0–100 + MTF 0–30 + S/R 0–25 + relative strength ±10) |
| regime | ADX-based: TREND (momentum weighted), RANGE (reversion weighted), MIXED, UNKNOWN |
| momentum_score | EMA/MACD/RSI momentum component (0–40), weighted by regime |
| reversion_score | RSI extreme/Bollinger Band component (0–40), weighted by regime |
| breakout_score | Day/opening-range breakout + liquidity window component (0–20) |
| last / day_change_pct | Last completed 5m close; change vs previous session close |
| rs_vs_spy / rs_assessment | Day change minus SPY's: OUTPERFORMING / IN_LINE / UNDERPERFORMING (±1%) |
| suggested_entry / stop / target | ATR-based levels (stop 2.5×ATR floor 0.50%, target 1.5R) |
| stop_dollars / target_dollars / stop_pct | Risk and reward in $ per share; stop as % of entry |
| mtf_score / mtf_confluence | Multi-timeframe agreement: 5m + hourly + daily (0/15/30) |
| hourly_direction / daily_direction | Higher-timeframe trend (LONG/SHORT/NEUTRAL) |
| model_prob / required_prob | Trained model's P(target before stop), and the cost-adjusted breakeven it must clear. Blank until a model is activated or shadowing; a shadow model fills it in without vetoing anything |
| cost_pct / cost_ratio | Estimated round-trip cost as % of price, and as a fraction of the stop distance (>15% is vetoed) |
| sr_score / at_key_level / blocked_ahead | Direction-aware structure score (−25 to +25): rewards a level behind the trade, penalizes one blocking the target |
| rel_volume | Last 5m bar's volume vs the prior 20 bars' average (2.0 = twice normal) |
| extension_atr | ATRs from EMA20; STRONG signals beyond ±2.0 downgrade to WATCH_ONLY |
| avg_dollar_volume | 20-day average of close×volume (liquidity gate) |
| rsi14 | RSI(14): <30 oversold, >70 overbought |
| adx14 | Trend strength: >25 trending, <18 ranging |
| bb_width_pct | Bollinger Band width % — squeeze detection |
| day_high/low, or_high/low | Day range since 09:30 ET and 09:30–10:00 opening range |
| market_phase | PRE_MARKET / REGULAR / AFTER_HOURS / CLOSED at scan time |
        """)

    st.download_button(
        "Export CSV",
        display.to_csv(index=False).encode(),
        file_name=csv_name,
        mime="text/csv",
        key=f"{prefix}_csv",
    )


# ── Today Picks (SQL Server, both ML models agree) ───────────────────────────

PICKS_PER_SIDE = 5

_LONG_SIGNALS = ("STRONG_BUY", "BUY_CANDIDATE")
_SHORT_SIGNALS = ("STRONG_SHORT", "SHORT_CANDIDATE")

# Pick columns shown ahead of the standard Results columns.
_PICK_LEAD_COLS = (
    "ticker", "company_name", "price_bucket", "ml_signal", "rec_price",
    "today_direction", "ml_rank", "ml_conf_pct", "ai_7d_pct", "ai_target", "ai_gate", "intraday_confirms",
    "earnings",
)

_PICK_COLUMN_CONFIG = {
    "company_name": st.column_config.TextColumn("company"),
    "price_bucket": st.column_config.TextColumn("price bucket"),
    "ml_signal": st.column_config.TextColumn(
        "ML signal", help="Direction both SQL Server models agree on"),
    "rec_price": st.column_config.TextColumn(
        "rec price", help="Close the ML models predicted from (the prior session's close, "
                          "from SQL Server) — the price at recommendation"),
    "today_direction": st.column_config.TextColumn(
        "today", help="Latest price vs rec price, same as the chart above. A BUY that is ▲ UP "
                      "or a SELL that is ▼ DOWN is moving the predicted way; under ±0.15% is flat"),
    "ml_rank": st.column_config.NumberColumn(
        "rank", help="Rank within its price bucket and side (1 = highest classifier confidence)"),
    "ml_conf_pct": st.column_config.TextColumn(
        "ML conf %", help="Gradient Boosting classifier confidence (ml_trading_predictions)"),
    "ai_7d_pct": st.column_config.TextColumn(
        "AI 7d %", help="AI Ensemble 7-day predicted move vs the close it predicted from"),
    "ai_target": st.column_config.TextColumn("AI target"),
    "ai_gate": st.column_config.TextColumn(
        "AI gate", help="✅ = the AI model's own confidence gate also passed (stricter, rarer). "
                        "'—' = direction agrees but the AI model abstained."),
    "intraday_confirms": st.column_config.TextColumn(
        "intraday ✓", help="Does this scanner's intraday trade_signal agree with the ML side? "
                           "✅ agrees · ❌ opposite · — no actionable intraday signal"),
    "earnings": st.column_config.TextColumn(
        "earnings", help="⚠️ = earnings report likely inside the 5-day hold — size down."),
}


def _fmt_or_blank(fmt: str):
    def _f(x):
        try:
            return fmt.format(x) if x is not None and x == x else ""
        except (TypeError, ValueError):
            return ""
    return _f


_PICK_FORMATS = {
    "ml_conf_pct": _fmt_or_blank("{:.1f}"),
    "rec_price": _fmt_or_blank("{:.2f}"),
    "ai_7d_pct": _fmt_or_blank("{:+.2f}%"),
    "ai_target": _fmt_or_blank("{:.2f}"),
}


def _intraday_confirms(trade_signal, ml_side: str) -> str:
    if trade_signal in _LONG_SIGNALS:
        return "✅" if ml_side == "BUY" else "❌"
    if trade_signal in _SHORT_SIGNALS:
        return "✅" if ml_side == "SELL" else "❌"
    return "—"


def _today_direction(move_pct, status) -> str:
    """▲ UP / ▼ DOWN / ▬ FLAT with the % move since the rec price."""
    if status is None:
        return "—"
    arrow = "▬ FLAT" if status == "flat" else ("▲ UP" if move_pct > 0 else "▼ DOWN")
    return f"{arrow} {round(move_pct, 2) + 0.0:+.2f}%"  # + 0.0 turns -0.0 into 0.0


@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def _pick_marks_cached(tickers: tuple, source_date, bucket: str) -> dict:
    """Live prices for the picks, refetched once per ``bucket``. {} on failure, which
    is cached too — an outage must not re-hit the API on every rerun."""
    from stocks.today_picks import fetch_pick_marks
    try:
        return fetch_pick_marks(tickers, source_date)
    except Exception:
        return {}


# Result colours. Not green/red: in this tab those already mean BUY/SELL.
_PROGRESS_COLORS = {"as predicted": "#257de0", "against": "#f47230", "flat": "#9a9a9a"}


def _render_pick_progress(df: pd.DataFrame, source_date, as_of, spy_move, live: bool) -> None:
    """Predicted vs actual direction since each pick was made: one panel per
    predicted side, bars showing the real move, coloured by whether it agrees."""
    from stocks.today_picks import HOLD_SESSIONS, sessions_since

    with st.expander("Predicted vs actual direction (% move since the pick)", expanded=True):
        as_of_et = as_of.astimezone(US_EASTERN) if as_of else None
        session = sessions_since(source_date, as_of_et.date()) if as_of_et else 0
        if not session and not live:
            st.info("Live prices are unavailable, and the last picks scan is from before these "
                    "picks started trading. Click **▶ Re-scan picks** to try again.")
            return
        if not session:
            st.info(
                f"Nothing to compare yet: these picks were made from the {source_date or 'latest'} "
                "close and no price has printed since. The chart fills in once the market opens."
            )
            return
        data = df.dropna(subset=["move_pct"])
        if data.empty:
            st.info("No current prices for these picks.")
            return

        counts = data["pick_status"].value_counts()
        st.markdown(
            " &nbsp;·&nbsp; ".join(
                f'<span style="color:{color}">■</span> **{counts.get(status, 0)}** {status}'
                for status, color in _PROGRESS_COLORS.items()
            ),
            unsafe_allow_html=True,
        )

        data = data.assign(vs_spy=data["move_pct"] - spy_move if spy_move is not None else None)
        # Both panels share one scale, so a bar means the same thing on either side.
        lo, hi = min(0.0, data["move_pct"].min()), max(0.0, data["move_pct"].max())
        pad = (hi - lo) * 0.06 or 0.5
        domain = [lo - pad if lo < 0 else 0.0, hi + pad if hi > 0 else 0.0]
        tooltip = [
            alt.Tooltip("ticker:N", title="Ticker"),
            alt.Tooltip("company_name:N", title="Company"),
            alt.Tooltip("pick_status:N", title="Result"),
            alt.Tooltip("move_pct:Q", title="Move since pick %", format="+.2f"),
            alt.Tooltip("rec_price:Q", title="Pick price", format=",.2f"),
            alt.Tooltip("mark:Q", title="Price now", format=",.2f"),
            alt.Tooltip("ml_conf_pct:Q", title="Classifier confidence %", format=".1f"),
            alt.Tooltip("ai_7d_pct:Q", title="AI 7-day forecast %", format="+.2f"),
        ]
        if spy_move is not None:
            tooltip.insert(4, alt.Tooltip("vs_spy:Q", title="Move vs SPY %", format="+.2f"))

        is_buy = data["ml_signal"].str.contains("BUY")
        panels = [(title, went, part) for title, went, part in (
            ("▲ BUY picks", "up", data[is_buy]), ("▼ SELL picks", "down", data[~is_buy]),
        ) if len(part)]
        # Width follows the number of bars. The titles stay short because one that
        # wraps in the narrow panel pushes the two zero lines out of step.
        widths = [max(len(part), len(data) * 0.22) for _title, _went, part in panels]
        for col, (title, went, part) in zip(st.columns(widths), panels):
            right = int((part["pick_status"] == "as predicted").sum())
            col.markdown(f"**{title}** · {right} of {len(part)} {went}")
            base = alt.Chart(part.sort_values("move_pct", ascending=False), height=240)
            bars = base.mark_bar(
                cornerRadiusEnd=4, size=alt.expr("min(28, bandwidth('x') * 0.75)"),
            ).encode(
                x=alt.X("ticker:N", sort=None, title=None),
                y=alt.Y("move_pct:Q", title=None, scale=alt.Scale(domain=domain, nice=False),
                        axis=alt.Axis(labelExpr="format(datum.value, datum.value ? '+~g' : 'd') + '%'",
                                      tickCount=6)),
                color=alt.Color("pick_status:N", legend=None, scale=alt.Scale(
                    domain=list(_PROGRESS_COLORS), range=list(_PROGRESS_COLORS.values()))),
                tooltip=tooltip,
            )
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#808080").encode(y="y:Q")
            col.altair_chart(bars + zero, use_container_width=True)

        notes = [
            f"From the {datetime.fromisoformat(source_date):%b %d} close to {as_of_et:%b %d %H:%M} ET",
            f"session {session} of the {HOLD_SESSIONS}-session hold" if session <= HOLD_SESSIONS
            else f"session {session}, past the {HOLD_SESSIONS}-session hold",
        ]
        if spy_move is not None:
            notes.append(f"SPY {spy_move:+.2f}% over the same time")
        caption = " · ".join(notes) + ". Judged on price alone"
        caption += "; early moves are mostly noise." if session < HOLD_SESSIONS else "."
        if not live:
            caption += " Live prices are unavailable, so this uses the last picks scan."
        unpriced = df.loc[df["move_pct"].isna(), "ticker"].tolist()
        if unpriced:
            caption += " No current price: " + ", ".join(unpriced) + "."
        st.caption(caption)


def _scan_picks(settings, storage: Storage, tickers: list, min_dollar_volume: float) -> None:
    """Run the regular scanner over the picks. Tagged source="picks" so it never
    replaces the watchlist scan on the Results tab, and arm_signals=False so it
    only scores/displays — no forward-test trades or push alerts are created."""
    request = ScanRequest(
        tickers=tickers,
        min_avg_dollar_volume=min_dollar_volume,
        signal_mode="All",
        source="picks",
        arm_signals=False,
    )
    with st.spinner(f"Scanning {len(tickers)} picks…"):
        try:
            summary = run_scan(settings, storage, request)
            st.success(
                f"Picks scan complete — {summary.tickers_scanned} tickers, "
                f"{summary.signals_found} intraday signals, {summary.errors} errors"
            )
        except Exception as exc:
            st.error(f"Picks scan failed: {exc}")


def _render_today_picks_tab(settings, storage: Storage, signal_mode: str,
                            min_dollar_volume: float) -> None:
    from stocks.today_picks import (
        PRICE_BUCKETS, PicksSourceError, expected_source_date, fetch_today_picks,
        flatten_picks, is_stale, load_saved_picks, pick_progress, save_picks,
    )

    if not settings.picks_source_configured:
        st.info(
            "Connect the SQL Server source to enable this tab. Add to `.env`:\n\n"
            "```\nSQL_SERVER=host,port\nSQL_DATABASE=stockdata_db\n"
            "SQL_USERNAME=...\nSQL_PASSWORD=...\nSQL_DRIVER=ODBC Driver 17 for SQL Server\n```"
        )
        return

    saved = load_saved_picks(settings)

    c1, c2, c3 = st.columns([2, 1.2, 4], vertical_alignment="center")
    fetch_now = c1.button(
        "📥 Fetch latest picks from SQL Server", type="primary", key="picks_fetch",
        help="Query the latest run of both ML models, then scan the picks",
    )
    rescan_now = c2.button(
        "▶ Re-scan picks", key="picks_rescan", disabled=not saved,
        help="Refresh the intraday columns for the current picks (no SQL query)",
    )
    c3.caption(
        f"Top {PICKS_PER_SIDE} Buy + top {PICKS_PER_SIDE} Sell per price bucket where the "
        "NASDAQ ML classifier and the AI 7-day Ensemble agree."
    )

    if fetch_now:
        with st.spinner("Querying SQL Server for the latest predictions…"):
            try:
                saved = fetch_today_picks(settings, per_side=PICKS_PER_SIDE)
                save_picks(settings, saved)
                rescan_now = True
            except PicksSourceError as exc:
                st.error(f"Could not load picks: {exc}")
            except Exception as exc:
                st.error(f"Could not load picks: unexpected error: {exc}")

    picks = flatten_picks(saved)
    if rescan_now and picks:
        _scan_picks(settings, storage, list(dict.fromkeys(p["ticker"] for p in picks)),
                    min_dollar_volume)

    if not saved:
        st.info("No picks loaded yet. Click **📥 Fetch latest picks from SQL Server**.")
        return

    today = datetime.now(US_EASTERN).date()
    ml_date, ai_date = saved.get("ml_date"), saved.get("ai_date")
    fetched = (saved.get("fetched_at") or "").replace("T", " ")[:16]
    st.caption(
        f"Classifier run **{ml_date or '—'}** · AI Ensemble run **{ai_date or '—'}** · "
        f"{saved.get('agreed_total', 0)} tickers agree ({saved.get('agreed_buys', 0)} buy / "
        f"{saved.get('agreed_sells', 0)} sell) · {len(picks)} picks · fetched {fetched or '—'}"
    )
    if is_stale(ml_date, today) or is_stale(ai_date, today):
        st.warning(
            f"These picks are not from the latest run — expected runs dated "
            f"{expected_source_date(today).isoformat()}. Click Fetch; if it stays stale, the "
            "daily 06:00 prediction job may not have run yet or may have failed."
        )

    with st.expander("How picks are chosen"):
        st.markdown(
            "- **Model 1 — ML classifier** (`ml_trading_predictions`): actionable rows only, "
            "strength Strong/Moderate, confidence ≥ 55%.\n"
            "- **Model 2 — AI Ensemble** (`ai_prediction_history`, 7-day): direction = "
            "predicted price vs that day's close.\n"
            "- A ticker qualifies when Buy ⇔ AI up, or Sell ⇔ AI down — the same rule as the "
            "daily briefing email, except Buys and Sells are ranked separately here "
            "(by classifier confidence).\n"
            "- The grid below is this dashboard's normal intraday scan of those tickers. "
            "`intraday ✓` shows whether the intraday signal agrees with the ML side.\n"
            "- Picks scans only score and display; they don't arm forward-test trades or "
            "push alerts, and they never replace the watchlist scan on the Results tab.\n"
            "- The classifier is trained on 5-day **excess** return, so *Buy* means "
            "\"expected to beat the NASDAQ universe\", not necessarily \"expected to rise\"."
        )

    meta = {}
    for p in picks:  # a ticker sits in exactly one bucket/side; keep the first anyway
        meta.setdefault(p["ticker"], p)
    snaps = [r for r in storage.load_latest_snapshots("picks") if r["ticker"] in meta]
    if not snaps:
        st.info("Picks are loaded but haven't been scanned yet. Click **▶ Re-scan picks**.")
        st.dataframe(
            pd.DataFrame([{
                "ticker": p["ticker"], "company": p.get("company_name"),
                "price bucket": p["bucket_label"], "ML signal": p["side"], "rank": p["rank"],
                "price": p.get("price"), "ML conf %": p.get("ml_confidence_pct"),
                "AI 7d %": p.get("ai_change_pct"),
            } for p in picks]),
            use_container_width=True, hide_index=True,
        )
        return

    order = {key: i for i, (key, *_r) in enumerate(PRICE_BUCKETS)}
    df = pd.DataFrame(snaps)
    m = df["ticker"].map(meta)
    df["company_name"] = m.map(lambda p: p.get("company_name"))
    df["price_bucket"] = m.map(lambda p: p["bucket_label"])
    df["ml_signal"] = m.map(lambda p: "🟢 BUY" if p["side"] == "BUY" else "🔴 SELL")
    df["rec_price"] = m.map(lambda p: p.get("price"))
    # Progress since the pick, on live prices; the last picks scan if they can't be had.
    marks = _pick_marks_cached(tuple(sorted(meta)), ml_date, _quote_cache_bucket())
    live = bool(marks.get("last"))
    df["mark"] = df["ticker"].map(marks["last"]) if live else df["last"]
    marks_as_of = parse_ts(marks["as_of"] if live else df["as_of"].dropna().max())
    progress = [
        pick_progress(meta[t]["side"], rec, mark)
        for t, rec, mark in zip(df["ticker"], df["rec_price"], df["mark"])
    ]
    df["move_pct"] = [move for move, _status in progress]
    df["pick_status"] = [status for _move, status in progress]
    df["today_direction"] = [_today_direction(*p) for p in progress]
    df["ml_rank"] = m.map(lambda p: p["rank"])
    df["ml_conf_pct"] = m.map(lambda p: p.get("ml_confidence_pct"))
    df["ai_7d_pct"] = m.map(lambda p: p.get("ai_change_pct"))
    df["ai_target"] = m.map(lambda p: p.get("ai_target_price"))
    df["ai_gate"] = m.map(lambda p: "✅" if p.get("ai_actionable") else "—")
    df["earnings"] = m.map(lambda p: "⚠️" if p.get("earnings_in_hold") else "")
    df["intraday_confirms"] = [
        _intraday_confirms(sig, meta[t]["side"]) for sig, t in zip(df["trade_signal"], df["ticker"])
    ]
    df["_b"] = m.map(lambda p: order[p["bucket"]])
    df["_s"] = m.map(lambda p: 0 if p["side"] == "BUY" else 1)
    df = df.sort_values(["_b", "_s", "ml_rank"]).drop(columns=["_b", "_s"]).reset_index(drop=True)

    f1, f2 = st.columns(2)
    bucket_labels = [label for _k, label, *_r in PRICE_BUCKETS]
    bucket_filter = f1.multiselect("Price bucket", bucket_labels, default=[], key="picks_bucket_filter")
    side_filter = f2.selectbox("ML side", ["Buy + Sell", "Buy only", "Sell only"], key="picks_side_filter")
    if bucket_filter:
        df = df[df["price_bucket"].isin(bucket_filter)]
    if side_filter == "Buy only":
        df = df[df["ml_signal"].str.contains("BUY")]
    elif side_filter == "Sell only":
        df = df[df["ml_signal"].str.contains("SELL")]
    if df.empty:
        st.info("No picks match these filters.")
        return

    _render_pick_progress(df, ml_date, marks_as_of, marks.get("spy_move_pct"), live)

    _render_results_view(
        storage, df.reset_index(drop=True), signal_mode, storage.load_latest_scan_run("picks"),
        prefix="picks",
        lead_cols=_PICK_LEAD_COLS,
        column_config=_PICK_COLUMN_CONFIG,
        extra_formats=_PICK_FORMATS,
        csv_name="today_picks.csv",
        rs_chart=False,
    )

    missing = [t for t in meta if t not in set(r["ticker"] for r in snaps)]
    if missing:
        st.caption("Picked but not in the scan (no intraday data): " + ", ".join(missing))


# ── Sticky navigation ────────────────────────────────────────────────────────
# st.tabs is client-side only: the server can't read or set the selected tab, and
# the browser snaps back to the first tab whenever the elements above it change
# (e.g. a "Scan complete" banner on an auto-refresh rerun) or the page reloads.
# This bar is a server-side widget instead: the choice lives in session state and
# in the URL (?tab=...), so it survives auto-refresh, reruns and browser reloads.

SCANNER_TABS = [
    "Results", "Today Picks", "Alerts", "Paper Trades", "Watchlist", "Performance",
    "Model", "Scan Logs", "Settings",
]
PAGES = ["Stock Scanner", "Live Quotes"]


def _slug(label: str) -> str:
    return label.lower().replace(" ", "-")


def _sticky_choice(state_key: str, param: str, options: list) -> None:
    """Seed ``state_key`` from the URL on a fresh session; validate it after."""
    if st.session_state.get(state_key) not in options:
        wanted = st.query_params.get(param, "")
        st.session_state[state_key] = next(
            (o for o in options if _slug(o) == wanted), options[0]
        )


def _sync_param(state_key: str, param: str) -> None:
    st.query_params[param] = _slug(st.session_state[state_key])


_TAB_BAR_CSS = """
<style>
.st-key-scanner_tab_bar div[role="radiogroup"] {
    gap: 0; flex-wrap: wrap;
    border-bottom: 1px solid rgba(128, 128, 128, 0.35);
}
.st-key-scanner_tab_bar div[role="radiogroup"] > label {
    margin: 0; padding: 0.5rem 1rem 0.45rem;
    border-bottom: 3px solid transparent; cursor: pointer;
}
.st-key-scanner_tab_bar div[role="radiogroup"] > label > div:first-child {
    display: none;  /* hide the radio dot */
}
.st-key-scanner_tab_bar div[role="radiogroup"] > label:has(input:checked) {
    border-bottom-color: #ff4b4b; color: #ff4b4b; font-weight: 600;
}
.st-key-scanner_tab_bar div[role="radiogroup"] > label:hover { color: #ff4b4b; }
</style>
"""


def _sticky_tab_bar() -> str:
    _sticky_choice("scanner_tab", "tab", SCANNER_TABS)
    _sync_param("scanner_tab", "tab")
    st.markdown(_TAB_BAR_CSS, unsafe_allow_html=True)
    with st.container(key="scanner_tab_bar"):
        return st.radio(
            "Section", SCANNER_TABS, key="scanner_tab", horizontal=True,
            label_visibility="collapsed",
            on_change=_sync_param, args=("scanner_tab", "tab"),
        )


# ── Scanner page ─────────────────────────────────────────────────────────────

def _page_scanner(
    settings,
    storage: Storage,
    selected_tickers: list,
    min_dollar_volume: float,
    signal_mode: str,
    auto_refresh: bool,
    refresh_secs: int,
    allow_offhours: bool,
    phase: str,
) -> None:
    _page_header("Stock Scanner")

    scan_phase_ok = phase == "REGULAR" or allow_offhours

    # Auto-refresh wiring — suppressed off-hours unless the override is on, and
    # while an order ticket is open (a rerun would tear the modal down mid-entry).
    auto_count = None
    ticket_open = st.session_state.get("paper_dialog_open", False)
    if auto_refresh and scan_phase_ok and selected_tickers and not ticket_open:
        auto_count = st_autorefresh(interval=refresh_secs * 1000, key="scanner_autorefresh")

    auto_due = (
        auto_refresh
        and scan_phase_ok
        and bool(selected_tickers)
        and auto_count is not None
        and auto_count != st.session_state.auto_refresh_count_last
    )

    col1, col2 = st.columns([1, 6])
    with col1:
        run_now = st.button("▶ Run Scan", type="primary", disabled=not selected_tickers)
    with col2:
        if not selected_tickers:
            st.warning("Enter tickers in the sidebar watchlist.")
        elif auto_refresh and not scan_phase_ok:
            st.info("Auto-refresh paused — market not in regular hours. Enable the off-hours override or scan manually.")

    if run_now or auto_due:
        request = ScanRequest(
            tickers=selected_tickers,
            min_avg_dollar_volume=min_dollar_volume,
            signal_mode=signal_mode,
        )
        with st.spinner(f"Scanning {len(selected_tickers)} tickers…"):
            try:
                summary = run_scan(settings, storage, request)
                st.session_state.auto_refresh_count_last = auto_count or 0
                st.success(
                    f"Scan complete — {summary.tickers_scanned} tickers, "
                    f"{summary.signals_found} signals, {summary.errors} errors"
                )
                # New-signal alerts: a toast here, plus a push if a webhook is set.
                for sig in summary.armed:
                    st.toast(format_alert(sig)[0], icon="🔔")
                push_errors = deliver(summary.armed, _push_url(), storage, "dashboard")
                if push_errors:
                    st.warning("Alert push failed: " + "; ".join(push_errors))
            except Exception as exc:
                st.error(f"Scan failed: {exc}")

    # A confirmation from a dialog that has since closed via st.rerun().
    if st.session_state.get("paper_flash"):
        st.success(st.session_state.paper_flash)
        st.session_state.paper_flash = ""

    active_tab = _sticky_tab_bar()

    if active_tab == "Today Picks":
        _render_today_picks_tab(settings, storage, signal_mode, min_dollar_volume)

    if active_tab == "Alerts":
        _render_alerts_tab(storage)

    # ── Results tab ──────────────────────────────────────────────────────────
    if active_tab == "Results":
        rows = storage.load_latest_snapshots()
        if not rows:
            st.info("No scan results yet. Click 'Run Scan' to start.")
        else:
            _render_results_view(
                storage, pd.DataFrame(rows), signal_mode, storage.load_latest_scan_run(),
            )

    # ── Paper Trades tab ─────────────────────────────────────────────────────
    if active_tab == "Paper Trades":
        _render_paper_tab(storage)

    # ── Watchlist tab ────────────────────────────────────────────────────────
    if active_tab == "Watchlist":
        st.subheader("Add to Watchlist")
        with st.form("add_watchlist"):
            wc1, wc2, wc3 = st.columns(3)
            w_ticker = wc1.text_input("Ticker (e.g. AAPL)")
            w_signal = wc2.selectbox(
                "Signal",
                ["STRONG_BUY", "BUY_CANDIDATE", "SHORT_CANDIDATE", "STRONG_SHORT", "WATCH_ONLY"],
            )
            w_entry = wc3.number_input("Entry price", min_value=0.0, format="%.2f")
            wc4, wc5, wc6 = st.columns(3)
            w_target = wc4.number_input("Target price", min_value=0.0, format="%.2f")
            w_stop = wc5.number_input("Stop price", min_value=0.0, format="%.2f")
            w_notes = wc6.text_input("Notes")
            w_stop_dollars = st.number_input("Stop distance ($/share)", min_value=0.0, value=1.0, format="%.2f")
            w_target_dollars = st.number_input("Target distance ($/share)", min_value=0.0, value=1.5, format="%.2f")
            submitted = st.form_submit_button("Add")
            if submitted and w_ticker:
                storage.add_watchlist(
                    w_ticker.strip().upper(), w_signal, w_entry,
                    w_target, w_stop, w_stop_dollars, w_target_dollars, w_notes,
                )
                st.success(f"Added {w_ticker.strip().upper()} to watchlist.")

        st.subheader("Active Watches")
        watching = storage.load_watchlist("watching")
        if not watching:
            st.info("No active watches.")
        else:
            wdf = pd.DataFrame(watching)
            if "signal" in wdf.columns:
                wdf["signal"] = wdf["signal"].apply(lambda s: _signal_badge(s) if s else s)
            st.dataframe(wdf, use_container_width=True, hide_index=True)

            cc1, cc2 = st.columns(2)
            close_id = cc1.number_input("Close watch ID", min_value=0, step=1, value=0)
            exit_price = cc2.number_input("Exit price (0 = skip outcome)", min_value=0.0, format="%.2f")
            if st.button("Close Watch") and close_id > 0:
                if exit_price > 0:
                    storage.close_watchlist_with_outcome(int(close_id), float(exit_price))
                    st.success(f"Closed watch ID {close_id} — outcome recorded.")
                else:
                    storage.close_watchlist(int(close_id))
                    st.success(f"Closed watch ID {close_id}.")
                st.rerun()

        with st.expander("Closed Watches"):
            closed = storage.load_watchlist("closed")
            if closed:
                st.dataframe(pd.DataFrame(closed), use_container_width=True, hide_index=True)

    # ── Performance tab ───────────────────────────────────────────────────────
    if active_tab == "Performance":
        outcomes = storage.load_trade_outcomes(limit=10000)
        if not outcomes:
            st.info(
                "No trade outcomes yet. Outcomes accrue automatically as each scan forward-tests "
                "actionable signals against their ATR stop/target — or close watchlist entries with "
                "an exit price to log manual trades."
            )
        else:
            odf = pd.DataFrame(outcomes)
            odf["date"] = pd.to_datetime(odf["created_at"]).dt.date.astype(str)

            all_dates = sorted(odf["date"].unique().tolist(), reverse=True)
            date_choice = st.selectbox("Filter by date", ["All dates"] + all_dates)
            fdf = odf if date_choice == "All dates" else odf[odf["date"] == date_choice]

            total_trades = len(fdf)
            wins = int((fdf["outcome"] == "WIN").sum())
            losses = int((fdf["outcome"] == "LOSS").sum())
            win_rate = wins / total_trades if total_trades else 0
            r_all = fdf["r_multiple"].dropna()
            r_wins = fdf.loc[fdf["outcome"] == "WIN", "r_multiple"].dropna()
            avg_win_r = r_wins.mean() if len(r_wins) else 0.0
            expectancy = r_all.mean() if len(r_all) else 0.0

            pm1, pm2, pm3, pm4, pm5 = st.columns(5)
            pm1.metric("Predictions", total_trades)
            pm2.metric("Wins / Losses", f"{wins} / {losses}")
            pm3.metric("Win Rate", f"{win_rate*100:.1f}%")
            pm4.metric("Avg Win R", f"{avg_win_r:.2f}R")
            pm5.metric("Expectancy", f"{expectancy:.3f}R/trade")
            if date_choice != "All dates":
                st.caption(f"{total_trades} predictions on {date_choice}: {wins} won, {losses} lost.")

            st.subheader("Results by Day")
            daily = (
                odf.assign(
                    win=(odf["outcome"] == "WIN").astype(int),
                    loss=(odf["outcome"] == "LOSS").astype(int),
                )
                .groupby("date")
                .agg(Predictions=("outcome", "size"), Wins=("win", "sum"), Losses=("loss", "sum"), R=("r_multiple", "sum"))
                .reset_index()
                .sort_values("date", ascending=False)
            )
            daily["Win Rate"] = (daily["Wins"] / daily["Predictions"] * 100).map("{:.1f}%".format)
            daily["R"] = daily["R"].round(1)
            daily.columns = ["Date", "Predictions", "Wins", "Losses", "Net R", "Win Rate"]
            st.dataframe(
                daily[["Date", "Predictions", "Wins", "Losses", "Win Rate", "Net R"]],
                use_container_width=True, hide_index=True,
            )

            if "r_multiple" in fdf.columns and len(fdf):
                st.subheader("Equity Curve (Cumulative R)")
                cum_r = fdf.sort_values("created_at")["r_multiple"].fillna(0).cumsum().reset_index(drop=True)
                st.line_chart(cum_r)

            def _dim_table(df: pd.DataFrame, col: str, label: str) -> None:
                if col not in df.columns or not len(df):
                    return
                grp = (
                    df.assign(win=(df["outcome"] == "WIN").astype(int))
                    .groupby(col)
                    .agg(Trades=("outcome", "size"), Wins=("win", "sum"), Expectancy=("r_multiple", "mean"))
                    .reset_index()
                    .sort_values("Trades", ascending=False)
                )
                grp["Win Rate"] = (grp["Wins"] / grp["Trades"] * 100).map("{:.1f}%".format)
                grp["Expectancy"] = grp["Expectancy"].round(3)
                grp.columns = [label, "Trades", "Wins", "Expectancy", "Win Rate"]
                st.subheader(f"Win Rate by {label}")
                st.dataframe(
                    grp[[label, "Trades", "Wins", "Win Rate", "Expectancy"]],
                    use_container_width=True, hide_index=True,
                )

            wr_view = st.radio("Win rate by", ["Ticker", "Date"], horizontal=True, key="perf_wr_view")
            if wr_view == "Ticker":
                _dim_table(fdf, "ticker", "Ticker")
            else:
                # Every trade, grouped by day, newest day (and newest trade) first
                st.subheader("Win Rate by Date")
                fdf_display = fdf.copy()
                fdf_display["created_at (ET)"] = (
                    pd.to_datetime(fdf_display["created_at"], errors="coerce", utc=True)
                    .dt.tz_convert("America/New_York")
                )
                trade_cols = [c for c in [
                    "created_at", "created_at (ET)", "ticker", "signal", "outcome", "r_multiple",
                    "exit_dollars", "exit_pct", "entry_price", "exit_price", "hold_minutes",
                ] if c in fdf_display.columns]
                by_date = fdf_display.sort_values("created_at", ascending=False)
                for i, (day, day_df) in enumerate(by_date.groupby("date", sort=False)):
                    n = len(day_df)
                    d_wins = int((day_df["outcome"] == "WIN").sum())
                    d_losses = int((day_df["outcome"] == "LOSS").sum())
                    d_r = day_df["r_multiple"].fillna(0).sum()
                    label = (
                        f"{day} — {n} trades · {d_wins}W / {d_losses}L · "
                        f"{d_wins / n * 100:.1f}% WR · {d_r:+.1f}R"
                    )
                    with st.expander(label, expanded=(i == 0)):
                        st.dataframe(
                            day_df[trade_cols], use_container_width=True, hide_index=True,
                            column_config={
                                "created_at (ET)": st.column_config.DatetimeColumn(
                                    format="MMM DD HH:mm",
                                    help="US Eastern time; follows daylight saving (EDT in summer, EST in winter).",
                                ),
                            },
                        )
            _dim_table(fdf, "signal", "Signal")

            with st.expander("Trade History"):
                st.dataframe(fdf, use_container_width=True, hide_index=True)

        open_tracked = storage.load_tracked_signals("open")
        if open_tracked:
            with st.expander(f"Open Tracked Signals ({len(open_tracked)})"):
                tdf = pd.DataFrame(open_tracked)
                keep = [c for c in [
                    "ticker", "signal", "entry_price", "stop_price", "target_price",
                    "stop_dollars", "target_dollars", "entry_ts", "created_at",
                ] if c in tdf.columns]
                st.dataframe(tdf[keep], use_container_width=True, hide_index=True)
                st.caption("Each scan checks these against their ATR stop/target; a touch records a WIN/LOSS outcome.")

    # ── Model tab ────────────────────────────────────────────────────────────
    if active_tab == "Model":
        st.subheader("Direction Model")
        st.caption(
            "The rules-based score proposes a setup; this model decides whether the "
            "measured odds justify paying the round-trip cost. Until one is trained "
            "and activated, the scanner runs rules-only and simply logs features."
        )

        training_rows = storage.load_training_rows(feature_version=FEATURE_VERSION)
        open_n = len(storage.load_tracked_signals("open"))
        needed = max(0, MIN_TRAIN_SAMPLES - len(training_rows))

        c1, c2, c3 = st.columns(3)
        c1.metric("Trainable trades", len(training_rows))
        c2.metric("Awaiting resolution", open_n)
        c3.metric("Needed to train", needed if needed else "ready")

        if needed:
            st.progress(min(1.0, len(training_rows) / MIN_TRAIN_SAMPLES))
            st.info(
                f"{needed} more resolved trades needed before the first train "
                f"(minimum {MIN_TRAIN_SAMPLES}). Every actionable signal now stores its "
                "feature vector, so this fills up as signals resolve."
            )

        models = storage.load_models()
        active = next((m for m in models if m["is_active"]), None)
        shadow = next((m for m in models if m.get("is_shadow")), None)

        if not models:
            st.warning("No model trained yet — the scanner is running rules-only.")
        elif active:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("OOS AUC", f"{active['auc']:.4f}" if active["auc"] else "—")
            a2.metric("Top-decile precision",
                      f"{active['top_decile_prec']:.3f}" if active["top_decile_prec"] else "—")
            a3.metric("Brier", f"{active['brier']:.4f}" if active["brier"] else "—")
            a4.metric("Trained on", active["n_train"] or "—")
            st.success(f"Model #{active['id']} is active — signals are being probability-gated.")
            if active["auc"] is not None and active["auc"] < 0.53:
                st.warning(
                    f"Active model's out-of-sample AUC is {active['auc']:.4f} — "
                    "close to the 0.50 no-skill line. Treat its vetoes as weak evidence."
                )
            # Live tripwire: how the gated trades are actually doing since this
            # model was saved (it cannot have been active before that).
            live = storage.live_gated_record(since=active["created_at"])
            if live["n"]:
                st.caption(
                    f"Live since saved: {live['n']} closed gated trades, "
                    f"{live['wins'] / live['n']:.0%} wins, {live['avg_r']:+.2f}R/trade "
                    "(breakeven 40% at 1.5R)."
                )
            if live["n"] >= 20 and live["avg_r"] is not None and live["avg_r"] < -0.2:
                st.error(
                    f"The gated trades are losing {live['avg_r']:+.2f}R/trade over {live['n']} "
                    "trades — well below the rules-only baseline. Consider **Disable model** "
                    "below (or **Shadow** to keep logging its probabilities)."
                )
        elif shadow:
            st.info(
                f"Model #{shadow['id']} is shadowing — it scores every directional setup "
                "and logs the probability, but nothing is gated. Signals are rules-only. "
                "Check what it would have done with `python scripts/model_report.py`."
            )
        else:
            st.info("Models exist but none is active. The scanner is running rules-only.")

        # ── When to retrain ─────────────────────────────────────────────────
        with st.expander("When to retrain, and how to read the result"):
            st.markdown(f"""
**Required**

- The first time you cross **{MIN_TRAIN_SAMPLES}** resolved trades.
- After editing `FEATURE_NAMES` in `stocks/features.py` — bump `FEATURE_VERSION` and the
  scanner ignores the stale model (fails closed) until you retrain.
- After changing `_RR`, `_STOP_ATR_MULT` or `_MIN_STOP_PCT` in `stocks/signals.py`, or the
  cost tiers in `estimate_cost_pct`. Those change the stop/target geometry, so older
  labels describe a different bracket and the model would be fitting the wrong thing.

**Worth doing**

- Every ~50–100 newly resolved trades once past the first train.
- If the realised win rate on gated trades sits below the model's predicted rate for
  several weeks — that is calibration drift.

**Don't** retrain on a handful of new rows. With ~30 features you would be chasing
noise, and each retrain shifts the veto threshold under your live signals.

---

**Reading the result — three numbers, in priority order**

1. **Pooled OOS AUC** — 0.50 is no skill. Below ~0.53 the model has nothing and its
   vetoes are noise. This is the pass/fail.
2. **Expectancy at the decision threshold** — the money number. AUC can look
   respectable while expectancy stays negative. Compare the gated rows against the
   ungated baseline; if gating does not beat it, the model is not earning its keep.
3. **Calibration** — predicted vs actual should track. If it predicts 0.60 and delivers
   0.40, the probability gate is comparing against a breakeven number that means
   nothing, even with good AUC.

The gate enforces (1) and (2) automatically. Check (3) yourself — it is the one that
can be quietly wrong.

Also watch **fold AUC std dev**. One fold at 0.78 and the rest near 0.52 is a model
fitted to one regime, not an edge — more informative than the pooled number at this
sample size.

> Your effective sample is smaller than the row count. Equities are highly correlated
> intraday: simultaneous longs across AAPL/MSFT/NVDA are largely one beta bet, and on
> a strong tape almost everything resolves the same way. Treat a first-train AUC of
> 0.53–0.58 as encouraging but provisional.
""")

        # ── Retrain ─────────────────────────────────────────────────────────
        st.markdown("### Retrain")
        ready = len(training_rows) >= MIN_TRAIN_SAMPLES

        with st.expander("Advanced settings"):
            adv1, adv2, adv3 = st.columns(3)
            l2 = adv1.number_input("L2 penalty", 0.01, 100.0, 1.0, step=0.5,
                                   help="Higher = more shrinkage. Raise if coefficients "
                                        "swing wildly between folds.")
            folds = adv2.number_input("Walk-forward folds", 2, 12, 5, step=1)
            min_auc = adv3.number_input("Minimum AUC to pass", 0.50, 0.80, 0.53, step=0.01)
            notes = st.text_input("Note stored with the model", "",
                                  placeholder="e.g. after widening stops")

        if st.button("Run Retrain", type="primary", disabled=not ready,
                     help=None if ready else
                     f"Needs {MIN_TRAIN_SAMPLES} resolved trades; you have {len(training_rows)}."):
            with st.spinner("Walk-forward evaluating and fitting…"):
                try:
                    report = evaluate_and_fit(storage, l2=float(l2), folds=int(folds),
                                              min_auc=float(min_auc))
                    if report["error"]:
                        st.session_state.model_report = None
                        st.error(report["error"])
                    else:
                        # Saved inactive — promotion is a separate, deliberate click.
                        new_id = save_candidate(storage, report, notes=notes)
                        st.session_state.model_report = {
                            "id": new_id,
                            "passes": report["passes"],
                            "summary": gate_summary(report),
                            "metrics": report["metrics"],
                            "gated": report["gated"],
                            "calibration": report["calibration"],
                            "folds": report["folds"],
                            "coefficients": report["coefficients"],
                            "baseline": report["baseline_expectancy_r"],
                            "fold_auc_std": report["fold_auc_std"],
                        }
                except Exception as exc:
                    st.session_state.model_report = None
                    st.error(f"Retrain failed: {exc}")

        # ── Candidate review + promote ──────────────────────────────────────
        rep = st.session_state.get("model_report")
        if rep:
            st.markdown("---")
            st.markdown(f"### Candidate model #{rep['id']}")
            if rep["passes"]:
                st.success(rep["summary"])
            else:
                st.error(rep["summary"])

            m = rep["metrics"]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("OOS AUC", f"{m['auc']:.4f}" if m["auc"] is not None else "—",
                      delta=f"{m['auc'] - 0.5:+.4f} vs no-skill" if m["auc"] is not None else None)
            r2.metric("Fold AUC std", f"{rep['fold_auc_std']:.4f}" if rep["fold_auc_std"] else "—")
            r3.metric("Top-decile prec",
                      f"{m['top_decile_prec']:.3f}" if m["top_decile_prec"] is not None else "—")
            r4.metric("Brier", f"{m['brier']:.4f}" if m["brier"] is not None else "—")

            st.markdown("**Expectancy at each decision threshold** "
                        f"(ungated baseline: `{rep['baseline']:+.4f}R`)")
            gdf = pd.DataFrame(rep["gated"])
            if not gdf.empty:
                gdf = gdf.rename(columns={
                    "threshold": "P(win) >=", "trades_taken": "Taken",
                    "trades_available": "Available", "selectivity": "Selectivity",
                    "expectancy_r": "Expectancy (R)", "total_r": "Total (R)",
                })
                keep = [c for c in ["P(win) >=", "Taken", "Available", "Selectivity",
                                    "Expectancy (R)", "Total (R)"] if c in gdf.columns]
                st.dataframe(gdf[keep], use_container_width=True, hide_index=True)

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("**Calibration** (predicted vs actual)")
                cdf = pd.DataFrame(rep["calibration"])
                if not cdf.empty:
                    st.dataframe(cdf, use_container_width=True, hide_index=True)
                    st.caption("These two columns should track each other.")
            with cc2:
                st.markdown("**Per-fold stability**")
                fdf2 = pd.DataFrame(rep["folds"])
                if not fdf2.empty:
                    st.dataframe(fdf2, use_container_width=True, hide_index=True)
                    st.caption("One strong fold among weak ones = regime-fitted, not an edge.")

            with st.expander("Largest standardised coefficients (what carries the edge)"):
                st.dataframe(
                    pd.DataFrame(rep["coefficients"], columns=["feature", "coefficient"]),
                    use_container_width=True, hide_index=True,
                )

            st.markdown("#### Run in shadow (recommended first step)")
            st.caption(
                "Shadow scores every setup and logs the probability, but never vetoes. "
                "It is the only way to find out what the model would do to the trades it "
                "wants to block — once it is gating, those trades stop happening and stop "
                "being measurable. Check progress with `python scripts/model_report.py`."
            )
            if st.button(f"Run model #{rep['id']} in shadow"):
                if storage.shadow_model(rep["id"]):
                    st.success(
                        f"Model #{rep['id']} is now shadowing. Nothing is gated; "
                        f"probabilities are logged against every tracked trade."
                    )
                    st.session_state.model_report = None
                    st.rerun()
                else:
                    st.error("Could not set shadow — model id not found.")

            st.markdown("#### Promote")
            if rep["passes"]:
                st.caption("This model clears the gate. Promoting makes it veto live signals "
                           "on the next scan.")
                if st.button(f"Promote model #{rep['id']} to active", type="primary"):
                    if storage.activate_model(rep["id"]):
                        st.success(f"Model #{rep['id']} is now active.")
                        st.session_state.model_report = None
                        st.rerun()
                    else:
                        st.error("Could not activate — model id not found.")
            else:
                st.warning(
                    "This model failed the quality gate. Promoting it would let a model "
                    "with no demonstrated edge suppress real setups. The usual answer is "
                    "to collect more resolved trades and retrain."
                )
                override = st.checkbox("I understand, promote it anyway")
                if st.button(f"Force-promote model #{rep['id']}", disabled=not override):
                    if storage.activate_model(rep["id"]):
                        st.warning(f"Model #{rep['id']} force-promoted despite failing the gate.")
                        st.session_state.model_report = None
                        st.rerun()

        # ── History / rollback ──────────────────────────────────────────────
        if models:
            st.markdown("---")
            st.markdown("### Model history")
            st.dataframe(pd.DataFrame(models), use_container_width=True, hide_index=True)

            def _label(i: int) -> str:
                m = next((x for x in models if x["id"] == i), {})
                tag = " (active)" if m.get("is_active") else (
                    " (shadow)" if m.get("is_shadow") else "")
                return f"#{i}{tag}"

            h1, h2, h3 = st.columns([3, 1, 1])
            options = [m["id"] for m in models]
            pick = h1.selectbox("Select a model", options, format_func=_label)
            # Same quality gate as the candidate-promote path: this button used to
            # skip it, which is how a no-skill model ended up vetoing live signals.
            pick_ok, pick_why = stored_model_passes(storage, int(pick))
            force_pick = False
            if not pick_ok:
                st.warning(f"Model #{pick} fails the quality gate ({pick_why}). Activating "
                           "it lets a model with no demonstrated edge veto real setups.")
                force_pick = st.checkbox("I understand, activate it anyway",
                                         key="rollback_force")
            if h2.button("Activate", key="rollback_activate",
                         disabled=not pick_ok and not force_pick):
                if storage.activate_model(int(pick)):
                    st.success(f"Model #{pick} is now active and gating.")
                    st.rerun()
            if h3.button("Shadow", key="rollback_shadow"):
                if storage.shadow_model(int(pick)):
                    st.success(f"Model #{pick} is now shadowing (logging only).")
                    st.rerun()

            if active and st.button("Disable model (revert to rules-only)"):
                storage.deactivate_all_models()
                st.info("All models deactivated — the scanner is rules-only again.")
                st.rerun()

            if shadow and st.button("Stop shadowing"):
                storage.clear_shadow_model()
                st.info("Shadow cleared — no model is scoring.")
                st.rerun()

        st.caption(
            "Equivalent CLI, if you prefer it: `python scripts/train_model.py` to evaluate, "
            "`--activate` to promote in one step, and `python scripts/model_report.py` to "
            "judge a shadow model on resolved trades."
        )

    # ── Scan Logs tab ─────────────────────────────────────────────────────────
    if active_tab == "Scan Logs":
        logs = storage.load_scan_logs()
        if not logs:
            st.info("No scan logs yet.")
        else:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)

    # ── Settings tab ──────────────────────────────────────────────────────────
    if active_tab == "Settings":
        last_run = storage.load_latest_scan_run()
        if last_run:
            st.json(last_run)
        else:
            st.info("No scan runs recorded yet.")
        st.subheader("Current Request")
        st.json({
            "tickers": selected_tickers,
            "min_avg_dollar_volume": min_dollar_volume,
            "signal_mode": signal_mode,
            "market_phase": phase,
            "db_path": str(settings.db_path),
        })


# ── Live Quotes page ─────────────────────────────────────────────────────────

def _page_live_quotes(storage: Storage, selected_tickers: list, allow_offhours: bool, phase: str) -> None:
    _page_header("Live Quotes")

    quotes_phase_ok = phase == "REGULAR" or allow_offhours

    auto_count = None
    if quotes_phase_ok:
        auto_count = st_autorefresh(interval=30_000, key="quotes_autorefresh")

    auto_due = (
        quotes_phase_ok
        and bool(selected_tickers)
        and auto_count is not None
        and auto_count != st.session_state.quotes_auto_refresh_count_last
    )

    col1, col2 = st.columns([1, 6])
    with col1:
        fetch_now = st.button("Fetch Quotes", disabled=not selected_tickers)
    with col2:
        badge = phase_badge_color(phase)
        suffix = "auto-refreshes every 30s" if quotes_phase_ok else "auto-refresh paused outside regular hours"
        st.markdown(f"**Market:** {badge} {phase.replace('_', ' ')} — {suffix}")

    if fetch_now or auto_due:
        if selected_tickers:
            from stocks.yf_client import YFClient
            try:
                quotes = YFClient().get_quotes(selected_tickers)
                storage.save_quotes(quotes)
                st.session_state.quotes_auto_refresh_count_last = auto_count or 0
            except Exception as exc:
                st.error(f"Failed to fetch quotes: {exc}")

    quotes = storage.load_latest_quotes()
    if not quotes:
        st.info("No live quotes yet. Click 'Fetch Quotes' or wait for auto-refresh.")
    else:
        qdf = pd.DataFrame(quotes)

        display_cols = ["ticker", "last", "prev_close", "change_pct", "volume", "as_of"]
        display = qdf[[c for c in display_cols if c in qdf.columns]].reset_index(drop=True)

        selected_set: set = set()
        quotes_state = st.session_state.get("quotes_grid")
        if quotes_state:
            selected_set = {
                r for r in quotes_state.get("selection", {}).get("rows", [])
                if r < len(display)
            }

        def _row_color(row):
            if row.name in selected_set:
                return ["background-color: #cce0ff; color: #000000; font-weight: 600"] * len(row)
            try:
                chg = float(row.get("change_pct") or 0)
            except (TypeError, ValueError):
                chg = 0
            if chg > 0:
                return ["background-color: #d8f3d8; color: #000000"] * len(row)
            if chg < 0:
                return ["background-color: #f3d8d8; color: #000000"] * len(row)
            return [""] * len(row)

        fmt = {c: "{:.2f}" for c in ["last", "prev_close"] if c in display.columns}
        if "change_pct" in display.columns:
            fmt["change_pct"] = "{:+.2f}%"
        if "volume" in display.columns:
            fmt["volume"] = "{:,.0f}"
        if "ticker" in display.columns:
            display = display.assign(ticker=_tv_links(display["ticker"]))
        st.dataframe(
            display.style.apply(_row_color, axis=1).format(fmt, na_rep=""),
            use_container_width=True,
            hide_index=True,
            column_config={"ticker": _tv_link_column()},
            on_select="rerun",
            selection_mode="single-row",
            key="quotes_grid",
        )

        st.caption(
            f"Market: {phase.replace('_', ' ')} | "
            f"Last refresh: {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} | "
            "Quotes from Yahoo Finance 1-minute bars (may lag ~1–2 min)."
        )


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    (selected_tickers, min_dollar_volume, signal_mode,
     auto_refresh, refresh_secs, allow_offhours, phase) = _render_sidebar()

    settings = get_settings()
    storage = Storage(settings.db_path)

    # Dialogs run outside the page functions' scope, so hand them the storage
    # handle and current equity through session state.
    st.session_state.paper_storage = storage
    st.session_state.paper_equity = storage.paper_account()["equity"]

    streak = storage.push_failure_streak()
    if streak:
        since = parse_ts(streak["since"])
        since_txt = f"{since.astimezone(US_EASTERN):%b %d %H:%M} ET" if since else streak["since"]
        st.sidebar.error(
            f"Push alerts failing: the last {streak['count']} alert(s) since "
            f"{since_txt} were not delivered. Latest error: {streak['error']}"
        )

    _sticky_choice("page", "page", PAGES)
    _sync_param("page", "page")
    page = st.sidebar.radio(
        "Page", PAGES, key="page", label_visibility="collapsed",
        on_change=_sync_param, args=("page", "page"),
    )

    # Off-hours no page timer runs, so a tab left open overnight would sit idle
    # past the open. One rerun timed just after the next open re-arms the page
    # timers; the rerun itself scans nothing. Skipped while an order ticket is up.
    if phase != "REGULAR" and not allow_offhours and not st.session_state.paper_dialog_open:
        wait = next_regular_open() - datetime.now(US_EASTERN)
        st_autorefresh(interval=int(wait.total_seconds() * 1000) + 15_000, key="market_open_wake")

    if page == "Stock Scanner":
        _page_scanner(
            settings, storage, selected_tickers, min_dollar_volume,
            signal_mode, auto_refresh, refresh_secs, allow_offhours, phase,
        )
    else:
        _page_live_quotes(storage, selected_tickers, allow_offhours, phase)


if __name__ == "__main__":
    main()
