"""
"Today Picks": NASDAQ tickers where BOTH daily ML models agree on direction,
top N Buys and top N Sells in each of four price buckets.

Source (read-only, SQL Server ``stockdata_db``, refreshed once per weekday ~06:00):

  Model 1  ml_trading_predictions   Gradient Boosting classifier (sqlserver_copilot)
                                    -> Buy / Sell + confidence_percentage
  Model 2  ai_prediction_history    AI Ensemble 7-day price regression
                                    (days_ahead = 7, model_name = 'Ensemble')
                                    -> direction = predicted_price vs that day's close

The filters mirror ``nasdaq_all_categories`` in stockdata_agenticai's
config/sql_queries.py, which feeds the daily briefing email, so this tab and the
email agree. The one deliberate difference: the email ranks the top 10 per bucket
across both sides combined; here Buys and Sells are ranked separately so the
(rare) Buys are not crowded out by the much more numerous Sells.

SQL only does the agreement join; bucketing and ranking live in ``rank_picks`` so
that logic is testable without a database.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .config import AppSettings
from .market_hours import US_EASTERN, is_trading_day
from .tickers import BENCHMARK
from .yf_client import YFClient

# (key, label, lower_inclusive, upper_exclusive)
PRICE_BUCKETS: List[Tuple[str, str, float, float]] = [
    ("b1", "$0 – $19.99", 0.0, 20.0),
    ("b2", "$20 – $99.99", 20.0, 100.0),
    ("b3", "$100 – $199.99", 100.0, 200.0),
    ("b4", "$200+", 200.0, float("inf")),
]

# Same gates the briefing email uses on the classifier side.
MIN_ML_CONFIDENCE = 55.0
ML_STRENGTHS = ("Strong", "Moderate")

PICKS_SQL = f"""
WITH ml_latest AS (
    SELECT MAX(trading_date) AS d FROM dbo.ml_trading_predictions
),
ai_latest AS (
    SELECT MAX(prediction_date) AS d
    FROM dbo.ai_prediction_history
    WHERE days_ahead = 7 AND model_name = 'Ensemble' AND market = 'NASDAQ 100'
),
s1 AS (
    SELECT ml.ticker,
           n.company_name,
           n.sector,
           ml.trading_date,
           CASE WHEN ml.predicted_signal LIKE 'Buy%' THEN 'BUY' ELSE 'SELL' END AS side,
           CAST(ml.confidence_percentage AS FLOAT) AS ml_confidence_pct,
           ml.signal_strength,
           CAST(ml.close_price AS FLOAT) AS price,
           ml.earnings_in_hold
    FROM dbo.ml_trading_predictions ml
    JOIN ml_latest l ON ml.trading_date = l.d
    JOIN dbo.nasdaq_top100 n ON n.ticker = ml.ticker
    WHERE ISNULL(ml.is_actionable, 1) = 1
      AND ml.signal_strength IN ({", ".join(f"'{s}'" for s in ML_STRENGTHS)})
      AND ml.confidence_percentage >= {MIN_ML_CONFIDENCE}
      AND (ml.predicted_signal LIKE 'Buy%' OR ml.predicted_signal LIKE 'Sell%')
),
s2 AS (
    SELECT ai.ticker,
           ai.prediction_date,
           CAST(ai.predicted_price AS FLOAT) AS target_price,
           CAST(h.close_price AS FLOAT) AS base_close,
           ai.is_actionable AS ai_actionable
    FROM dbo.ai_prediction_history ai
    JOIN ai_latest l ON ai.prediction_date = l.d
    JOIN dbo.nasdaq_100_hist_data h
      ON h.ticker = ai.ticker AND h.trading_date = ai.prediction_date
    WHERE ai.days_ahead = 7 AND ai.model_name = 'Ensemble' AND ai.market = 'NASDAQ 100'
)
SELECT s1.ticker, s1.company_name, s1.sector, s1.trading_date, s1.side,
       s1.ml_confidence_pct, s1.signal_strength, s1.price, s1.earnings_in_hold,
       s2.prediction_date, s2.target_price, s2.base_close, s2.ai_actionable
FROM s1
JOIN s2 ON s2.ticker = s1.ticker
WHERE (s1.side = 'BUY'  AND s2.target_price > s2.base_close)
   OR (s1.side = 'SELL' AND s2.target_price < s2.base_close)
"""


class PicksSourceError(RuntimeError):
    """Raised when the SQL Server picks source cannot be read."""


def bucket_of(price: Optional[float]) -> Optional[str]:
    if price is None or price < 0:
        return None
    for key, _label, lo, hi in PRICE_BUCKETS:
        if lo <= price < hi:
            return key
    return None


def expected_source_date(today: date) -> date:
    """
    The trading_date a fresh run should carry on ``today``: the last NYSE session
    strictly before today (the 06:00 job predicts from the prior close).
    """
    d = today - timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def is_stale(source_date: Optional[str], today: date) -> bool:
    if not source_date:
        return True
    try:
        return date.fromisoformat(source_date) < expected_source_date(today)
    except ValueError:
        return True


def rank_picks(rows: Iterable[dict], per_side: int = 5) -> Dict[str, Dict[str, List[dict]]]:
    """
    Group agreed rows into ``{bucket_key: {"BUY": [...], "SELL": [...]}}``, each
    list holding at most ``per_side`` rows, best first.

    Ranked by classifier confidence (the calibrated one of the two models), ties
    broken by the size of the AI model's predicted move. Duplicate tickers keep
    their highest-ranked row.
    """
    out: Dict[str, Dict[str, List[dict]]] = {
        key: {"BUY": [], "SELL": []} for key, *_ in PRICE_BUCKETS
    }
    for row in rows:
        key = bucket_of(row.get("price"))
        side = row.get("side")
        if key is None or side not in ("BUY", "SELL"):
            continue
        out[key][side].append(row)

    for sides in out.values():
        for side, items in sides.items():
            items.sort(
                key=lambda r: (
                    -(r.get("ml_confidence_pct") or 0.0),
                    -abs(r.get("ai_change_pct") or 0.0),
                    r.get("ticker") or "",
                )
            )
            seen, kept = set(), []
            for r in items:
                if r["ticker"] in seen:
                    continue
                seen.add(r["ticker"])
                kept.append(r)
                if len(kept) >= per_side:
                    break
            sides[side] = kept
    return out


# ── SQL Server access ────────────────────────────────────────────────────────

def _connection_string(settings: AppSettings) -> str:
    parts = [
        f"DRIVER={{{settings.sql_driver}}}",
        f"SERVER={settings.sql_server}",
        f"DATABASE={settings.sql_database}",
    ]
    if settings.sql_trusted_connection:
        parts.append("Trusted_Connection=yes")
    else:
        parts.append(f"UID={settings.sql_username}")
        parts.append(f"PWD={settings.sql_password}")
    return ";".join(parts) + ";"


def _connect(settings: AppSettings):
    try:
        import pyodbc  # lazy: the rest of the dashboard runs without the driver
    except ImportError as exc:  # pragma: no cover - depends on host install
        raise PicksSourceError(
            "pyodbc is not installed. Run: pip install pyodbc "
            "(and install the Microsoft ODBC Driver for SQL Server)."
        ) from exc
    if not settings.picks_source_configured:
        raise PicksSourceError(
            "SQL Server is not configured. Set SQL_SERVER / SQL_DATABASE and either "
            "SQL_TRUSTED_CONNECTION=yes or SQL_USERNAME / SQL_PASSWORD in .env."
        )
    try:
        return pyodbc.connect(
            _connection_string(settings), timeout=settings.sql_login_timeout_seconds
        )
    except Exception as exc:
        raise PicksSourceError(f"Could not connect to SQL Server: {exc}") from exc


def _f(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iso(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10]


def _normalise(raw) -> dict:
    (ticker, company, sector, ml_date, side, conf, strength, price,
     earnings, ai_date, target, base, ai_actionable) = raw
    base_f, target_f = _f(base), _f(target)
    change = None
    if base_f and target_f is not None:
        change = round((target_f - base_f) / base_f * 100.0, 2)
    return {
        "ticker": (ticker or "").strip().upper(),
        "company_name": (company or "").strip() or None,
        "sector": (sector or "").strip() or None,
        "ml_date": _iso(ml_date),
        "side": side,
        "ml_confidence_pct": _f(conf),
        "signal_strength": strength,
        "price": _f(price),
        "earnings_in_hold": bool(earnings) if earnings is not None else None,
        "ai_date": _iso(ai_date),
        "ai_target_price": target_f,
        "ai_change_pct": change,
        "ai_actionable": bool(ai_actionable) if ai_actionable is not None else None,
    }


def fetch_agreed_rows(settings: AppSettings) -> List[dict]:
    """All tickers where both models agree on the latest run (unranked)."""
    conn = _connect(settings)
    try:
        cursor = conn.cursor()
        try:
            cursor.execute(PICKS_SQL)
            raw = cursor.fetchall()
        finally:
            cursor.close()
    except PicksSourceError:
        raise
    except Exception as exc:
        raise PicksSourceError(f"Today Picks query failed: {exc}") from exc
    finally:
        conn.close()
    return [_normalise(r) for r in raw]


def fetch_today_picks(settings: AppSettings, per_side: int = 5) -> dict:
    """
    Ranked picks plus the run dates of both models, so the UI can flag a stale
    source (e.g. the 06:00 job failed and the tab is showing yesterday's run).
    """
    rows = fetch_agreed_rows(settings)
    ml_dates = sorted({r["ml_date"] for r in rows if r["ml_date"]})
    ai_dates = sorted({r["ai_date"] for r in rows if r["ai_date"]})
    return {
        "buckets": rank_picks(rows, per_side=per_side),
        "agreed_total": len(rows),
        "agreed_buys": sum(1 for r in rows if r["side"] == "BUY"),
        "agreed_sells": sum(1 for r in rows if r["side"] == "SELL"),
        "ml_date": ml_dates[-1] if ml_dates else None,
        "ai_date": ai_dates[-1] if ai_dates else None,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }


# ── Predicted vs actual direction ────────────────────────────────────────────

# Moves smaller than this read as flat. The SQL Server close a pick was made from and
# Yahoo's last 5m price of the same session already differ by up to ~0.14%.
FLAT_PCT = 0.15
# The classifier's horizon: its label is the 5-session return.
HOLD_SESSIONS = 5

AS_PREDICTED, AGAINST, FLAT = "as predicted", "against", "flat"

# Dedicated client, same reason as paper._quote_client: keep other views' caches.
_marks_client = YFClient()


def pick_progress(side: str, rec_price, last) -> Tuple[Optional[float], Optional[str]]:
    """
    (% move since the pick price, whether that is the predicted direction).

    Price only: a SELL is right when the price fell, whatever the market did.
    (None, None) when either price is unusable.
    """
    rec, now = _f(rec_price), _f(last)
    if not rec or now is None or rec != rec or now != now:
        return None, None
    move = (now - rec) / rec * 100.0
    if abs(move) < FLAT_PCT:
        return move, FLAT
    return move, AS_PREDICTED if (move > 0) == (side == "BUY") else AGAINST


def sessions_since(source_date: Optional[str], as_of: date) -> int:
    """Which session after the pick's close ``as_of`` falls in: 1 = the first one,
    0 = nothing has traded since the pick (or the pick date is unknown)."""
    try:
        d = date.fromisoformat(source_date or "")
    except ValueError:
        return 0
    n = 0
    while d < as_of:
        d += timedelta(days=1)
        n += is_trading_day(d)
    return n


def fetch_pick_marks(tickers: Iterable[str], source_date: Optional[str]) -> dict:
    """
    Latest price per pick from one batched 5m request:
    ``{"last": {ticker: price}, "as_of": UTC-ISO or None, "spy_move_pct": float or None}``.

    SPY rides along for context. Its base is its last 5m price on ``source_date``, so
    the figure is None once the pick is older than the 5-day window.
    """
    bars = _marks_client.get_bars([*tickers, BENCHMARK], "5m")
    spy = bars.pop(BENCHMARK, None) or []
    base = [b.close for b in spy
            if datetime.fromisoformat(b.timestamp).astimezone(US_EASTERN).date().isoformat()
            == source_date]
    stamps = [b[-1].timestamp for b in bars.values() if b]
    return {
        "last": {t: b[-1].close for t, b in bars.items() if b},
        "as_of": max(stamps) if stamps else None,
        "spy_move_pct": (spy[-1].close - base[-1]) / base[-1] * 100.0 if base else None,
    }


# ── Saved picks (what the last "Fetch" pulled) ───────────────────────────────

def picks_path(settings: AppSettings) -> Path:
    # Next to the SQLite DB (LOCALAPPDATA by default), not in OneDrive.
    return Path(settings.db_path).parent / "today_picks.json"


def save_picks(settings: AppSettings, data: dict) -> None:
    path = picks_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_saved_picks(settings: AppSettings) -> Optional[dict]:
    path = picks_path(settings)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and "buckets" in data else None


def flatten_picks(data: Optional[dict]) -> List[dict]:
    """Ranked picks as one list in display order (bucket, BUY then SELL, rank),
    each row tagged with ``bucket``, ``bucket_label`` and its 1-based ``rank``."""
    if not data:
        return []
    labels = {key: label for key, label, *_ in PRICE_BUCKETS}
    out: List[dict] = []
    buckets = data.get("buckets") or {}
    for key, *_ in PRICE_BUCKETS:
        sides = buckets.get(key) or {}
        for side in ("BUY", "SELL"):
            for rank, row in enumerate(sides.get(side) or [], start=1):
                out.append({**row, "bucket": key, "bucket_label": labels[key], "rank": rank})
    return out
