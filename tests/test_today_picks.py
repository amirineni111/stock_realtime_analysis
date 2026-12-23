from datetime import date

import pytest

from stocks import today_picks as tp
from stocks.config import AppSettings
from stocks.models import StockBar
from stocks.today_picks import (
    _normalise,
    bucket_of,
    expected_source_date,
    fetch_pick_marks,
    is_stale,
    pick_progress,
    rank_picks,
    sessions_since,
)


def _row(ticker, side, price, conf, change=-1.0):
    return {"ticker": ticker, "side": side, "price": price,
            "ml_confidence_pct": conf, "ai_change_pct": change}


def test_bucket_edges():
    assert bucket_of(0.0) == "b1"
    assert bucket_of(19.99) == "b1"
    assert bucket_of(20.0) == "b2"
    assert bucket_of(99.99) == "b2"
    assert bucket_of(100.0) == "b3"
    assert bucket_of(199.99) == "b3"
    assert bucket_of(200.0) == "b4"
    assert bucket_of(5000.0) == "b4"
    assert bucket_of(None) is None
    assert bucket_of(-1.0) is None


def test_rank_top_n_per_side_per_bucket():
    rows = [_row(f"S{i}", "SELL", 10.0, 60 + i) for i in range(8)]
    rows += [_row("B1", "BUY", 50.0, 56.0, 3.0), _row("B2", "BUY", 50.0, 58.0, 2.0)]
    out = rank_picks(rows, per_side=5)

    sells = out["b1"]["SELL"]
    assert [r["ticker"] for r in sells] == ["S7", "S6", "S5", "S4", "S3"]
    assert out["b1"]["BUY"] == []
    # Buys are ranked on their own, never crowded out by sells.
    assert [r["ticker"] for r in out["b2"]["BUY"]] == ["B2", "B1"]
    assert out["b3"] == {"BUY": [], "SELL": []}
    assert out["b4"] == {"BUY": [], "SELL": []}


def test_rank_tiebreak_on_ai_move_and_dedupe():
    rows = [
        _row("AAA", "SELL", 150.0, 70.0, -2.0),
        _row("BBB", "SELL", 150.0, 70.0, -9.0),
        _row("BBB", "SELL", 150.0, 65.0, -1.0),  # duplicate ticker, lower rank
    ]
    out = rank_picks(rows, per_side=5)
    assert [r["ticker"] for r in out["b3"]["SELL"]] == ["BBB", "AAA"]


def test_rank_skips_bad_rows():
    rows = [_row("X", "HOLD", 10.0, 90.0), _row("Y", "BUY", None, 90.0)]
    out = rank_picks(rows)
    assert all(not v["BUY"] and not v["SELL"] for v in out.values())


def test_normalise_computes_ai_change():
    raw = ("abc ", "Acme", "Tech", date(2026, 12, 21), "SELL", 70.5, "Strong", 10.0,
           1, date(2026, 12, 21), 9.0, 10.0, 0)
    r = _normalise(raw)
    assert r["ticker"] == "ABC"
    assert r["ai_change_pct"] == -10.0
    assert r["ml_date"] == "2026-12-21"
    assert r["earnings_in_hold"] is True
    assert r["ai_actionable"] is False


def test_staleness_uses_prior_trading_session():
    # Tue 2026-12-22 -> Mon 12-21; Mon 12-28 -> Thu 12-24 (Christmas Fri is a holiday).
    assert expected_source_date(date(2026, 12, 22)) == date(2026, 12, 21)
    assert expected_source_date(date(2026, 12, 28)) == date(2026, 12, 24)
    assert not is_stale("2026-12-21", date(2026, 12, 22))
    assert is_stale("2026-12-18", date(2026, 12, 22))
    assert is_stale(None, date(2026, 12, 22))


def test_source_configured_flag():
    assert not AppSettings().picks_source_configured
    assert not AppSettings(sql_server="h").picks_source_configured
    assert AppSettings(sql_server="h", sql_username="u", sql_password="p").picks_source_configured
    assert AppSettings(sql_server="h", sql_trusted_connection=True).picks_source_configured


def test_flatten_and_roundtrip(tmp_path):
    from stocks.today_picks import flatten_picks, load_saved_picks, save_picks
    rows = [_row("S1", "SELL", 10.0, 70), _row("S2", "SELL", 10.0, 72),
            _row("B1", "BUY", 50.0, 56, 3.0), _row("X", "SELL", 250.0, 66)]
    data = {"buckets": rank_picks(rows), "ml_date": "2026-12-21"}
    flat = flatten_picks(data)
    assert [(r["ticker"], r["bucket"], r["rank"]) for r in flat] == [
        ("S2", "b1", 1), ("S1", "b1", 2), ("B1", "b2", 1), ("X", "b4", 1)]
    assert flat[2]["bucket_label"] == "$20 – $99.99"

    settings = AppSettings(db_path=tmp_path / "db.sqlite3")
    assert load_saved_picks(settings) is None
    save_picks(settings, data)
    assert flatten_picks(load_saved_picks(settings)) == flat
    assert flatten_picks(None) == []


@pytest.mark.parametrize("side,last,status", [
    ("BUY", 101.0, "as predicted"), ("BUY", 99.0, "against"),
    ("SELL", 99.0, "as predicted"), ("SELL", 101.0, "against"),
    ("BUY", 100.1, "flat"), ("SELL", 100.1, "flat"), ("SELL", 100.0, "flat"),
])
def test_pick_progress(side, last, status):
    move, got = pick_progress(side, 100.0, last)
    assert got == status
    assert move == pytest.approx(last - 100.0)


@pytest.mark.parametrize("rec,last", [
    (None, 10.0), (0.0, 10.0), (10.0, None), (float("nan"), 10.0), (10.0, float("nan"))])
def test_pick_progress_unusable_price(rec, last):
    assert pick_progress("BUY", rec, last) == (None, None)


def test_sessions_since():
    assert sessions_since("2026-12-22", date(2026, 12, 22)) == 0
    assert sessions_since("2026-12-22", date(2026, 12, 23)) == 1
    # Christmas Friday and the weekend don't count: Dec 23, 24, 28.
    assert sessions_since("2026-12-22", date(2026, 12, 28)) == 3
    assert sessions_since(None, date(2026, 12, 28)) == 0


def _bar(ticker, ts, close):
    return StockBar(ticker=ticker, timeframe="5m", timestamp=ts,
                    open=close, high=close, low=close, close=close)


def test_fetch_pick_marks(monkeypatch):
    class FakeClient:
        def get_bars(self, tickers, interval):
            assert (list(tickers), interval) == (["AAA", "GONE", "SPY"], "5m")
            return {
                "AAA": [_bar("AAA", "2026-12-22T20:55:00+00:00", 10.0),
                        _bar("AAA", "2026-12-23T18:25:00+00:00", 11.0)],
                "GONE": [],
                "SPY": [_bar("SPY", "2026-12-22T14:30:00+00:00", 90.0),
                        _bar("SPY", "2026-12-22T20:55:00+00:00", 100.0),
                        _bar("SPY", "2026-12-23T18:25:00+00:00", 101.0)],
            }

    monkeypatch.setattr(tp, "_marks_client", FakeClient())
    marks = fetch_pick_marks(["AAA", "GONE"], "2026-12-22")
    assert marks["last"] == {"AAA": 11.0}
    assert marks["as_of"] == "2026-12-23T18:25:00+00:00"
    assert marks["spy_move_pct"] == pytest.approx(1.0)
    # A pick older than the 5-day window still gets prices, just no SPY context.
    assert fetch_pick_marks(["AAA", "GONE"], "2026-12-01")["spy_move_pct"] is None
