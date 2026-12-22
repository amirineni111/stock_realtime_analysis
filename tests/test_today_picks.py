from datetime import date

from stocks.config import AppSettings
from stocks.today_picks import (
    _normalise,
    bucket_of,
    expected_source_date,
    is_stale,
    rank_picks,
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
