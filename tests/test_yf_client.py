from datetime import datetime, timezone

import pandas as pd

from stocks import yf_client as yf_mod
from stocks.yf_client import DataFetchError, YFClient, _bar_end_utc, _frame_to_bars, _slice_ticker

NY = "America/New_York"


def _intraday_frame(periods: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2026-07-08 09:30", periods=periods, freq="5min", tz=NY)
    base = 100.0
    return pd.DataFrame({
        "Open": [base + i for i in range(periods)],
        "High": [base + i + 0.5 for i in range(periods)],
        "Low": [base + i - 0.5 for i in range(periods)],
        "Close": [base + i + 0.2 for i in range(periods)],
        "Volume": [1000 + i for i in range(periods)],
    }, index=idx)


def test_forming_bar_dropped_during_market():
    df = _intraday_frame(5)  # last bar starts 09:50 ET, completes 09:55 ET = 13:55 UTC
    now = datetime(2026, 7, 8, 13, 52, tzinfo=timezone.utc)  # 09:52 ET → last bar forming
    bars = _frame_to_bars(df, "AAPL", "5m", now)
    assert len(bars) == 4
    assert bars[-1].timestamp == "2026-07-08T13:45:00+00:00"  # 09:45 ET bar


def test_completed_bars_all_kept():
    df = _intraday_frame(5)
    now = datetime(2026, 7, 8, 14, 30, tzinfo=timezone.utc)
    bars = _frame_to_bars(df, "AAPL", "5m", now)
    assert len(bars) == 5
    # Uniform UTC-ISO format → lexicographic order is chronological
    timestamps = [b.timestamp for b in bars]
    assert timestamps == sorted(timestamps)
    assert all(ts.endswith("+00:00") for ts in timestamps)


def test_nan_rows_dropped():
    df = _intraday_frame(5)
    df.iloc[2, df.columns.get_loc("Close")] = float("nan")
    now = datetime(2026, 7, 8, 14, 30, tzinfo=timezone.utc)
    bars = _frame_to_bars(df, "AAPL", "5m", now)
    assert len(bars) == 4


def test_keep_forming_bar_for_quotes():
    df = _intraday_frame(5)
    now = datetime(2026, 7, 8, 13, 52, tzinfo=timezone.utc)
    bars = _frame_to_bars(df, "AAPL", "5m", now, drop_forming=False)
    assert len(bars) == 5


def test_daily_bar_completes_at_close():
    idx = pd.date_range("2026-07-06", periods=3, freq="D")  # tz-naive daily index
    df = pd.DataFrame({
        "Open": [10.0, 11.0, 12.0],
        "High": [10.5, 11.5, 12.5],
        "Low": [9.5, 10.5, 11.5],
        "Close": [10.2, 11.2, 12.2],
        "Volume": [100, 200, 300],
    }, index=idx)
    # 2026-07-08 12:00 ET (16:00 UTC): today's daily bar still forming → dropped
    mid_session = datetime(2026, 7, 8, 16, 0, tzinfo=timezone.utc)
    assert len(_frame_to_bars(df, "AAPL", "1d", mid_session)) == 2
    # 2026-07-08 17:00 ET (21:00 UTC): after the close → kept
    after_close = datetime(2026, 7, 8, 21, 0, tzinfo=timezone.utc)
    assert len(_frame_to_bars(df, "AAPL", "1d", after_close)) == 3


def test_bar_end_utc_daily():
    ts = pd.Timestamp("2026-07-08")  # tz-naive
    end = _bar_end_utc(ts, "1d")
    assert end == datetime(2026, 7, 8, 20, 0, tzinfo=timezone.utc)  # 16:00 EDT


def test_slice_ticker_multiindex():
    df = _intraday_frame(3)
    multi = pd.concat({"AAPL": df, "MSFT": df * 2}, axis=1)
    sub = _slice_ticker(multi, "AAPL")
    assert sub is not None
    assert list(sub.columns) == list(df.columns)
    assert _slice_ticker(multi, "NVDA") is None


def test_slice_ticker_single_level():
    df = _intraday_frame(3)
    sub = _slice_ticker(df, "AAPL")
    assert sub is df


def test_empty_frame():
    assert _frame_to_bars(None, "AAPL", "5m", datetime.now(timezone.utc)) == []
    assert _frame_to_bars(pd.DataFrame(), "AAPL", "5m", datetime.now(timezone.utc)) == []


# ── Missing daily bars ───────────────────────────────────────────────────────
# Clock: Wed 2026-12-23 13:00 ET. The sessions checked are Dec 17, 18, 21, 22.

DAYS = ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"]


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 23, 18, 0, tzinfo=timezone.utc).astimezone(tz)


def _ohlcv(index, closes) -> pd.DataFrame:
    return pd.DataFrame({
        "Open": [c - 0.1 for c in closes], "High": [c + 1.0 for c in closes],
        "Low": [c - 1.0 for c in closes], "Close": closes, "Volume": [10] * len(closes),
    }, index=index)


def _client(monkeypatch, daily: dict, fail_5m: bool = False):
    """A YFClient over canned frames. ``daily`` maps ticker -> days Yahoo returned.
    Every 5m session is three bars closing at 200, 201, 202."""
    monkeypatch.setattr(yf_mod, "datetime", _Clock)
    calls = []

    def _download(self, tickers, interval):
        calls.append((interval, sorted(tickers)))
        if interval == "5m":
            if fail_5m:
                raise DataFetchError("rate limited")
            idx = pd.DatetimeIndex([
                ts for d in DAYS[1:]
                for ts in pd.date_range(f"{d} 09:30", periods=3, freq="5min", tz=NY)])
            frame = _ohlcv(idx, [200.0, 201.0, 202.0] * len(DAYS[1:]))
            return pd.concat({t: frame for t in tickers}, axis=1)
        return pd.concat({
            t: _ohlcv(pd.DatetimeIndex(days), [100.0 + i for i in range(len(days))])
            for t, days in daily.items()}, axis=1)

    monkeypatch.setattr(YFClient, "_download", _download)
    return YFClient(), calls


def _dates(bars):
    return [b.timestamp[:10] for b in bars]


def test_missing_previous_session_rebuilt_from_5m(monkeypatch):
    client, calls = _client(monkeypatch, {
        "SPY": [d for d in DAYS if d != "2026-12-22"], "AAPL": DAYS})
    bars = client.get_bars(["SPY", "AAPL"], "1d")

    assert _dates(bars["SPY"]) == DAYS[:-1]          # today's forming bar still dropped
    rebuilt = bars["SPY"][-1]
    assert (rebuilt.open, rebuilt.high, rebuilt.low, rebuilt.close, rebuilt.volume) == (
        199.9, 203.0, 199.0, 202.0, 30)
    # Same timestamp format as Yahoo's own daily bars.
    assert rebuilt.timestamp == bars["AAPL"][-1].timestamp == "2026-12-22T05:00:00+00:00"
    # Only the ticker with the gap is re-requested, and the repair is cached.
    assert calls == [("1d", ["AAPL", "SPY"]), ("5m", ["SPY"])]
    client.get_bars(["SPY"], "1d")
    assert len(calls) == 2


def test_missing_middle_session_inserted_in_order(monkeypatch):
    client, _ = _client(monkeypatch, {"SPY": [d for d in DAYS if d != "2026-12-18"]})
    bars = client.get_bars(["SPY"], "1d")["SPY"]
    assert _dates(bars) == DAYS[:-1]
    assert bars[2].close == 202.0


def test_no_gap_makes_no_extra_request(monkeypatch):
    client, calls = _client(monkeypatch, {"SPY": DAYS, "NEWCO": DAYS[3:]})
    bars = client.get_bars(["SPY", "NEWCO"], "1d")   # NEWCO listed Dec 21: not a gap
    assert _dates(bars["NEWCO"]) == ["2026-12-21", "2026-12-22"]
    assert [c[0] for c in calls] == ["1d"]


def test_failed_repair_keeps_bars_and_is_not_cached(monkeypatch):
    client, calls = _client(
        monkeypatch, {"SPY": [d for d in DAYS if d != "2026-12-22"]}, fail_5m=True)
    assert _dates(client.get_bars(["SPY"], "1d")["SPY"])[-1] == "2026-12-21"
    client.get_bars(["SPY"], "1d")
    assert [c[0] for c in calls] == ["1d", "5m", "1d", "5m"]
