from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from stocks.market_hours import (
    current_market_phase,
    is_regular_market_hours,
    is_trading_day,
    market_open_today_utc,
    minutes_since_open,
    minutes_to_close,
    next_regular_open,
    nyse_holidays,
    opening_range_end_utc,
    phase_badge_color,
    recent_completed_sessions,
)

ET = ZoneInfo("America/New_York")


def test_regular_hours_weekday():
    now = datetime(2026, 7, 8, 10, 0, tzinfo=ET)  # Wednesday
    assert is_regular_market_hours(now)
    assert current_market_phase(now) == "REGULAR"


def test_pre_market():
    now = datetime(2026, 7, 8, 8, 0, tzinfo=ET)
    assert not is_regular_market_hours(now)
    assert current_market_phase(now) == "PRE_MARKET"


def test_after_hours():
    now = datetime(2026, 7, 8, 17, 30, tzinfo=ET)
    assert current_market_phase(now) == "AFTER_HOURS"


def test_overnight_closed():
    now = datetime(2026, 7, 8, 22, 0, tzinfo=ET)
    assert current_market_phase(now) == "CLOSED"


def test_weekend_closed():
    now = datetime(2026, 7, 11, 11, 0, tzinfo=ET)  # Saturday
    assert current_market_phase(now) == "CLOSED"
    assert market_open_today_utc(now) is None
    assert minutes_since_open(now) is None
    assert minutes_to_close(now) is None


def test_winter_regular_hours():
    # EST (no DST): 10:00 ET on a Wednesday in January
    now = datetime(2026, 1, 14, 10, 0, tzinfo=ET)
    assert current_market_phase(now) == "REGULAR"
    open_utc = market_open_today_utc(now)
    assert open_utc == datetime(2026, 1, 14, 14, 30, tzinfo=timezone.utc)  # 09:30 EST = 14:30 UTC


def test_open_time_and_ranges():
    now = datetime(2026, 7, 8, 10, 15, tzinfo=ET)  # EDT: 09:30 = 13:30 UTC
    open_utc = market_open_today_utc(now)
    assert open_utc == datetime(2026, 7, 8, 13, 30, tzinfo=timezone.utc)
    assert opening_range_end_utc(now) == datetime(2026, 7, 8, 14, 0, tzinfo=timezone.utc)
    assert minutes_since_open(now) == 45.0
    assert minutes_to_close(now) == 345.0


def test_minutes_since_open_before_open():
    now = datetime(2026, 7, 8, 9, 0, tzinfo=ET)
    assert minutes_since_open(now) is None


def test_badges():
    assert phase_badge_color("REGULAR") == "🟢"
    assert phase_badge_color("CLOSED") == "⚫"
    assert phase_badge_color("???") == "⚫"


def test_nyse_holidays_2026():
    assert nyse_holidays(2026) == {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
        date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
        date(2026, 11, 26), date(2026, 12, 25),
    }


def test_nyse_holidays_weekend_observance_2027():
    h = nyse_holidays(2027)
    assert date(2027, 3, 26) in h    # Good Friday
    assert date(2027, 6, 18) in h    # Juneteenth on Saturday -> Friday
    assert date(2027, 7, 5) in h     # July 4th on Sunday -> Monday
    assert date(2027, 12, 24) in h   # Christmas on Saturday -> Friday


def test_saturday_new_year_is_not_made_up():
    # Jan 1 2022 was a Saturday; the NYSE stayed open on Fri Dec 31 2021.
    assert is_trading_day(date(2021, 12, 31))
    assert date(2022, 1, 1) not in nyse_holidays(2022)


def test_holiday_reads_closed():
    now = datetime(2026, 11, 26, 11, 0, tzinfo=ET)  # Thanksgiving, mid-session
    assert not is_regular_market_hours(now)
    assert current_market_phase(now) == "CLOSED"
    assert market_open_today_utc(now) is None
    assert minutes_to_close(now) is None


def test_next_regular_open():
    # Before the open on a trading day -> today's open.
    assert next_regular_open(datetime(2026, 7, 8, 7, 0, tzinfo=ET)) == datetime(2026, 7, 8, 9, 30, tzinfo=ET)
    # After the close -> tomorrow.
    assert next_regular_open(datetime(2026, 7, 8, 17, 0, tzinfo=ET)) == datetime(2026, 7, 9, 9, 30, tzinfo=ET)
    # Friday evening -> Monday.
    assert next_regular_open(datetime(2026, 7, 10, 18, 0, tzinfo=ET)) == datetime(2026, 7, 13, 9, 30, tzinfo=ET)
    # Wednesday before Thanksgiving -> Friday.
    assert next_regular_open(datetime(2026, 11, 25, 20, 0, tzinfo=ET)) == datetime(2026, 11, 27, 9, 30, tzinfo=ET)
    # Thursday before the observed July 4th (Fri Jul 3 2026) -> Monday.
    assert next_regular_open(datetime(2026, 7, 2, 16, 30, tzinfo=ET)) == datetime(2026, 7, 6, 9, 30, tzinfo=ET)


def test_recent_completed_sessions():
    # Wed Dec 23, mid-session: today hasn't closed, and the weekend is skipped.
    mid = datetime(2026, 12, 23, 13, 0, tzinfo=ET)
    assert recent_completed_sessions(4, mid) == [
        date(2026, 12, 17), date(2026, 12, 18), date(2026, 12, 21), date(2026, 12, 22)]
    # From the 16:00 close on, today counts.
    assert recent_completed_sessions(1, mid.replace(hour=15, minute=59)) == [date(2026, 12, 22)]
    assert recent_completed_sessions(1, mid.replace(hour=16)) == [date(2026, 12, 23)]
    # Mon Dec 28, pre-market: Christmas Friday and the weekend are not sessions.
    monday = datetime(2026, 12, 28, 8, 0, tzinfo=ET)
    assert recent_completed_sessions(2, monday) == [date(2026, 12, 23), date(2026, 12, 24)]
