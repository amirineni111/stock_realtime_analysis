from __future__ import annotations
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import List, Optional
from zoneinfo import ZoneInfo

US_EASTERN = ZoneInfo("America/New_York")

# Holidays follow the NYSE's standing rules (see ``nyse_holidays``). Unscheduled
# closures (e.g. a national day of mourning) are not predictable and still read as
# open; early-close days (13:00 ET) are treated as full sessions.

PRE_MARKET_START = time(4, 0)
REGULAR_START = time(9, 30)
REGULAR_END = time(16, 0)
AFTER_HOURS_END = time(20, 0)


def _to_eastern(now: Optional[datetime] = None) -> datetime:
    current = now or datetime.now(tz=US_EASTERN)
    if current.tzinfo is None:
        current = current.replace(tzinfo=US_EASTERN)
    return current.astimezone(US_EASTERN)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th ``weekday`` (Mon=0) of the month."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + month // 12, month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Western Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    """Saturday holidays close the Friday before, Sunday ones the Monday after."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset:
    """Full-day NYSE closures for ``year``."""
    days = {
        _nth_weekday(year, 1, 0, 3),                    # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),                    # Washington's Birthday
        _easter(year) - timedelta(days=2),              # Good Friday
        _last_weekday(year, 5, 0),                      # Memorial Day
        _observed(date(year, 7, 4)),                    # Independence Day
        _nth_weekday(year, 9, 0, 1),                    # Labor Day
        _nth_weekday(year, 11, 3, 4),                   # Thanksgiving
        _observed(date(year, 12, 25)),                  # Christmas
    }
    # New Year's on a Saturday is not made up on Dec 31 (NYSE Rule 7.2).
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:
        days.add(_observed(new_year))
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))          # Juneteenth
    return frozenset(days)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def recent_completed_sessions(n: int, now: Optional[datetime] = None) -> List[date]:
    """The last ``n`` NYSE sessions that have closed (16:00 ET) by ``now``, oldest first."""
    local = _to_eastern(now)
    day = local.date()
    if local.time() < REGULAR_END:
        day -= timedelta(days=1)
    out: List[date] = []
    while len(out) < n:
        if is_trading_day(day):
            out.append(day)
        day -= timedelta(days=1)
    return out[::-1]


def next_regular_open(now: Optional[datetime] = None) -> datetime:
    """The next 09:30 ET open strictly after ``now``, in US Eastern time."""
    local = _to_eastern(now)
    day = local.date()
    if local.time() >= REGULAR_START:
        day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return datetime.combine(day, REGULAR_START, tzinfo=US_EASTERN)


def is_regular_market_hours(now: Optional[datetime] = None) -> bool:
    local = _to_eastern(now)
    if not is_trading_day(local.date()):
        return False
    return REGULAR_START <= local.time() <= REGULAR_END


def current_market_phase(now: Optional[datetime] = None) -> str:
    """Returns PRE_MARKET, REGULAR, AFTER_HOURS, or CLOSED."""
    local = _to_eastern(now)
    if not is_trading_day(local.date()):
        return "CLOSED"
    t = local.time()
    if PRE_MARKET_START <= t < REGULAR_START:
        return "PRE_MARKET"
    if REGULAR_START <= t <= REGULAR_END:
        return "REGULAR"
    if REGULAR_END < t <= AFTER_HOURS_END:
        return "AFTER_HOURS"
    return "CLOSED"


def market_open_today_utc(now: Optional[datetime] = None) -> Optional[datetime]:
    """Today's 09:30 ET as a UTC datetime, or None on weekends and holidays."""
    local = _to_eastern(now)
    if not is_trading_day(local.date()):
        return None
    open_local = local.replace(hour=9, minute=30, second=0, microsecond=0)
    return open_local.astimezone(timezone.utc)


def opening_range_end_utc(now: Optional[datetime] = None) -> Optional[datetime]:
    """End of the opening range (09:30–10:00 ET) as UTC."""
    open_utc = market_open_today_utc(now)
    return open_utc + timedelta(minutes=30) if open_utc else None


def minutes_since_open(now: Optional[datetime] = None) -> Optional[float]:
    """Minutes since today's 09:30 ET open; None on non-trading days or before the open."""
    local = _to_eastern(now)
    open_utc = market_open_today_utc(now)
    if open_utc is None:
        return None
    delta = (local.astimezone(timezone.utc) - open_utc).total_seconds() / 60
    return delta if delta >= 0 else None


def minutes_to_close(now: Optional[datetime] = None) -> Optional[float]:
    """Minutes until today's 16:00 ET close; None on non-trading days or after the close."""
    local = _to_eastern(now)
    if not is_trading_day(local.date()):
        return None
    close_local = local.replace(hour=16, minute=0, second=0, microsecond=0)
    delta = (close_local - local).total_seconds() / 60
    return delta if delta >= 0 else None


def phase_badge_color(phase: str) -> str:
    return {
        "REGULAR": "🟢",
        "PRE_MARKET": "🟡",
        "AFTER_HOURS": "🟠",
        "CLOSED": "⚫",
    }.get(phase, "⚫")
