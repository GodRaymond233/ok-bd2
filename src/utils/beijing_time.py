"""Beijing-time (UTC+8) refresh anchors shared across task ledgers and market calendars."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

BEIJING_TZ = timezone(timedelta(hours=8), name="UTC+8")
DAILY_REFRESH_HOUR = 4
ACTIVITY_REFRESH_HOUR = 8
COLLECTION_REFRESH_HOUR = 8
PAID_SHOP_REFRESH_HOUR = 8
SALE_PRICE_REFRESH_HOUR = 23
PURCHASE_STOCK_REFRESH_HOUR = 8


def to_beijing_datetime(
    value: float | int | datetime | None = None,
    *,
    naive_as_beijing: bool = True,
) -> datetime:
    """Convert a UNIX timestamp or datetime into UTC+8.

    @param value UNIX timestamp in seconds, a ``datetime`` instance, or ``None`` for now.
    @param naive_as_beijing Treat timezone-naive ``datetime`` inputs as UTC+8 when True,
        or as UTC when False.
    @returns Timezone-aware ``datetime`` in ``BEIJING_TZ``.
    """
    if value is None:
        return datetime.now(BEIJING_TZ)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=BEIJING_TZ)
    if value.tzinfo is None:
        if naive_as_beijing:
            return value.replace(tzinfo=BEIJING_TZ)
        return value.replace(tzinfo=timezone.utc).astimezone(BEIJING_TZ)
    return value.astimezone(BEIJING_TZ)


def day_start_ts(
    now: float | None = None,
    *,
    refresh_hour: int = DAILY_REFRESH_HOUR,
) -> float:
    """Return the active daily refresh anchor timestamp in Beijing time.

    @param now Reference UNIX timestamp, or ``None`` for the current wall clock.
    @param refresh_hour Daily reset hour in UTC+8 (04:00 for dailies,
        08:00 for activity/collection).
    @returns UNIX timestamp of the most recent ``refresh_hour`` boundary at or before ``now``.
    """
    moment = to_beijing_datetime(time.time() if now is None else now)
    anchor = moment.replace(hour=refresh_hour, minute=0, second=0, microsecond=0)
    if moment < anchor:
        anchor -= timedelta(days=1)
    return anchor.timestamp()


def week_start_ts(
    now: float | None = None,
    *,
    refresh_hour: int = DAILY_REFRESH_HOUR,
) -> float:
    """Return the active Monday refresh anchor timestamp in Beijing time.

    @param now Reference UNIX timestamp, or ``None`` for the current wall clock.
    @param refresh_hour Weekly reset hour on Monday in UTC+8.
    @returns UNIX timestamp of the active Monday ``refresh_hour`` boundary.
    """
    day_start = to_beijing_datetime(day_start_ts(now, refresh_hour=refresh_hour))
    monday = day_start - timedelta(days=day_start.weekday())
    return monday.timestamp()


def next_daily_anchor_ts(
    now: float | None = None,
    *,
    refresh_hour: int = DAILY_REFRESH_HOUR,
) -> float:
    """Return the next daily Beijing refresh anchor strictly after ``now``.

    @param now Reference UNIX timestamp, or ``None`` for the current wall clock.
    @param refresh_hour Daily reset hour in UTC+8.
    @returns UNIX timestamp of the next ``refresh_hour`` boundary strictly after ``now``.
    """
    moment = to_beijing_datetime(time.time() if now is None else now)
    anchor = moment.replace(hour=refresh_hour, minute=0, second=0, microsecond=0)
    if anchor <= moment:
        anchor += timedelta(days=1)
    return anchor.timestamp()


def next_weekly_anchor_ts(
    now: float | None = None,
    *,
    refresh_hour: int = DAILY_REFRESH_HOUR,
) -> float:
    """Return the next Monday Beijing refresh anchor strictly after ``now``.

    @param now Reference UNIX timestamp, or ``None`` for the current wall clock.
    @param refresh_hour Weekly reset hour on Monday in UTC+8.
    @returns UNIX timestamp of the next Monday ``refresh_hour`` boundary strictly after ``now``.
    """
    moment = to_beijing_datetime(time.time() if now is None else now)
    anchor = moment.replace(hour=refresh_hour, minute=0, second=0, microsecond=0)
    if anchor <= moment:
        anchor += timedelta(days=1)
    anchor += timedelta(days=(7 - anchor.weekday()) % 7)
    return anchor.timestamp()
