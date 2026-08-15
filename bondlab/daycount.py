"""Day-count conventions and coupon-schedule generation.

Implements the four conventions that cover most government and corporate
bond markets:

* ``30/360``    - US bond basis (30U/360), the convention for US corporates.
* ``ACT/360``   - money-market basis.
* ``ACT/365F``  - fixed 365-day basis (UK, some emerging markets).
* ``ACT/ACT``   - ISDA actual/actual, used for US Treasuries.
"""

from __future__ import annotations

import calendar
from datetime import date

CONVENTIONS = ("30/360", "ACT/360", "ACT/365F", "ACT/ACT")


def _is_leap(year: int) -> bool:
    return calendar.isleap(year)


def _days_in_year(year: int) -> int:
    return 366 if _is_leap(year) else 365


def _thirty_360_days(start: date, end: date) -> int:
    """Day count under the US 30U/360 convention."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def year_fraction(start: date, end: date, convention: str = "ACT/ACT") -> float:
    """Return the accrual factor between two dates under ``convention``.

    The result is signed: ``year_fraction(b, a) == -year_fraction(a, b)``.
    """
    if convention not in CONVENTIONS:
        raise ValueError(
            f"unknown day-count convention {convention!r}; expected one of {CONVENTIONS}"
        )
    if end < start:
        return -year_fraction(end, start, convention)

    if convention == "30/360":
        return _thirty_360_days(start, end) / 360.0
    if convention == "ACT/360":
        return (end - start).days / 360.0
    if convention == "ACT/365F":
        return (end - start).days / 365.0

    # ACT/ACT (ISDA): split the period at year boundaries and weight each
    # calendar year by its own length.
    if start.year == end.year:
        return (end - start).days / _days_in_year(start.year)

    total = 0.0
    # Stub from `start` to the end of its year.
    total += (date(start.year + 1, 1, 1) - start).days / _days_in_year(start.year)
    # Whole years in between.
    total += end.year - start.year - 1
    # Stub from the start of `end`'s year to `end`.
    total += (end - date(end.year, 1, 1)).days / _days_in_year(end.year)
    return total


def add_months(anchor: date, months: int) -> date:
    """Shift ``anchor`` by ``months``, clamping to the last valid day of month."""
    total = anchor.month - 1 + months
    year = anchor.year + total // 12
    month = total % 12 + 1
    day = min(anchor.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def coupon_schedule(settlement: date, maturity: date, frequency: int) -> list[date]:
    """Coupon dates strictly after ``settlement``, up to and including ``maturity``.

    Dates are generated backwards from maturity so that the final period is
    always a full one, which is how bonds are actually structured.
    """
    if frequency not in (1, 2, 4, 12):
        raise ValueError("frequency must be one of 1, 2, 4, 12")
    if maturity <= settlement:
        raise ValueError("maturity must be after settlement")

    step = 12 // frequency
    dates: list[date] = []
    n = 0
    while True:
        d = add_months(maturity, -step * n)
        if d <= settlement:
            break
        dates.append(d)
        n += 1
    return sorted(dates)


def previous_coupon_date(settlement: date, maturity: date, frequency: int) -> date:
    """The coupon date on or before ``settlement`` implied by the schedule."""
    step = 12 // frequency
    n = 0
    while True:
        d = add_months(maturity, -step * n)
        if d <= settlement:
            return d
        n += 1
