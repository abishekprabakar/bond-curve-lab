from datetime import date

import pytest

from bondlab.daycount import (
    add_months,
    coupon_schedule,
    previous_coupon_date,
    year_fraction,
)


def test_thirty_360_full_year_is_exactly_one():
    assert year_fraction(date(2025, 3, 15), date(2026, 3, 15), "30/360") == pytest.approx(1.0)


def test_thirty_360_clamps_day_31():
    # 30U/360: Jan 31 -> Feb 28 counts as 28 days, not 28 with a 31 start.
    assert year_fraction(date(2025, 1, 31), date(2025, 2, 28), "30/360") == pytest.approx(28 / 360)
    # Mar 31 -> Sep 30 is exactly six 30-day months.
    assert year_fraction(date(2025, 3, 31), date(2025, 9, 30), "30/360") == pytest.approx(0.5)


def test_act_360_and_365_differ_by_the_expected_ratio():
    a = year_fraction(date(2025, 1, 1), date(2025, 7, 1), "ACT/360")
    b = year_fraction(date(2025, 1, 1), date(2025, 7, 1), "ACT/365F")
    assert a / b == pytest.approx(365 / 360)


def test_act_act_handles_leap_years():
    # 2024 is a leap year, so a full calendar year is 366/366 == 1.
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT") == pytest.approx(1.0)
    # A period spanning a year boundary weights each side by its own length.
    got = year_fraction(date(2024, 12, 1), date(2025, 2, 1), "ACT/ACT")
    expected = 31 / 366 + 31 / 365
    assert got == pytest.approx(expected)


def test_year_fraction_is_antisymmetric():
    a, b = date(2025, 2, 10), date(2027, 8, 4)
    for conv in ("30/360", "ACT/360", "ACT/365F", "ACT/ACT"):
        assert year_fraction(a, b, conv) == pytest.approx(-year_fraction(b, a, conv))


def test_unknown_convention_rejected():
    with pytest.raises(ValueError, match="unknown day-count"):
        year_fraction(date(2025, 1, 1), date(2026, 1, 1), "ACT/366")


def test_add_months_clamps_to_month_end():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2025, 3, 15), -15) == date(2023, 12, 15)


def test_coupon_schedule_runs_backwards_from_maturity():
    sched = coupon_schedule(date(2025, 8, 15), date(2027, 5, 15), frequency=2)
    assert sched == [
        date(2025, 11, 15),
        date(2026, 5, 15),
        date(2026, 11, 15),
        date(2027, 5, 15),
    ]


def test_coupon_schedule_excludes_settlement_date_itself():
    sched = coupon_schedule(date(2026, 5, 15), date(2027, 5, 15), frequency=2)
    assert sched[0] == date(2026, 11, 15)


def test_quarterly_and_annual_frequencies():
    assert len(coupon_schedule(date(2025, 1, 1), date(2026, 1, 1), 4)) == 4
    assert len(coupon_schedule(date(2025, 1, 1), date(2030, 1, 1), 1)) == 5


def test_previous_coupon_date():
    assert previous_coupon_date(date(2025, 8, 15), date(2027, 5, 15), 2) == date(2025, 5, 15)


def test_maturity_must_follow_settlement():
    with pytest.raises(ValueError, match="maturity must be after settlement"):
        coupon_schedule(date(2027, 1, 1), date(2026, 1, 1), 2)
