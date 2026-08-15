from datetime import date

import pytest

from conftest import PAR_YIELDS

from bondlab.bond import Bond
from bondlab.cli import main
from bondlab.curve import bootstrap, load_par_yields
from bondlab.risk import (
    DEFAULT_KEY_TENORS,
    convexity,
    dv01,
    effective_duration,
    key_rate_durations,
    macaulay_duration,
    modified_duration,
    risk_report,
)

SETTLE = date(2025, 8, 15)
TEN_YEAR = Bond(maturity=date(2035, 8, 15), coupon=0.04, frequency=2)


def test_zero_coupon_macaulay_duration_equals_time_to_maturity():
    """The one case with an exact closed form: all weight sits on the final flow."""
    z = Bond(maturity=date(2035, 8, 15), coupon=0.0, frequency=2)
    assert macaulay_duration(z, SETTLE, 0.045) == pytest.approx(10.0, abs=1e-12)


def test_coupon_bond_duration_is_below_its_maturity():
    d = macaulay_duration(TEN_YEAR, SETTLE, 0.04)
    assert 8.0 < d < 10.0


def test_modified_duration_is_macaulay_discounted_one_period():
    y = 0.045
    assert modified_duration(TEN_YEAR, SETTLE, y) == pytest.approx(
        macaulay_duration(TEN_YEAR, SETTLE, y) / (1 + y / 2), abs=1e-12
    )


def test_modified_duration_matches_a_numerical_derivative():
    """The analytic derivative must agree with a central difference on price."""
    y, h = 0.045, 1e-6
    p = TEN_YEAR.dirty_price(SETTLE, y)
    numeric = -(TEN_YEAR.dirty_price(SETTLE, y + h) - TEN_YEAR.dirty_price(SETTLE, y - h)) / (2 * h * p)
    assert modified_duration(TEN_YEAR, SETTLE, y) == pytest.approx(numeric, rel=1e-7)


def test_convexity_matches_a_numerical_second_derivative():
    y, h = 0.045, 1e-4
    p = TEN_YEAR.dirty_price(SETTLE, y)
    numeric = (
        TEN_YEAR.dirty_price(SETTLE, y + h)
        - 2 * p
        + TEN_YEAR.dirty_price(SETTLE, y - h)
    ) / (h * h * p)
    assert convexity(TEN_YEAR, SETTLE, y) == pytest.approx(numeric, rel=1e-5)


def test_dv01_approximates_the_price_move_for_one_basis_point():
    y = 0.045
    actual = TEN_YEAR.dirty_price(SETTLE, y) - TEN_YEAR.dirty_price(SETTLE, y + 1e-4)
    assert dv01(TEN_YEAR, SETTLE, y) == pytest.approx(actual, rel=1e-3)


def test_duration_falls_as_coupon_rises():
    durations = [
        macaulay_duration(Bond(maturity=date(2035, 8, 15), coupon=c), SETTLE, 0.045)
        for c in (0.0, 0.02, 0.04, 0.08)
    ]
    assert all(a > b for a, b in zip(durations, durations[1:]))


def test_duration_rises_with_maturity():
    durations = [
        macaulay_duration(Bond(maturity=date(y, 8, 15), coupon=0.04), SETTLE, 0.045)
        for y in (2028, 2032, 2040, 2055)
    ]
    assert all(a < b for a, b in zip(durations, durations[1:]))


def test_taylor_estimate_error_follows_the_sign_of_the_third_derivative():
    """Price has alternating derivative signs (P' < 0, P'' > 0, P''' < 0), so the
    2nd-order remainder carries the sign of ``-dy**3``: the estimate over-states
    the price change when yields rise and under-states it when they fall."""
    rpt = risk_report(TEN_YEAR, SETTLE, 97.5)
    for bp in (-100, -50, 50, 100):
        dy = bp / 1e4
        actual = TEN_YEAR.dirty_price(SETTLE, rpt.ytm + dy) - rpt.dirty_price
        est = rpt.estimate_price_change(dy)
        if dy > 0:
            assert est > actual
        else:
            assert est < actual
        assert abs(est - actual) < 0.05  # third-order residual stays small


def test_risk_report_is_internally_consistent():
    rpt = risk_report(TEN_YEAR, SETTLE, 97.5)
    assert rpt.dirty_price == pytest.approx(rpt.clean_price + rpt.accrued)
    assert TEN_YEAR.clean_price(SETTLE, rpt.ytm) == pytest.approx(97.5, abs=1e-9)
    assert rpt.ytm > TEN_YEAR.coupon  # priced below par -> yield above coupon
    assert rpt.dv01 == pytest.approx(rpt.modified_duration * rpt.dirty_price * 1e-4)


def test_effective_duration_matches_modified_duration_on_a_flat_curve():
    """On a flat curve the two definitions coincide. Uses 30/360 so that curve
    time and coupon-period time line up exactly (see test_bond.py)."""
    curve = bootstrap({t: 0.04 for t in (0.5, 2.0, 10.0, 30.0)})
    b = Bond(maturity=date(2035, 8, 15), coupon=0.04, frequency=2, day_count="30/360")
    eff = effective_duration(b, SETTLE, curve)
    assert eff == pytest.approx(modified_duration(b, SETTLE, 0.04), abs=1e-5)


def test_key_rate_durations_sum_to_effective_duration():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    krds = key_rate_durations(TEN_YEAR, SETTLE, curve, DEFAULT_KEY_TENORS)
    assert sum(krds.values()) == pytest.approx(
        effective_duration(TEN_YEAR, SETTLE, curve), abs=1e-6
    )


def test_key_rate_durations_concentrate_at_the_maturity_bucket():
    """A bullet bond's risk should sit overwhelmingly in its own maturity bucket."""
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    krds = key_rate_durations(TEN_YEAR, SETTLE, curve, DEFAULT_KEY_TENORS)
    assert max(krds, key=krds.get) == 10.0
    assert krds[10.0] / sum(krds.values()) > 0.7


def test_key_rate_durations_drop_tenors_past_maturity():
    short = Bond(maturity=date(2028, 8, 15), coupon=0.04)
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    krds = key_rate_durations(short, SETTLE, curve, DEFAULT_KEY_TENORS)
    assert 30.0 not in krds
    assert 0.5 in krds and 2.0 in krds


def test_cli_commands_run_end_to_end(capsys):
    assert main(["curve"]) == 0
    assert "Bootstrapped zero curve" in capsys.readouterr().out

    assert main([
        "price", "--maturity", "2035-08-15", "--coupon", "4.0",
        "--settlement", "2025-08-15", "--price", "97.5",
    ]) == 0
    out = capsys.readouterr().out
    assert "Yield to maturity" in out and "Z-spread vs curve" in out

    assert main([
        "risk", "--maturity", "2035-08-15", "--coupon", "4.0",
        "--settlement", "2025-08-15", "--price", "97.5",
    ]) == 0
    out = capsys.readouterr().out
    assert "Key-rate durations" in out and "Modified duration" in out


def test_cli_price_from_yield_round_trips(capsys):
    main([
        "price", "--maturity", "2035-08-15", "--coupon", "4.0",
        "--settlement", "2025-08-15", "--yield-pct", "4.0", "--all-flows",
    ])
    out = capsys.readouterr().out
    assert "100.000000" in out
    assert out.count("2035-08-15") >= 1
