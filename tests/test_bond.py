from datetime import date

import pytest

from conftest import PAR_YIELDS

from bondlab.bond import Bond, BondQuote
from bondlab.curve import bootstrap, load_par_yields

SETTLE = date(2025, 8, 15)
TEN_YEAR = Bond(maturity=date(2035, 8, 15), coupon=0.04, frequency=2)


def test_bond_on_a_coupon_date_has_no_accrued_interest():
    assert TEN_YEAR.accrued_interest(SETTLE) == pytest.approx(0.0, abs=1e-12)


def test_price_equals_par_when_yield_equals_coupon():
    """The defining property of a par bond, on a coupon date."""
    assert TEN_YEAR.clean_price(SETTLE, 0.04) == pytest.approx(100.0, abs=1e-10)


def test_price_matches_the_closed_form_annuity_formula():
    """Cross-check the cash-flow loop against the textbook annuity formula."""
    y, c, f, n = 0.05, 0.04, 2, 20
    disc = (1 + y / f) ** -n
    expected = (100 * c / f) * (1 - disc) / (y / f) + 100 * disc
    assert TEN_YEAR.clean_price(SETTLE, y) == pytest.approx(expected, abs=1e-10)


def test_discount_and_premium_pricing():
    assert TEN_YEAR.clean_price(SETTLE, 0.06) < 100.0   # yield above coupon -> discount
    assert TEN_YEAR.clean_price(SETTLE, 0.02) > 100.0   # yield below coupon -> premium


def test_price_is_strictly_decreasing_in_yield():
    prices = [TEN_YEAR.clean_price(SETTLE, y / 100) for y in range(1, 12)]
    assert all(a > b for a, b in zip(prices, prices[1:]))


def test_zero_coupon_bond_matches_simple_discounting():
    z = Bond(maturity=date(2030, 8, 15), coupon=0.0, frequency=2)
    assert z.clean_price(SETTLE, 0.045) == pytest.approx(100 * (1 + 0.045 / 2) ** -10, abs=1e-10)


@pytest.mark.parametrize("price", [72.5, 88.0, 100.0, 104.375, 131.0])
def test_yield_solver_inverts_the_pricer(price):
    y = TEN_YEAR.yield_to_maturity(SETTLE, price)
    assert TEN_YEAR.clean_price(SETTLE, y) == pytest.approx(price, abs=1e-9)


@pytest.mark.parametrize("coupon,freq", [(0.0, 2), (0.0125, 1), (0.0875, 4), (0.03, 12)])
def test_yield_solver_across_coupons_and_frequencies(coupon, freq):
    b = Bond(maturity=date(2033, 2, 15), coupon=coupon, frequency=freq)
    y = b.yield_to_maturity(SETTLE, 91.25)
    assert b.clean_price(SETTLE, y) == pytest.approx(91.25, abs=1e-9)


def test_yield_solver_handles_a_deep_discount_perpetual_style_price():
    """Newton alone can overshoot here; the bisection fallback must catch it."""
    b = Bond(maturity=date(2055, 8, 15), coupon=0.0, frequency=2)
    y = b.yield_to_maturity(SETTLE, 3.0)
    assert y > 0.11
    assert b.clean_price(SETTLE, y) == pytest.approx(3.0, abs=1e-9)


@pytest.mark.parametrize("price", [1e60, 0.01])
def test_unreachable_price_raises(price):
    """Prices implying a yield outside [-99%, 500%] are rejected, not silently mangled."""
    with pytest.raises(ValueError, match="outside the solvable yield range"):
        TEN_YEAR.yield_to_maturity(SETTLE, price)


def test_accrued_interest_grows_through_the_coupon_period():
    b = Bond(maturity=date(2030, 5, 15), coupon=0.05, frequency=2)
    a1 = b.accrued_interest(date(2025, 6, 15))
    a2 = b.accrued_interest(date(2025, 9, 15))
    assert 0 < a1 < a2 < 2.5
    # Immediately before the next coupon, accrued is nearly the whole coupon.
    assert b.accrued_interest(date(2025, 11, 14)) == pytest.approx(2.5, abs=0.02)


def test_accrued_interest_thirty_360_is_exactly_two_months_of_coupon():
    b = Bond(maturity=date(2030, 5, 15), coupon=0.06, frequency=2, day_count="30/360")
    # 2 months into a 6-month period at 6% -> 1.00 per 100 face.
    assert b.accrued_interest(date(2025, 7, 15)) == pytest.approx(1.0, abs=1e-12)


def test_dirty_price_is_clean_plus_accrued():
    settle = date(2025, 7, 1)
    b = Bond(maturity=date(2030, 5, 15), coupon=0.05, frequency=2)
    assert b.dirty_price(settle, 0.043) == pytest.approx(
        b.clean_price(settle, 0.043) + b.accrued_interest(settle), abs=1e-12
    )


def test_final_cashflow_includes_principal():
    flows = TEN_YEAR.cashflows(SETTLE)
    assert len(flows) == 20
    assert flows[0][1] == pytest.approx(2.0)
    assert flows[-1] == (date(2035, 8, 15), pytest.approx(102.0))


def test_curve_price_matches_yield_price_exactly_under_30_360():
    """Under 30/360 every coupon period is exactly half a year, so curve-based
    discounting and period-based yield discounting must agree to the last digit."""
    curve = bootstrap({t: 0.05 for t in (0.5, 2.0, 10.0, 30.0)})
    b = Bond(maturity=date(2035, 8, 15), coupon=0.04, frequency=2, day_count="30/360")
    assert b.price_from_curve(SETTLE, curve) == pytest.approx(
        b.dirty_price(SETTLE, 0.05), abs=1e-9
    )


def test_curve_price_differs_slightly_from_yield_price_under_act_act():
    """Under ACT/ACT the half-year periods run 181-184 days, so calendar-time
    discounting drifts a little from period-count discounting. The gap is real
    and small -- under a cent per 100 face on a 10-year bond."""
    curve = bootstrap({t: 0.05 for t in (0.5, 2.0, 10.0, 30.0)})
    gap = TEN_YEAR.price_from_curve(SETTLE, curve) - TEN_YEAR.dirty_price(SETTLE, 0.05)
    assert 0 < abs(gap) < 0.01


def test_z_spread_is_zero_when_priced_on_the_curve():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    fair_dirty = TEN_YEAR.price_from_curve(SETTLE, curve)
    fair_clean = fair_dirty - TEN_YEAR.accrued_interest(SETTLE)
    assert TEN_YEAR.z_spread(SETTLE, curve, fair_clean) == pytest.approx(0.0, abs=1e-8)


def test_cheaper_bond_implies_a_wider_z_spread():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    fair = TEN_YEAR.price_from_curve(SETTLE, curve) - TEN_YEAR.accrued_interest(SETTLE)
    assert TEN_YEAR.z_spread(SETTLE, curve, fair - 5.0) > 0.005
    assert TEN_YEAR.z_spread(SETTLE, curve, fair + 5.0) < 0.0


def test_bond_quote_exposes_ytm():
    q = BondQuote(bond=TEN_YEAR, settlement=SETTLE, clean_price=97.5, label="UST 4s of 35")
    assert q.ytm == pytest.approx(TEN_YEAR.yield_to_maturity(SETTLE, 97.5))
    assert q.label == "UST 4s of 35"
