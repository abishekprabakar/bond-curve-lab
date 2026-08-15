import pytest

from conftest import PAR_YIELDS

from bondlab.curve import FREQ, ZeroCurve, bootstrap, load_par_yields

FLAT = {t: 0.05 for t in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)}


def test_flat_par_curve_bootstraps_to_the_same_flat_zero_curve():
    """A flat par curve is its own zero curve -- the cleanest sanity check there is."""
    curve = bootstrap(FLAT)
    for t in (0.5, 1.0, 3.5, 7.0, 10.0, 30.0):
        assert curve.zero_rate(t) == pytest.approx(0.05, abs=1e-12)


def test_six_month_node_is_exact():
    """A 6M par bond has one cash flow, so its par rate is exactly its spot rate."""
    curve = bootstrap({0.5: 0.0431, 1.0: 0.0406, 2.0: 0.0378})
    assert curve.zero_rate(0.5) == pytest.approx(0.0431, abs=1e-14)
    assert curve.discount_factor(0.5) == pytest.approx(1 / (1 + 0.0431 / 2), abs=1e-14)


def test_bootstrap_round_trips_back_to_the_quoted_par_yields():
    """Repricing par bonds off the stripped curve must return the input quotes."""
    quotes = load_par_yields(PAR_YIELDS)
    curve = bootstrap(quotes)
    for tenor, par in quotes.items():
        assert curve.par_yield(tenor) == pytest.approx(par, abs=1e-12)


def test_par_bond_prices_to_100_off_the_bootstrapped_curve():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    c = curve.par_yield(10.0)
    grid = [i / 2 for i in range(1, 21)]
    pv = sum(100 * c / 2 * curve.discount_factor(t) for t in grid)
    pv += 100 * curve.discount_factor(10.0)
    assert pv == pytest.approx(100.0, abs=1e-9)


def test_upward_sloping_par_curve_gives_zeros_above_pars():
    """With an upward-sloping curve, spot rates sit above par yields past 6M."""
    curve = bootstrap({0.5: 0.030, 2.0: 0.035, 5.0: 0.040, 10.0: 0.045})
    for t in (2.0, 5.0, 10.0):
        assert curve.zero_rate(t) > curve.par_yield(t)


def test_discount_factors_are_monotonically_decreasing():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    dfs = [curve.discount_factor(t) for t in curve.tenors]
    assert all(a > b for a, b in zip(dfs, dfs[1:]))
    assert curve.discount_factor(0) == 1.0


def test_forward_rate_is_consistent_with_discount_factors():
    curve = bootstrap(load_par_yields(PAR_YIELDS))
    f = curve.forward_rate(5.0, 10.0)
    implied = curve.discount_factor(5.0) * (1 + f / FREQ) ** (-FREQ * 5.0)
    assert implied == pytest.approx(curve.discount_factor(10.0), abs=1e-14)


def test_forward_rate_on_a_flat_curve_equals_the_flat_rate():
    curve = bootstrap(FLAT)
    assert curve.forward_rate(2.0, 7.0) == pytest.approx(0.05, abs=1e-10)


def test_interpolation_is_linear_between_nodes_and_flat_outside():
    curve = ZeroCurve((1.0, 2.0), (0.02, 0.04))
    assert curve.zero_rate(1.5) == pytest.approx(0.03)
    assert curve.zero_rate(0.1) == pytest.approx(0.02)
    assert curve.zero_rate(99.0) == pytest.approx(0.04)


def test_parallel_shift():
    curve = bootstrap(FLAT).shifted(0.0025)
    assert curve.zero_rate(5.0) == pytest.approx(0.0525, abs=1e-12)


def test_key_rate_bump_is_a_tent_centred_on_the_key():
    curve = bootstrap(FLAT)
    keys = [0.5, 2.0, 5.0, 10.0, 30.0]
    bumped = curve.with_key_rate_bump(5.0, 0.01, keys)

    def delta(t):
        return bumped.zero_rate(t) - curve.zero_rate(t)

    assert delta(5.0) == pytest.approx(0.01, abs=1e-12)     # full at the key
    assert delta(3.5) == pytest.approx(0.005, abs=1e-12)    # halfway down to 2y
    assert delta(2.0) == pytest.approx(0.0, abs=1e-12)      # zero at neighbours
    assert delta(10.0) == pytest.approx(0.0, abs=1e-12)
    assert delta(20.0) == pytest.approx(0.0, abs=1e-12)     # unaffected beyond


def test_key_rate_bump_wings_are_flat():
    curve = bootstrap(FLAT)
    keys = [0.5, 2.0, 5.0, 10.0, 30.0]
    short = curve.with_key_rate_bump(0.5, 0.01, keys)
    assert short.zero_rate(0.5) - curve.zero_rate(0.5) == pytest.approx(0.01, abs=1e-12)
    long = curve.with_key_rate_bump(30.0, 0.01, keys)
    assert long.zero_rate(30.0) - curve.zero_rate(30.0) == pytest.approx(0.01, abs=1e-12)


def test_bad_inputs_rejected():
    with pytest.raises(ValueError, match="empty"):
        bootstrap({})
    with pytest.raises(ValueError, match="sorted"):
        ZeroCurve((2.0, 1.0), (0.03, 0.04))
    with pytest.raises(ValueError, match="same length"):
        ZeroCurve((1.0, 2.0), (0.03,))
    with pytest.raises(ValueError, match="not one of the key tenors"):
        bootstrap(FLAT).with_key_rate_bump(7.0, 0.01, [2.0, 5.0, 10.0])
    with pytest.raises(ValueError, match="greater than"):
        bootstrap(FLAT).forward_rate(5.0, 5.0)
