"""Interest-rate risk measures: duration, convexity, DV01, key-rate durations.

Yield-space measures are analytic (exact derivatives of the pricing formula),
which is both faster and more accurate than bumping.  Curve-space measures are
necessarily computed by shocking the zero curve and repricing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .bond import Bond
from .curve import ZeroCurve
from .daycount import year_fraction

DEFAULT_KEY_TENORS = [0.5, 2.0, 5.0, 10.0, 30.0]


@dataclass(frozen=True)
class RiskReport:
    dirty_price: float
    clean_price: float
    accrued: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float

    def estimate_price_change(self, dy: float) -> float:
        """Second-order Taylor estimate of the dirty-price change for a yield move."""
        p = self.dirty_price
        return -self.modified_duration * p * dy + 0.5 * self.convexity * p * dy**2


def _pv_components(bond: Bond, settlement: date, ytm: float) -> list[tuple[float, float]]:
    """``(periods_to_flow, present_value)`` for each remaining cash flow."""
    f = bond.frequency
    amounts = [amt for _, amt in bond.cashflows(settlement)]
    exps = bond._discount_exponents(settlement)
    return [(n, a / (1.0 + ytm / f) ** n) for a, n in zip(amounts, exps)]


def macaulay_duration(bond: Bond, settlement: date, ytm: float) -> float:
    """PV-weighted average time to cash flow, in years."""
    comps = _pv_components(bond, settlement, ytm)
    price = sum(pv for _, pv in comps)
    return sum(n * pv for n, pv in comps) / price / bond.frequency


def modified_duration(bond: Bond, settlement: date, ytm: float) -> float:
    """Percentage price sensitivity to a 100% yield move: ``-(1/P) dP/dy``."""
    return macaulay_duration(bond, settlement, ytm) / (1.0 + ytm / bond.frequency)


def convexity(bond: Bond, settlement: date, ytm: float) -> float:
    """Second derivative of price with respect to yield, scaled by price."""
    f = bond.frequency
    comps = _pv_components(bond, settlement, ytm)
    price = sum(pv for _, pv in comps)
    second = sum(n * (n + 1) * pv for n, pv in comps) / (1.0 + ytm / f) ** 2
    return second / price / f**2


def dv01(bond: Bond, settlement: date, ytm: float) -> float:
    """Dollar value of one basis point, per 100 face."""
    price = bond.dirty_price(settlement, ytm)
    return modified_duration(bond, settlement, ytm) * price * 1e-4


def risk_report(bond: Bond, settlement: date, clean_price: float) -> RiskReport:
    """Full yield-space risk summary for a bond quoted at ``clean_price``."""
    ytm = bond.yield_to_maturity(settlement, clean_price)
    accrued = bond.accrued_interest(settlement)
    return RiskReport(
        dirty_price=clean_price + accrued,
        clean_price=clean_price,
        accrued=accrued,
        ytm=ytm,
        macaulay_duration=macaulay_duration(bond, settlement, ytm),
        modified_duration=modified_duration(bond, settlement, ytm),
        convexity=convexity(bond, settlement, ytm),
        dv01=dv01(bond, settlement, ytm),
    )


def effective_duration(
    bond: Bond, settlement: date, curve: ZeroCurve, bump: float = 1e-4
) -> float:
    """Duration from a parallel shock to the zero curve rather than the yield."""
    base = bond.price_from_curve(settlement, curve)
    up = bond.price_from_curve(settlement, curve.shifted(bump))
    down = bond.price_from_curve(settlement, curve.shifted(-bump))
    return (down - up) / (2.0 * base * bump)


def key_rate_durations(
    bond: Bond,
    settlement: date,
    curve: ZeroCurve,
    keys: list[float] | None = None,
    bump: float = 1e-4,
) -> dict[float, float]:
    """Partial durations from tent-shaped shocks at each key tenor.

    Key tenors beyond the bond's maturity are dropped, since a shock there
    cannot move the price and would only add noise to the report.  The
    remaining KRDs sum to approximately the effective duration.
    """
    keys = list(keys if keys is not None else DEFAULT_KEY_TENORS)
    last = max(year_fraction(settlement, d, bond.day_count) for d, _ in bond.cashflows(settlement))
    relevant = [k for k in keys if k <= last] or [keys[0]]
    if relevant[-1] < last and len(keys) > len(relevant):
        relevant.append(keys[len(relevant)])  # keep the node that brackets maturity

    base = bond.price_from_curve(settlement, curve)
    out: dict[float, float] = {}
    for k in relevant:
        up = bond.price_from_curve(settlement, curve.with_key_rate_bump(k, bump, relevant))
        down = bond.price_from_curve(settlement, curve.with_key_rate_bump(k, -bump, relevant))
        out[k] = (down - up) / (2.0 * base * bump)
    return out
