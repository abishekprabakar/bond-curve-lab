"""Fixed-rate bullet bond: cash flows, accrued interest, price and yield."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .curve import FREQ as CURVE_FREQ
from .curve import ZeroCurve
from .daycount import coupon_schedule, previous_coupon_date, year_fraction


@dataclass(frozen=True)
class Bond:
    """A fixed-rate bullet bond quoted on a 100 face value.

    ``coupon`` and all yields are decimals (0.045 == 4.5%).
    """

    maturity: date
    coupon: float
    frequency: int = 2
    face: float = 100.0
    day_count: str = "ACT/ACT"

    def coupon_dates(self, settlement: date) -> list[date]:
        """Remaining coupon dates after ``settlement``."""
        return coupon_schedule(settlement, self.maturity, self.frequency)

    def cashflows(self, settlement: date) -> list[tuple[date, float]]:
        """Remaining ``(date, amount)`` cash flows, principal folded into the last."""
        dates = self.coupon_dates(settlement)
        cpn = self.face * self.coupon / self.frequency
        flows = [(d, cpn) for d in dates]
        last_d, last_amt = flows[-1]
        flows[-1] = (last_d, last_amt + self.face)
        return flows

    def _period_fraction(self, settlement: date) -> float:
        """Fraction of the current coupon period still to run (``w`` in [0, 1])."""
        prev = previous_coupon_date(settlement, self.maturity, self.frequency)
        nxt = self.coupon_dates(settlement)[0]
        full = year_fraction(prev, nxt, self.day_count)
        elapsed = year_fraction(prev, settlement, self.day_count)
        if full <= 0:
            raise ValueError("degenerate coupon period")
        return 1.0 - elapsed / full

    def accrued_interest(self, settlement: date) -> float:
        """Coupon earned by the seller but not yet paid."""
        w = self._period_fraction(settlement)
        return self.face * self.coupon / self.frequency * (1.0 - w)

    def _discount_exponents(self, settlement: date) -> list[float]:
        """Time to each cash flow measured in coupon periods."""
        w = self._period_fraction(settlement)
        return [k + w for k in range(len(self.cashflows(settlement)))]

    def dirty_price(self, settlement: date, ytm: float) -> float:
        """Price including accrued interest, from a yield to maturity."""
        f = self.frequency
        amounts = [amt for _, amt in self.cashflows(settlement)]
        exps = self._discount_exponents(settlement)
        return sum(a / (1.0 + ytm / f) ** n for a, n in zip(amounts, exps))

    def clean_price(self, settlement: date, ytm: float) -> float:
        """Quoted price, i.e. dirty price less accrued interest."""
        return self.dirty_price(settlement, ytm) - self.accrued_interest(settlement)

    def yield_to_maturity(
        self,
        settlement: date,
        clean_price: float,
        tol: float = 1e-12,
        max_iter: int = 100,
    ) -> float:
        """Invert :meth:`clean_price` for the yield.

        Newton-Raphson with an analytic derivative, falling back to bisection
        on the (rare) steps that leave the bracket -- deep-discount perpetual-
        like bonds can otherwise send Newton off to a negative yield.
        """
        target = clean_price + self.accrued_interest(settlement)
        f = self.frequency
        amounts = [amt for _, amt in self.cashflows(settlement)]
        exps = self._discount_exponents(settlement)

        def pv(y: float) -> float:
            return sum(a / (1.0 + y / f) ** n for a, n in zip(amounts, exps))

        def dpv(y: float) -> float:
            return sum(
                -n * a / f / (1.0 + y / f) ** (n + 1) for a, n in zip(amounts, exps)
            )

        lo, hi = -0.99 * f, 5.0
        if pv(lo) < target or pv(hi) > target:
            raise ValueError("price is outside the solvable yield range [-99%, 500%]")

        y = max(self.coupon, 0.01)
        for _ in range(max_iter):
            diff = pv(y) - target
            if abs(diff) < tol:
                return y
            if diff > 0:
                lo = y
            else:
                hi = y
            slope = dpv(y)
            step = y - diff / slope if slope != 0 else y
            y = step if lo < step < hi else 0.5 * (lo + hi)
        return y

    def price_from_curve(self, settlement: date, curve: ZeroCurve) -> float:
        """Dirty price obtained by discounting each cash flow off ``curve``."""
        total = 0.0
        for d, amt in self.cashflows(settlement):
            t = year_fraction(settlement, d, self.day_count)
            total += amt * curve.discount_factor(t)
        return total

    def z_spread(
        self,
        settlement: date,
        curve: ZeroCurve,
        clean_price: float,
        tol: float = 1e-12,
        max_iter: int = 200,
    ) -> float:
        """Constant spread over ``curve`` that reproduces ``clean_price``.

        Solved by bisection, which is safe here because the price is strictly
        decreasing in the spread.
        """
        target = clean_price + self.accrued_interest(settlement)
        times = [
            year_fraction(settlement, d, self.day_count) for d, _ in self.cashflows(settlement)
        ]
        amounts = [amt for _, amt in self.cashflows(settlement)]

        def pv(s: float) -> float:
            return sum(
                a * (1.0 + (curve.zero_rate(t) + s) / CURVE_FREQ) ** (-CURVE_FREQ * t)
                for a, t in zip(amounts, times)
            )

        lo, hi = -0.20, 1.0
        if not (pv(hi) <= target <= pv(lo)):
            raise ValueError("price implies a z-spread outside [-2000bp, +10000bp]")
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            if pv(mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BondQuote:
    """A bond plus the settlement date and clean price it was quoted at."""

    bond: Bond
    settlement: date
    clean_price: float
    label: str = field(default="")

    @property
    def ytm(self) -> float:
        return self.bond.yield_to_maturity(self.settlement, self.clean_price)
