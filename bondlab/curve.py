"""Zero-coupon curve construction by bootstrapping par yields.

A par yield is the coupon rate that makes a bond price at exactly 100.  Quoted
Treasury curves are par curves, so discounting cash flows requires stripping
them into zero-coupon (spot) rates first.  That is what the bootstrap below
does, one semiannual node at a time:

    100 = (c/2)*100 * sum_{i<n} DF(t_i)  +  (1 + c/2)*100 * DF(t_n)

Everything on this curve is quoted with semiannual compounding, matching US
Treasury market convention.
"""

from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

FREQ = 2  # semiannual compounding throughout


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    """Linear interpolation with flat extrapolation beyond the end nodes."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_left(xs, x)
    if xs[i] == x:
        return ys[i]
    x0, x1 = xs[i - 1], xs[i]
    y0, y1 = ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@dataclass(frozen=True)
class ZeroCurve:
    """A zero-coupon curve: tenors in years mapped to semiannual spot rates."""

    tenors: tuple[float, ...]
    zeros: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.zeros):
            raise ValueError("tenors and zeros must have the same length")
        if not self.tenors:
            raise ValueError("curve needs at least one node")
        if list(self.tenors) != sorted(self.tenors):
            raise ValueError("tenors must be sorted ascending")

    def zero_rate(self, t: float) -> float:
        """Semiannually compounded zero rate at time ``t`` (years)."""
        return _interp(t, list(self.tenors), list(self.zeros))

    def discount_factor(self, t: float) -> float:
        """Present value of 1.0 paid at time ``t`` (years)."""
        if t <= 0:
            return 1.0
        return (1.0 + self.zero_rate(t) / FREQ) ** (-FREQ * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simple-basis forward rate between ``t1`` and ``t2``, semiannual basis."""
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1")
        ratio = self.discount_factor(t1) / self.discount_factor(t2)
        return FREQ * (ratio ** (1.0 / (FREQ * (t2 - t1))) - 1.0)

    def par_yield(self, t: float) -> float:
        """The coupon that prices a bond maturing at ``t`` to par."""
        grid = [i / FREQ for i in range(1, int(round(t * FREQ)) + 1)]
        annuity = sum(self.discount_factor(u) for u in grid)
        if annuity == 0:
            raise ValueError("degenerate annuity")
        return FREQ * (1.0 - self.discount_factor(t)) / annuity

    def shifted(self, bump: float) -> "ZeroCurve":
        """Parallel shift of every zero rate by ``bump`` (in decimal)."""
        return ZeroCurve(self.tenors, tuple(z + bump for z in self.zeros))

    def with_key_rate_bump(self, key: float, bump: float, keys: list[float]) -> "ZeroCurve":
        """Bump the curve with a triangular (tent) shape centred on ``key``.

        The bump is full size at ``key`` and decays linearly to zero at the
        neighbouring key tenors, which is the standard key-rate-duration shock.
        """
        if key not in keys:
            raise ValueError(f"{key} is not one of the key tenors {keys}")
        i = keys.index(key)
        lo = keys[i - 1] if i > 0 else None
        hi = keys[i + 1] if i < len(keys) - 1 else None

        def weight(t: float) -> float:
            if t == key:
                return 1.0
            if t < key:
                if lo is None:
                    return 1.0  # flat shock on the short wing
                return max(0.0, (t - lo) / (key - lo))
            if hi is None:
                return 1.0  # flat shock on the long wing
            return max(0.0, (hi - t) / (hi - key))

        return ZeroCurve(
            self.tenors,
            tuple(z + bump * weight(t) for t, z in zip(self.tenors, self.zeros)),
        )


def bootstrap(par_yields: dict[float, float], max_tenor: float | None = None) -> ZeroCurve:
    """Strip a par-yield curve into a semiannual zero curve.

    ``par_yields`` maps tenor in years to par rate in decimal (0.0425 = 4.25%).
    Quotes are first interpolated onto a semiannual grid, then bootstrapped
    node by node.  Tenors of six months or less are treated as zero-coupon,
    which is exact: a single-cash-flow bond's par rate *is* its spot rate.
    """
    if not par_yields:
        raise ValueError("par_yields is empty")

    quoted_t = sorted(par_yields)
    quoted_y = [par_yields[t] for t in quoted_t]
    end = max_tenor if max_tenor is not None else quoted_t[-1]

    grid = [i / FREQ for i in range(1, int(round(end * FREQ)) + 1)]
    par_on_grid = [_interp(t, quoted_t, quoted_y) for t in grid]

    dfs: list[float] = []
    zeros: list[float] = []
    running_annuity = 0.0

    for t, c in zip(grid, par_on_grid):
        df = (1.0 - (c / FREQ) * running_annuity) / (1.0 + c / FREQ)
        if df <= 0:
            raise ValueError(f"bootstrap produced a non-positive discount factor at t={t}")
        dfs.append(df)
        running_annuity += df
        zeros.append(FREQ * (df ** (-1.0 / (FREQ * t)) - 1.0))

    return ZeroCurve(tuple(grid), tuple(zeros))


def load_par_yields(path: str | Path) -> dict[float, float]:
    """Read a two-column CSV of ``tenor_years,par_yield_pct`` into a dict."""
    out: dict[float, float] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[float(row["tenor_years"])] = float(row["par_yield_pct"]) / 100.0
    if not out:
        raise ValueError(f"no rows parsed from {path}")
    return out
