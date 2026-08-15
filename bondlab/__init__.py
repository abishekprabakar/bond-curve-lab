"""bondlab - a dependency-free fixed-income analytics toolkit.

Bootstrap a zero-coupon curve from quoted par yields, price fixed-rate bonds
off either a yield or the curve, and measure interest-rate risk.
"""

from .bond import Bond, BondQuote
from .curve import ZeroCurve, bootstrap, load_par_yields
from .daycount import coupon_schedule, year_fraction
from .risk import (
    RiskReport,
    convexity,
    dv01,
    effective_duration,
    key_rate_durations,
    macaulay_duration,
    modified_duration,
    risk_report,
)

__version__ = "0.1.0"

__all__ = [
    "Bond",
    "BondQuote",
    "ZeroCurve",
    "bootstrap",
    "load_par_yields",
    "year_fraction",
    "coupon_schedule",
    "RiskReport",
    "risk_report",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "effective_duration",
    "key_rate_durations",
    "__version__",
]
