"""Command-line interface for bondlab."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

from .bond import Bond
from .curve import bootstrap, load_par_yields
from .risk import (
    DEFAULT_KEY_TENORS,
    effective_duration,
    key_rate_durations,
    risk_report,
)

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "par_yields.csv"


def _parse_date(text: str) -> date:
    return datetime.strptime(text, "%Y-%m-%d").date()


def _build_curve(path: str | Path):
    return bootstrap(load_par_yields(path))


def _rule(width: int = 62) -> str:
    return "-" * width


def cmd_curve(args: argparse.Namespace) -> int:
    curve = _build_curve(args.data)
    print(f"Bootstrapped zero curve from {args.data}")
    print(_rule())
    print(f"{'Tenor':>7}  {'Zero %':>9}  {'Disc factor':>12}  {'Par check %':>12}")
    print(_rule())
    show = [t for t in curve.tenors if abs(t * 2 - round(t * 2)) < 1e-9 and t in (
        0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0)]
    for t in show:
        print(
            f"{t:>7.1f}  {curve.zero_rate(t) * 100:>9.4f}  "
            f"{curve.discount_factor(t):>12.6f}  {curve.par_yield(t) * 100:>12.4f}"
        )
    print(_rule())
    print(
        "Forward 5y5y: "
        f"{curve.forward_rate(5.0, 10.0) * 100:.4f}%   "
        f"2s10s slope: {(curve.zero_rate(10.0) - curve.zero_rate(2.0)) * 1e4:+.1f}bp"
    )
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    bond = Bond(
        maturity=_parse_date(args.maturity),
        coupon=args.coupon / 100.0,
        frequency=args.frequency,
        day_count=args.day_count,
    )
    settle = _parse_date(args.settlement)

    print(f"{args.coupon:.3f}% due {args.maturity}   settle {args.settlement}")
    print(_rule())
    if args.yield_pct is not None:
        y = args.yield_pct / 100.0
        clean = bond.clean_price(settle, y)
        print(f"{'Yield to maturity':<26}{args.yield_pct:>14.6f} %")
        print(f"{'Clean price':<26}{clean:>14.6f}")
    else:
        clean = args.price
        y = bond.yield_to_maturity(settle, clean)
        print(f"{'Clean price':<26}{clean:>14.6f}")
        print(f"{'Yield to maturity':<26}{y * 100:>14.6f} %")
    print(f"{'Accrued interest':<26}{bond.accrued_interest(settle):>14.6f}")
    print(f"{'Dirty price':<26}{clean + bond.accrued_interest(settle):>14.6f}")

    curve = _build_curve(args.data)
    curve_px = bond.price_from_curve(settle, curve)
    spread = bond.z_spread(settle, curve, clean)
    print(_rule())
    print(f"{'Curve (dirty) price':<26}{curve_px:>14.6f}")
    print(f"{'Z-spread vs curve':<26}{spread * 1e4:>14.2f} bp")

    print(_rule())
    print(f"{'Date':<14}{'Cash flow':>14}{'Disc factor':>16}{'PV':>14}")
    flows = bond.cashflows(settle)
    head = flows if args.all_flows else flows[:3]
    from .daycount import year_fraction

    for d, amt in head:
        t = year_fraction(settle, d, bond.day_count)
        df = curve.discount_factor(t)
        print(f"{d.isoformat():<14}{amt:>14.4f}{df:>16.6f}{amt * df:>14.4f}")
    if not args.all_flows and len(flows) > 3:
        print(f"... {len(flows) - 3} more cash flows (--all-flows to show)")
    return 0


def cmd_risk(args: argparse.Namespace) -> int:
    bond = Bond(
        maturity=_parse_date(args.maturity),
        coupon=args.coupon / 100.0,
        frequency=args.frequency,
        day_count=args.day_count,
    )
    settle = _parse_date(args.settlement)
    rpt = risk_report(bond, settle, args.price)

    print(f"{args.coupon:.3f}% due {args.maturity}   settle {args.settlement}")
    print(_rule())
    print(f"{'Clean price':<26}{rpt.clean_price:>14.6f}")
    print(f"{'Accrued interest':<26}{rpt.accrued:>14.6f}")
    print(f"{'Dirty price':<26}{rpt.dirty_price:>14.6f}")
    print(f"{'Yield to maturity':<26}{rpt.ytm * 100:>14.6f} %")
    print(_rule())
    print(f"{'Macaulay duration':<26}{rpt.macaulay_duration:>14.6f} yrs")
    print(f"{'Modified duration':<26}{rpt.modified_duration:>14.6f} yrs")
    print(f"{'Convexity':<26}{rpt.convexity:>14.6f}")
    print(f"{'DV01 (per 100 face)':<26}{rpt.dv01:>14.6f}")
    print(_rule())
    print("Scenario P&L on dirty price (duration + convexity estimate vs full reprice)")
    print(f"{'Shock':>8}{'Estimate':>14}{'Actual':>14}{'Error':>12}")
    for bp in (-100, -50, -25, 25, 50, 100):
        dy = bp / 1e4
        est = rpt.estimate_price_change(dy)
        actual = bond.dirty_price(settle, rpt.ytm + dy) - rpt.dirty_price
        print(f"{bp:>6}bp{est:>14.6f}{actual:>14.6f}{est - actual:>12.6f}")

    curve = _build_curve(args.data)
    krds = key_rate_durations(bond, settle, curve, DEFAULT_KEY_TENORS)
    print(_rule())
    print("Key-rate durations (tent shocks on the bootstrapped zero curve)")
    for tenor, krd in krds.items():
        bar = "#" * max(1, int(round(krd * 4))) if krd > 0 else ""
        print(f"{tenor:>6.1f}y {krd:>9.5f}  {bar}")
    print(f"{'sum':>6}  {sum(krds.values()):>9.5f}")
    print(f"{'effective duration':<26}{effective_duration(bond, settle, curve):>10.5f} yrs")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bondlab",
        description="Bootstrap a zero curve and run fixed-income pricing and risk analytics.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data", default=str(DEFAULT_DATA), help="par-yield CSV")

    c = sub.add_parser("curve", help="bootstrap and display the zero curve")
    add_common(c)
    c.set_defaults(func=cmd_curve)

    def add_bond_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--maturity", required=True, help="YYYY-MM-DD")
        sp.add_argument("--coupon", required=True, type=float, help="annual coupon in percent")
        sp.add_argument("--settlement", required=True, help="YYYY-MM-DD")
        sp.add_argument("--frequency", type=int, default=2, choices=[1, 2, 4, 12])
        sp.add_argument(
            "--day-count",
            default="ACT/ACT",
            choices=["30/360", "ACT/360", "ACT/365F", "ACT/ACT"],
        )
        add_common(sp)

    pr = sub.add_parser("price", help="price a bond and decompose its cash flows")
    add_bond_args(pr)
    g = pr.add_mutually_exclusive_group(required=True)
    g.add_argument("--price", type=float, help="clean price, solve for yield")
    g.add_argument("--yield-pct", type=float, help="yield in percent, solve for price")
    pr.add_argument("--all-flows", action="store_true", help="print every cash flow")
    pr.set_defaults(func=cmd_price)

    rk = sub.add_parser("risk", help="duration, convexity, DV01 and key-rate durations")
    add_bond_args(rk)
    rk.add_argument("--price", required=True, type=float, help="clean price")
    rk.set_defaults(func=cmd_risk)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
