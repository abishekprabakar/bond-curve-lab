# bond-curve-lab

A dependency-free fixed-income analytics toolkit in pure Python. It bootstraps a
zero-coupon curve from quoted par yields, prices fixed-rate bonds off either a
yield or that curve, and measures interest-rate risk down to key-rate durations.

Quoted Treasury curves are *par* curves — the coupon that prices a bond at 100 —
so you cannot discount cash flows with them directly. `bond-curve-lab` strips them
into spot rates first, then does everything else on top of that.

Standard library only. No numpy, no pandas, no network calls, no API keys.

## What's in it

**Curve construction** (`bondlab/curve.py`)

- Semiannual par-yield bootstrap, node by node, with linear interpolation of
  quotes onto the accrual grid
- Zero rates, discount factors, forward rates, and par-yield round-tripping
- Parallel shifts and tent-shaped key-rate shocks

**Day-count conventions** (`bondlab/daycount.py`)

- `30/360` (US bond basis), `ACT/360`, `ACT/365F`, `ACT/ACT` (ISDA)
- Coupon schedules generated backwards from maturity, so the final period is
  always a full one — which is how bonds are actually structured

**Bond pricing** (`bondlab/bond.py`)

- Clean price, dirty price, accrued interest, arbitrary coupon frequency
- Yield to maturity by Newton-Raphson with an analytic derivative, falling back
  to bisection when a step leaves the bracket
- Pricing off the zero curve, and the z-spread that reconciles curve to market

**Risk** (`bondlab/risk.py`)

- Macaulay duration, modified duration, convexity, DV01 — all analytic, not bumped
- Effective duration and key-rate durations from curve shocks
- Second-order scenario P&L with the full-reprice error shown alongside

## Install and run

```bash
git clone https://github.com/abishekprabakar/bond-curve-lab.git
cd bond-curve-lab
python3 -m bondlab.cli curve
```

Nothing to install — Python 3.10+ is the only requirement. To run the test suite:

```bash
pip install pytest
python3 -m pytest -q
```

## Sample output

### Bootstrapping the curve

```
$ python3 -m bondlab.cli curve

Bootstrapped zero curve from data/par_yields.csv
--------------------------------------------------------------
  Tenor     Zero %   Disc factor   Par check %
--------------------------------------------------------------
    0.5     4.3100      0.978905        4.3100
    1.0     4.0575      0.960627        4.0600
    2.0     3.7728      0.927972        3.7800
    3.0     3.7025      0.895780        3.7100
    5.0     3.7906      0.828818        3.7900
    7.0     4.0016      0.757793        3.9800
   10.0     4.2187      0.658703        4.1700
   15.0     4.4941      0.513422        4.3950
   20.0     4.8114      0.386401        4.6200
   25.0     4.8535      0.301530        4.6650
   30.0     4.9159      0.232951        4.7100
--------------------------------------------------------------
Forward 5y5y: 4.6477%   2s10s slope: +44.6bp
```

The **Par check** column reprices a par bond off the stripped curve. At every
quoted tenor it returns the original quote to machine precision — that round-trip
is the bootstrap's correctness proof, and it's enforced as a test.

### Pricing a bond

```
$ python3 -m bondlab.cli price --maturity 2035-08-15 --coupon 4.0 \
      --settlement 2025-11-03 --price 97.50

4.000% due 2035-08-15   settle 2025-11-03
--------------------------------------------------------------
Clean price                    97.500000
Yield to maturity               4.315326 %
Accrued interest                0.869565
Dirty price                    98.369565
--------------------------------------------------------------
Curve (dirty) price            99.611902
Z-spread vs curve                  15.85 bp
--------------------------------------------------------------
Date               Cash flow     Disc factor            PV
2026-02-15            2.0000        0.987923        1.9758
2026-08-15            2.0000        0.968302        1.9366
2027-02-15            2.0000        0.950663        1.9013
... 17 more cash flows (--all-flows to show)
```

The bond is trading 1.24 points below what the curve says it's worth, which shows
up as a +15.85bp z-spread.

### Risk report

```
$ python3 -m bondlab.cli risk --maturity 2035-08-15 --coupon 4.0 \
      --settlement 2025-11-03 --price 97.50

--------------------------------------------------------------
Macaulay duration               8.095800 yrs
Modified duration               7.924810 yrs
Convexity                      74.812836
DV01 (per 100 face)             0.077956
--------------------------------------------------------------
Scenario P&L on dirty price (duration + convexity estimate vs full reprice)
   Shock      Estimate        Actual       Error
  -100bp      8.163566      8.176448   -0.012882
   -50bp      3.989792      3.991380   -0.001588
   -25bp      1.971898      1.972095   -0.000197
    25bp     -1.925902     -1.926097    0.000195
    50bp     -3.805809     -3.807355    0.001546
   100bp     -7.427636     -7.439838    0.012203
--------------------------------------------------------------
Key-rate durations (tent shocks on the bootstrapped zero curve)
   0.5y   0.03387  #
   2.0y   0.19944  #
   5.0y   0.98433  ####
  10.0y   6.71090  ###########################
   sum    7.92854
effective duration           7.92854 yrs
```

Two things worth noticing. The scenario error flips sign around zero because the
price function's third derivative is negative — a duration-plus-convexity estimate
over-states the loss when yields rise and under-states the gain when they fall.
And the key-rate durations sum to the effective duration, with 85% of the risk
sitting in the 10y bucket, exactly where a bullet bond's risk belongs.

## Library use

```python
from datetime import date
from bondlab import Bond, bootstrap, load_par_yields, risk_report, key_rate_durations

curve = bootstrap(load_par_yields("data/par_yields.csv"))
bond = Bond(maturity=date(2035, 8, 15), coupon=0.04)
settle = date(2025, 11, 3)

curve.zero_rate(10.0)                      # 0.042187
curve.forward_rate(5.0, 10.0)              # 0.046477  (5y5y forward)

r = risk_report(bond, settle, clean_price=97.50)
r.ytm                                      # 0.043153
r.modified_duration                        # 7.9248
r.dv01                                     # 0.077956 per 100 face
r.estimate_price_change(dy=0.0025)         # -1.9259

bond.z_spread(settle, curve, 97.50)        # 0.001585  (15.85bp)
key_rate_durations(bond, settle, curve)    # {0.5: 0.034, 2.0: 0.199, 5.0: 0.984, 10.0: 6.711}
```

## Data

`data/par_yields.csv` holds a realistic upward-sloping US Treasury par curve with
a mild short-end inversion. Point `--data` at any CSV with `tenor_years` and
`par_yield_pct` columns to use your own quotes.

## Two conventions worth knowing about

**Compounding.** Everything on the curve is quoted semiannually, matching US
Treasury market convention. Bond yields use the bond's own coupon frequency.

**Time.** Yield-based pricing discounts in *coupon periods* (`k + w`, the street
convention); curve-based pricing discounts in *calendar years* under the bond's
day-count convention. Under `30/360` these coincide exactly and the two prices
agree to the last digit. Under `ACT/ACT` half-year periods run 181–184 days, so
they drift apart by well under a cent per 100 face on a 10-year bond. Both
behaviours are pinned down by tests rather than left to chance.

## Tests

68 tests covering day-count edge cases (month-end clamping, leap years,
antisymmetry), curve identities (a flat par curve bootstraps to itself, par
round-trip, forward/discount-factor consistency), pricing (closed-form annuity
cross-check, yield-solver inversion across coupons and frequencies, deep-discount
cases that break naive Newton), and risk (analytic derivatives checked against
central differences, KRDs summing to effective duration).

```bash
$ python3 -m pytest -q
....................................................................     [100%]
68 passed in 0.07s
```

## License

MIT — see [LICENSE](LICENSE).
