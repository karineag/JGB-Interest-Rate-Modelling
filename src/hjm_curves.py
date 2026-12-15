"""Construct JGB discount, zero-rate and forward-rate curves for HJM.

Annual JGB quotes enter as decimal rates and are approximated as par yields
with semiannual coupons. PCHIP supplies coupons on the 0.5--30Y grid; a
sequential par-bond bootstrap supplies discount factors. A natural cubic
spline of log discounts, including P(0)=1, defines continuously compounded
zero rates and instantaneous forwards. Negative rates are permitted.

Missing interior quotes are interpolated. Missing endpoints and the
unobserved 0.5Y quote follow the explicit assumptions in CurveConfig.
Log-discount splines never extrapolate beyond [0, 30] years.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

MATURITIES = tuple(f"{i}Y" for i in range(1, 11)) + ("15Y", "20Y", "30Y")


@dataclass(frozen=True)
class CurveConfig:
    """Assumptions for constructing synthetic par coupons.

    ``flat_1y_par`` copies the synthetic 1Y coupon to 0.5Y; ``fixed_par``
    uses short_par_rate, an annual decimal par rate with semiannual payments.
    Endpoint policy ``flat`` copies the nearest available quote outside the
    observed range; ``raise`` requires both the 1Y and 30Y quotes.
    Repricing tolerance is an absolute annual decimal-rate error.
    """

    short_end: str = "flat_1y_par"
    short_par_rate: float | None = None
    endpoint_extrapolation: str = "flat"
    repricing_tolerance: float = 1e-10

    def __post_init__(self):
        if (self.short_end not in {"flat_1y_par", "fixed_par"}
                or self.endpoint_extrapolation not in {"flat", "raise"}):
            raise ValueError("Use documented short-end and endpoint policies")
        if self.short_end == "fixed_par":
            if self.short_par_rate is None or not np.isfinite(self.short_par_rate):
                raise ValueError("fixed_par requires a finite short_par_rate in decimals")
        if not np.isfinite(self.repricing_tolerance) or self.repricing_tolerance <= 0:
            raise ValueError("repricing_tolerance must be finite and positive")


def _validate_dates(quotes: pd.DataFrame) -> None:
    """Require one observation per date in chronological order."""
    index = quotes.index
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("Quote dates must be present, unique and sorted chronologically")


def load_jgb_yields(path: str | Path) -> pd.DataFrame:
    """Read the 13 MOF percent quotes as decimals, retaining missing yields.

    The first CSV line describes units; '-' denotes a missing quote.
    Dates are sorted; curve construction validates the resulting panel.
    """
    raw = pd.read_csv(path, skiprows=1, na_values=["-"])
    raw["Date"] = pd.to_datetime(raw["Date"], format="%Y/%m/%d", errors="raise")
    quotes = raw.set_index("Date").sort_index().loc[:, list(MATURITIES)]
    return quotes.apply(pd.to_numeric, errors="raise") / 100


def as_tenor_grid(x):
    """Convert tenor coordinates in years to a floating-point array."""
    return np.asarray(x, dtype=float)


@dataclass
class CurvePanel:
    quotes: pd.DataFrame
    par_yields: pd.DataFrame       # Annual par rates, semiannual grid, decimals.
    discounts: pd.DataFrame        # Includes P(t,t)=1 at zero tenor.
    zero_rates: pd.DataFrame       # Continuous compounding, positive tenors.
    forwards: pd.DataFrame         # Instantaneous rates on the requested grid.
    diagnostics: pd.DataFrame      # Quote provenance and repricing errors.
    config: CurveConfig

    def log_discount_spline(self, date) -> CubicSpline:
        """Return the natural C2 log-discount spline; its negative derivative is f."""
        return CubicSpline(
            self.discounts.columns.to_numpy(dtype=float),
            np.log(self.discounts.loc[date].to_numpy()),
            bc_type="natural",
            extrapolate=False,
        )


def prepare_hjm_curves(
    quotes: pd.DataFrame,
    config: CurveConfig | None = None,
    forward_tenors=None,
) -> CurvePanel:
    """Interpolate par coupons, bootstrap discount factors and fit log-P splines.

    Quotes must contain MATURITIES as annual decimal rates, with sorted,
    unique dates and at least two observed quotes per date. NaN denotes a
    missing yield. Requested forward tenors must be finite, strictly
    increasing and within [0, 30]; the default is 0, 0.1, ..., 30 years.
    """
    config = CurveConfig() if config is None else config
    quotes = quotes.loc[:, list(MATURITIES)].astype(float).copy()
    if quotes.empty:
        raise ValueError("Cannot construct curves from an empty quote panel")
    _validate_dates(quotes)
    values = quotes.to_numpy()
    if np.isinf(values).any():
        raise ValueError("Quotes contain infinite yields; use NaN for missing quotes")
    observed_mask = np.isfinite(values)
    insufficient = observed_mask.sum(axis=1) < 2
    if insufficient.any():
        date = quotes.index[insufficient][0]
        raise ValueError(f"At least two observed quotes are required on {date:%Y-%m-%d}")

    tenors = as_tenor_grid(
        np.linspace(0, 30, 301) if forward_tenors is None else forward_tenors
    )
    if (tenors.ndim != 1 or tenors.size == 0 or not np.isfinite(tenors).all()
            or np.any(np.diff(tenors) <= 0) or np.any((tenors < 0) | (tenors > 30))):
        raise ValueError("Forward tenors must be increasing, finite and within [0, 30]")

    observed_tenors = np.array([float(maturity[:-1]) for maturity in MATURITIES])
    coupon_tenors = np.arange(0.5, 30.5, 0.5)
    first = observed_tenors[observed_mask.argmax(axis=1)]
    last = observed_tenors[len(observed_tenors) - 1 - observed_mask[:, ::-1].argmax(axis=1)]
    endpoint_extrapolated = (first > 1) | (last < 30)
    if endpoint_extrapolated.any() and config.endpoint_extrapolation == "raise":
        raise ValueError("Missing 1Y/30Y endpoint quote")

    # Clipping implements flat endpoint extension; PCHIP itself never extrapolates.
    par = np.array([
        PchipInterpolator(observed_tenors[mask], row[mask], extrapolate=False)(
            np.clip(coupon_tenors, observed_tenors[mask][0], observed_tenors[mask][-1])
        )
        for row, mask in zip(values, observed_mask)
    ])
    par[:, 0] = par[:, 1] if config.short_end == "flat_1y_par" else config.short_par_rate

    # P_n = (1 - c_n/2 * sum_{j<n} P_j) / (1 + c_n/2).
    # The running sum excludes P_0: no coupon is paid at the valuation date.
    discounts = np.ones((len(quotes), len(coupon_tenors) + 1))
    coupon_sum = np.zeros(len(quotes))
    for column, coupon in enumerate(par.T, start=1):
        denominator = 1 + 0.5 * coupon
        numerator = 1 - 0.5 * coupon * coupon_sum
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            discount = numerator / denominator
        if (np.any(denominator <= 0) or not np.isfinite(discount).all()
                or np.any(discount <= 0)):
            raise ValueError(f"Par coupons imply invalid discounts at {column / 2:g}Y")
        discounts[:, column] = discount
        coupon_sum += discount

    # Recover annual par rates from the discount factors as an independent check.
    repriced = 2 * (1 - discounts[:, 1:]) / np.cumsum(discounts[:, 1:], axis=1)
    par_error = np.max(np.abs(repriced - par), axis=1)
    observed_columns = (2 * observed_tenors).astype(int) - 1
    observed_error = np.max(
        np.where(observed_mask, np.abs(repriced[:, observed_columns] - values), 0),
        axis=1,
    )
    if max(par_error.max(), observed_error.max()) > config.repricing_tolerance:
        raise ValueError("Par repricing error exceeds repricing_tolerance")

    knots = np.r_[0, coupon_tenors]
    spline = CubicSpline(
        knots, np.log(discounts), axis=1, bc_type="natural", extrapolate=False
    )
    diagnostics = pd.DataFrame({
        "observed_quotes": observed_mask.sum(axis=1),
        "all_quotes_observed": observed_mask.all(axis=1),
        "first_observed_tenor": first,
        "last_observed_tenor": last,
        "endpoint_extrapolated": endpoint_extrapolated,
        "short_end_assumed": True,
        "min_discount": discounts.min(axis=1),
        "max_par_error": par_error,
        "max_observed_par_error": observed_error,
    }, index=quotes.index)

    def frame(array, columns):
        return pd.DataFrame(array, index=quotes.index, columns=columns)

    return CurvePanel(
        quotes=quotes,
        par_yields=frame(par, coupon_tenors),
        discounts=frame(discounts, knots),
        zero_rates=frame(-np.log(discounts[:, 1:]) / coupon_tenors, coupon_tenors),
        forwards=frame(-spline(tenors, 1), tenors),
        diagnostics=diagnostics,
        config=config,
    )
