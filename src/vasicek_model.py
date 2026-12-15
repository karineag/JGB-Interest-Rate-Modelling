"""One-factor Vasicek estimation and in-sample analysis for the JGB dataset.

Each maturity is fitted separately within each monetary-policy regime.
Input JGB quotes are percentages; model rates and distributions use decimals.
Negative kappa is retained, and exprel gives stable transitions near kappa=0.
Plotting and regime settings belong in vasicek.ipynb.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import exprel
from scipy.stats import kurtosis, norm, probplot, skew

DT = 1 / 252
MATURITIES = ("1Y", "5Y", "10Y", "20Y", "30Y")


def load_jgb_data(path):
    """Read the JGB percent quotes, interpreting '-' as missing."""
    return pd.read_csv(path, skiprows=1, na_values=["-"], parse_dates=["Date"])


def fit_vasicek(r, dt=DT):
    """Fit the exact daily AR(1) representation by OLS; rates are decimals."""
    r = np.asarray(r, dtype=float)
    if len(r) < 4 or not np.isfinite(r).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Vasicek fitting requires four finite rates and a positive finite dt")
    x, y = r[:-1], r[1:]
    model = sm.OLS(y, sm.add_constant(x)).fit()
    a, b = model.params
    if b <= 0:
        raise ValueError("The fitted AR(1) slope must be positive for a real Vasicek model")
    kappa = -np.log(b) / dt
    drift = a / (dt * exprel(-kappa * dt))
    theta = drift / kappa if kappa != 0 else np.nan
    # The report uses n - 1 for n observation pairs, rather than the OLS n - 2.
    var_eps = np.var(model.resid, ddof=1)
    sigma = np.sqrt(var_eps / (dt * exprel(-2 * kappa * dt)))
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "drift": drift}


def vasicek_distribution(r0, params, h, dt=DT):
    """Exact conditional mean and SD for h trading steps, in decimal units."""
    kappa, sigma = params["kappa"], params["sigma"]
    drift = params["drift"] if "drift" in params else kappa * params["theta"]
    tau = np.asarray(h) * dt
    mean = r0 + (drift - kappa * r0) * tau * exprel(-kappa * tau)
    variance = sigma**2 * tau * exprel(-2 * kappa * tau)
    return mean, np.sqrt(variance)


def regime_samples(data, maturity, regimes):
    """Select chronological yields in each left-inclusive regime window.

    Keep missing rows so fitting rejects incomplete samples instead of treating
    a multi-observation gap as a single daily transition.
    """
    sample = data.sort_values("Date")
    for name, (start, end) in regimes.items():
        yield name, sample.loc[sample["Date"].between(start, end, inclusive="left")]


def estimate_regime_parameters(data, maturity, regimes, dt=DT, include_drift=False):
    """Parameter table for one maturity, with theta and sigma in decimal units."""
    results = []
    for name, subset in regime_samples(data, maturity, regimes):
        params = fit_vasicek(subset[maturity].to_numpy() / 100, dt)
        row = {
            "Maturity": maturity, "Regime": name, "N": len(subset),
            **{key: params[key] for key in ("kappa", "theta", "sigma")},
            "Mean-reverting": params["kappa"] > 0,
        }
        if include_drift:
            row["drift"] = params["drift"]
        results.append(row)
    return pd.DataFrame(results)


def evaluate_regime_fit(data, maturity, regimes, dt=DT):
    """One-day in-sample RMSE and MAE in basis points."""
    results = []
    for name, subset in regime_samples(data, maturity, regimes):
        rates = subset[maturity].to_numpy() / 100
        params = fit_vasicek(rates, dt)
        predicted, _ = vasicek_distribution(rates[:-1], params, 1, dt)
        error = rates[1:] - predicted
        results.append({
            "Maturity": maturity, "Regime": name,
            "RMSE (bp)": np.sqrt(np.mean(error**2)) * 10000,
            "MAE (bp)": np.mean(abs(error)) * 10000,
        })
    return pd.DataFrame(results)


@dataclass
class VasicekRegimeFit:
    maturity: str
    regime: str
    dates: pd.DatetimeIndex
    rates: np.ndarray
    params: dict
    mean: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    coverage: float                 # percent; excludes the known initial yield


def fit_regime_distributions(data, maturity, regimes, dt=DT, confidence=.90):
    """Fit each full regime and condition its distribution on the first yield."""
    results = {}
    quantile = norm.ppf((1 + confidence) / 2)
    for name, subset in regime_samples(data, maturity, regimes):
        rates = subset[maturity].to_numpy() / 100
        params = fit_vasicek(rates, dt)
        mean, std = vasicek_distribution(rates[0], params, np.arange(len(rates)), dt)
        lower, upper = mean - quantile * std, mean + quantile * std
        coverage = 100*np.mean((rates[1:] >= lower[1:]) & (rates[1:] <= upper[1:]))
        results[name] = VasicekRegimeFit(
            maturity, name, pd.DatetimeIndex(subset["Date"]), rates, params,
            mean, std, lower, upper, coverage,
        )
    return results


def in_sample_interval_statistics(fitted_curves):
    """Describe the exact fixed-origin intervals already used in the figures.

    Each maturity/regime uses its own full-regime estimates and initial yield.
    Both inclusion and mean interval width exclude the known initial yield,
    whose interval has zero width. These are descriptive in-sample statistics,
    not rolling forecasts or an assessment of calibrated real-world coverage.
    Rates and bounds are decimals; multiply interval widths by 10,000 for bp.
    """
    rows = []
    for maturity, fits in fitted_curves.items():
        for regime, fit in fits.items():
            included = ((fit.rates[1:] >= fit.lower[1:])
                        & (fit.rates[1:] <= fit.upper[1:]))
            rows.append({
                "Maturity": maturity, "Regime": regime,
                "N": len(fit.rates), "Evaluated observations": len(included),
                "Inclusion (%)": 100 * included.mean(),
                "Mean interval width (bp)": (fit.upper[1:] - fit.lower[1:]).mean() * 10000,
            })
    return pd.DataFrame(rows)


def standardised_residuals(fits, dt=DT):
    """One-day innovations using the already-fitted full-regime parameters."""
    rows = []
    for name, fit in fits.items():
        mean, std = vasicek_distribution(fit.rates[:-1], fit.params, 1, dt)
        rows.append(pd.DataFrame({
            "Regime": name, "Date": fit.dates[1:].to_numpy(),
            "Observed rate": fit.rates[1:], "Conditional mean": mean,
            "Conditional std": std,
            "Standardised residual": (fit.rates[1:] - mean) / std,
        }))
    return pd.concat(rows, ignore_index=True)


@dataclass
class ResidualPlotData:
    values: dict
    qq_values: dict
    summary: pd.DataFrame
    limits: tuple
    bins: np.ndarray
    normal_grid: np.ndarray
    normal_density: np.ndarray
    qq_limit: float


def prepare_residual_diagnostics(diagnostics):
    """Normal-reference quantiles, moments and shared histogram coordinates."""
    values, qq_values, summaries = {}, {}, []
    for regime, group in diagnostics.groupby("Regime", sort=False):
        z = group["Standardised residual"].to_numpy()
        values[regime] = z
        qq_values[regime] = probplot(z, dist="norm", fit=False)
        summaries.append({
            "Regime": regime, "N": len(z), "Mean": z.mean(), "SD": z.std(ddof=1),
            "Skewness": skew(z, bias=False),
            "Excess kurtosis": kurtosis(z, fisher=True, bias=False),
            "Outside 95% normal band (%)": 100*np.mean(abs(z) > norm.ppf(.975)),
        })
    all_values = np.concatenate(list(values.values()))
    low, high = np.floor(all_values.min()*4)/4, np.ceil(all_values.max()*4)/4
    bins = np.arange(low, high+.125, .25)
    grid = np.linspace(low, high, 600)
    qq_limit = max(abs(q).max() for q, _ in qq_values.values()) + .1
    return ResidualPlotData(
        values, qq_values, pd.DataFrame(summaries).set_index("Regime"),
        (low, high), bins, grid, norm.pdf(grid), qq_limit,
    )
