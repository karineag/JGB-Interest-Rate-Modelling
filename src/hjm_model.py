"""PCA diffusion, Gaussian Musiela HJM and rolling evaluation for the JGB study.

Inputs follow the grids, decimal-rate units and sorted dates prepared by
hjm_curves.py. PCA fits demeaned daily forward changes, annualised using dt.
Simulation uses the risk-neutral HJM drift, forward-difference transport and
flat forward continuation at the final tenor. Plotting is kept in HJM.ipynb.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from hjm_curves import as_tenor_grid

DT = 1 / 252


def _positive_dt(dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")


def _grid(tenors):
    """Require an integration/transport grid starting at zero."""
    x = as_tenor_grid(tenors)
    if (x.ndim != 1 or x.size < 2 or not np.isfinite(x).all()
            or x[0] != 0 or np.any(np.diff(x) <= 0)):
        raise ValueError("Tenors must be finite, increasing and start at zero (at least two points)")
    return x


def _dated_index(index):
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("Dates must be a sorted, unique DatetimeIndex without missing dates")


def _factor_arrays(tenors, sigma):
    x = _grid(tenors)
    sigma = np.asarray(sigma, dtype=float)
    if (sigma.ndim != 2 or sigma.shape[0] != len(x) or sigma.shape[1] == 0
            or not np.isfinite(sigma).all()):
        raise ValueError("sigma must be a finite (tenor, factor) array matching the tenor grid")
    return x, sigma


@dataclass
class PCAFactors:
    """Annual covariance eigenvalues and retained forward-rate diffusion factors."""

    tenors: np.ndarray
    sigma: np.ndarray             # (tenor, factor), decimal rate / sqrt(year)
    eigenvalues: np.ndarray       # annual covariance eigenvalues, all components
    explained_variance_ratio: np.ndarray  # retained components
    n_changes: int
    dt: float


def estimate_pca_factors(forwards: pd.DataFrame, n_factors=3, dt=DT,
                         eligible: pd.Series | None = None) -> PCAFactors:
    """Fit covariance PCA to demeaned, unstandardised daily forward changes.

    Both dates of an increment must be finite and eligible; excluded rows
    stay in place so changes never bridge gaps. Eigenvalues are annualised
    with the sample covariance denominator (n_changes - 1) and dt.
    """
    _positive_dt(dt)
    _dated_index(forwards.index)
    x = _grid(forwards.columns.to_numpy(dtype=float))
    values = forwards.to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    if eligible is not None:
        valid &= eligible.reindex(forwards.index).to_numpy(dtype=bool, na_value=False)
    changes = np.diff(values, axis=0)[valid[1:] & valid[:-1]]
    if not 1 <= n_factors <= min(len(changes) - 1, len(x)):
        raise ValueError("PCA needs two eligible changes and a factor count within the fitted basis")
    centered = changes - changes.mean(axis=0)
    _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular**2 / ((len(changes)-1) * dt)
    if not np.isfinite(eigenvalues).all() or eigenvalues.sum() <= 0:
        raise ValueError("PCA requires finite, positive variation in forward changes")
    vectors = vh[:n_factors].T.copy()
    # Fix the otherwise arbitrary PCA signs for reproducibility.
    signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(n_factors)])
    sigma = vectors * signs * np.sqrt(eigenvalues[:n_factors])
    return PCAFactors(x, sigma, eigenvalues, eigenvalues[:n_factors]/eigenvalues.sum(),
                      len(changes), dt)


def hjm_drift(tenors, sigma):
    """Risk-neutral drift: sum_i sigma_i(x) integral_0^x sigma_i(u) du."""
    x, sigma = _factor_arrays(tenors, sigma)
    integrated = cumulative_trapezoid(sigma, x, axis=0, initial=0)
    return np.sum(sigma * integrated, axis=1)


def integrated_forwards(forwards, tenors, maturities=None):
    """Integrate piecewise-linear forwards, including off-grid maturities.

    The final array axis is tenor; preceding axes may represent paths/time.
    This quadrature approximates the original spline-derived forward curve.
    """
    x, f = _grid(tenors), np.asarray(forwards, dtype=float)
    if f.ndim == 0 or f.shape[-1] != len(x) or not np.isfinite(f).all():
        raise ValueError("Finite forward rates must match the tenor grid on their last axis")
    q = x if maturities is None else np.atleast_1d(np.asarray(maturities, dtype=float))
    if q.ndim != 1 or not np.isfinite(q).all() or np.any((q < 0) | (q > x[-1])):
        raise ValueError("Maturities must be finite and lie within the tenor grid")
    area = cumulative_trapezoid(f, x, axis=-1, initial=0)
    j = np.clip(np.searchsorted(x, q, side="right")-1, 0, len(x)-2)
    h = q-x[j]
    return area[..., j] + f[..., j]*h + .5*(f[..., j+1]-f[..., j])/np.diff(x)[j]*h**2


@dataclass
class GaussianHJM:
    """Gaussian Musiela HJM with frozen PCA factors and Euler--Maruyama steps."""
    factors: PCAFactors

    def iter_curves(self, initial_forward, n_steps=60, n_paths=1000, dt=DT, seed=None):
        """Yield the initial and subsequent (path, tenor) forward arrays.

        Forward differences are upwind for Musiela transport dg/dt = dg/dx.
        A zero terminal slope supplies flat continuation at the final tenor.
        Factors remain fixed; independent normal shocks enter each step.
        """
        _positive_dt(dt)
        if n_steps < 0 or n_paths < 1:
            raise ValueError("Simulation needs nonnegative steps and at least one path")
        x, sigma = _factor_arrays(self.factors.tenors, self.factors.sigma)
        alpha = hjm_drift(x, sigma)
        initial = np.asarray(initial_forward, dtype=float)
        if initial.shape != x.shape or not np.isfinite(initial).all():
            raise ValueError("initial_forward must be a finite curve matching the tenor grid")
        if dt > np.diff(x).min():
            raise ValueError("Time step exceeds the tenor spacing (unstable transport)")
        rng = np.random.default_rng(seed)
        current = np.broadcast_to(initial, (n_paths, len(x))).copy()
        yield current
        for _ in range(n_steps):
            transport = np.zeros_like(current)
            transport[:, :-1] = np.diff(current, axis=1)/np.diff(x)
            noise = rng.normal(size=(n_paths, sigma.shape[1])) @ sigma.T * np.sqrt(dt)
            current = current + (transport+alpha)*dt + noise
            yield current


@dataclass
class HJMEvaluation:
    """Pointwise risk-neutral simulation bands and matched realised zero yields.

    Realised yields and initial_yield come from the log-discount spline.
    Simulated yields integrate the sampled forward grid, so mean[0] can
    differ slightly from initial_yield because of numerical quadrature.
    """

    dates: pd.DatetimeIndex       # Origin followed by n_steps observed dates.
    training_dates: pd.DatetimeIndex
    tenors: np.ndarray
    initial_yield: np.ndarray
    actual: np.ndarray            # bootstrapped realised zero yields, decimal
    valid_actual: np.ndarray      # all 13 input quotes observed on the realised date
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    factors: PCAFactors
    n_paths: int


def select_origins(complete, n_starts=5, training_changes=126, n_steps=60,
                   mode="fixed", rolling_step=20):
    """Fixed-count or rolling origins, selected using past quote availability.

    Rolling dates follow a trading-row schedule anchored at the first eligible
    origin. Missing training/start quotes skip a date without shifting the schedule.
    Only training and origin availability affect selection; future completeness
    is used for scoring, never for choosing an origin. The full horizon must fit.
    """
    if mode not in {"fixed", "rolling"}:
        raise ValueError("mode must be 'fixed' or 'rolling'")
    if (training_changes < 2 or n_steps < 1 or rolling_step < 1
            or (mode == "fixed" and n_starts < 1)):
        raise ValueError("Need two training changes and positive horizon/start/step settings")
    _dated_index(complete.index)
    if complete.isna().any():
        raise ValueError("Quote-availability flags must not contain missing values")
    rows = training_changes+1
    good = complete.to_numpy(dtype=bool)
    missing = np.r_[0, np.cumsum(~good)]
    candidates = np.arange(rows, len(good)-n_steps)
    candidates = candidates[good[candidates] & (missing[candidates]-missing[candidates-rows] == 0)]
    if mode == "rolling":
        if not len(candidates):
            return candidates
        scheduled = np.arange(candidates[0], len(good)-n_steps, rolling_step)
        return scheduled[np.isin(scheduled, candidates)]
    if len(candidates) < n_starts:
        raise ValueError("Too few eligible starting dates; shorten training or reduce starting dates")
    return candidates[np.rint(np.linspace(0, len(candidates)-1, n_starts)).astype(int)]


def evaluate_hjm(curves, regimes, n_starts=5, training_changes=126,
                 n_factors=3, n_paths=1000, n_steps=60, seed=20261030, dt=DT,
                 mode="fixed", rolling_step=20):
    """Evaluate fixed-count or rolling origins with strictly pre-origin PCA.

    Defaults preserve five origins per regime. In rolling mode, n_starts is
    unused and rolling_step sets the number of trading rows between starts.
    The result structure retains daily means, bands and realised curves in
    both modes; the notebook plots terminal curves for rolling surfaces.
    """
    x = _grid(curves.forwards.columns.to_numpy(dtype=float))
    tenors = x[1:]
    results, audit = {}, []
    seed_sequence = np.random.SeedSequence(seed)
    for name, (start, end) in regimes.items():
        dates = curves.forwards.index
        dates = dates[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))]
        complete = curves.diagnostics.all_quotes_observed.loc[dates]
        origins = select_origins(complete, n_starts, training_changes, n_steps,
                                 mode=mode, rolling_step=rolling_step)
        # Successive spawn calls preserve the original fixed-mode child seeds.
        seeds = iter(seed_sequence.spawn(len(origins)))
        results[name] = []
        for i in origins:
            training = dates[i-training_changes-1:i]  # excludes the origin and every later date
            evaluation = dates[i:i+n_steps+1]
            factors = estimate_pca_factors(curves.forwards.loc[training], n_factors, dt)
            initial = curves.forwards.loc[evaluation[0]].to_numpy()
            mean, lower, upper = np.empty((3, n_steps+1, len(tenors)))
            daily_curves = GaussianHJM(factors).iter_curves(initial, n_steps, n_paths, dt, next(seeds))
            for day, forwards in enumerate(daily_curves):
                yields = integrated_forwards(forwards, x)[..., 1:]/tenors
                mean[day] = yields.mean(axis=0)
                lower[day], upper[day] = np.quantile(yields, [.05, .95], axis=0)
            actual = np.array([-curves.log_discount_spline(date)(tenors)/tenors for date in evaluation])
            valid = complete.loc[evaluation].to_numpy()
            result = HJMEvaluation(evaluation, training, tenors, actual[0], actual, valid,
                                   mean, lower, upper, factors, n_paths)
            results[name].append(result)
            audit.append(dict(Regime=name, Origin=evaluation[0], Target=evaluation[-1],
                              Training_start=training[0], Training_end=training[-1],
                              PCA_changes=factors.n_changes,
                              Scored_days=int(valid[1:].sum())))
    audit_columns = ["Regime", "Origin", "Target", "Training_start", "Training_end",
                     "PCA_changes", "Scored_days"]
    return results, pd.DataFrame(audit, columns=audit_columns)


def zero_yield_diffusion(factors):
    """Annualised instantaneous yield diffusion: ||integral_0^x sigma(u)du|| / x."""
    x, sigma = _factor_arrays(factors.tenors, factors.sigma)
    integrated = cumulative_trapezoid(sigma, x, axis=0, initial=0)
    return np.linalg.norm(integrated[1:], axis=1)/x[1:]
