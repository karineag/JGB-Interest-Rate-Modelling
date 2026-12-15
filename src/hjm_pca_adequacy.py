"""Full-regime explained variance and rolling PCA reconstruction of forwards.

Rates remain in decimals. Tenor-grid points have equal weight, without
standardisation. Rolling scores measure how well the fitted factor space
reconstructs subsequent realised changes; they do not measure forecast skill.
"""

import numpy as np
import pandas as pd

from hjm_model import DT, estimate_pca_factors

FACTOR_COUNTS = (1, 2, 3, 5)


def _regime_panel(curves, start, end):
    panel = curves.forwards.loc[(curves.forwards.index >= pd.Timestamp(start))
                                & (curves.forwards.index < pd.Timestamp(end))]
    eligible = curves.diagnostics.all_quotes_observed.reindex(panel.index)
    eligible = eligible.to_numpy(dtype=bool, na_value=False)
    eligible = pd.Series(eligible & np.isfinite(panel.to_numpy()).all(axis=1), index=panel.index)
    return panel, eligible


def _rank(fit):
    # Square roots of annual eigenvalues scale like the original singular values.
    root = np.sqrt(fit.eigenvalues)
    tolerance = root[0] * max(fit.n_changes, len(fit.tenors)) * np.finfo(float).eps
    return int(np.sum(root > tolerance))


def pca_loading_vectors(fit):
    """Recover orthonormal eigenvectors from annualised HJM diffusion loadings."""
    k = fit.sigma.shape[1]
    if k > _rank(fit):
        raise ValueError("Requested factor count exceeds the numerical training rank")
    vectors = fit.sigma / np.sqrt(fit.eigenvalues[:k])
    return vectors


def reconstruction_scores(test_changes, training_mean, vectors,
                          factor_counts=FACTOR_COUNTS, min_mean_square=1e-20):
    """Projection R² using the training change mean for centring.

    The numerator is squared projection error; the denominator is squared
    deviation from the training mean. Realised test changes supply the factor
    scores. Energy <= min_mean_square per element gives NaN; the default
    threshold is 1e-20 decimal-rate squared (RMS <= 1e-10).
    """
    x = np.asarray(test_changes) - np.asarray(training_mean)
    energy = np.sum(x*x)
    if not x.size or energy <= min_mean_square * x.size:
        return np.full(len(factor_counts), np.nan)
    scores = []
    for k in factor_counts:
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= vectors.shape[1]:
            raise ValueError("Factor count exceeds the available fitted basis")
        basis = vectors[:, :k]
        residual = x - (x @ basis) @ basis.T
        scores.append(1 - np.sum(residual*residual)/energy)
    return np.asarray(scores)


def in_sample_adequacy(curves, regimes, dt=DT):
    """Full-regime EV/CEV for PC1–PC5; 95% count searches ALL eigenvalues.

    Both endpoints of each daily change must be complete, finite and inside
    the regime. Excluded rows stay in place, so changes never bridge gaps.
    Returns a component-level table and the compact regime summary (percent).
    """
    components, summaries = [], []
    for name, (start, end) in regimes.items():
        panel, eligible = _regime_panel(curves, start, end)
        valid = eligible.to_numpy()
        if np.sum(valid[1:] & valid[:-1]) < 6:
            raise ValueError(f"{name}: too few complete changes for five-component PCA")
        fit = estimate_pca_factors(panel, n_factors=5, dt=dt, eligible=eligible)
        total = fit.eigenvalues.sum()
        ev = fit.eigenvalues / total
        cumulative = np.cumsum(ev)
        for k in range(1, 6):
            components.append({"Regime": name, "Components": k,
                               "Explained variance (%)": 100*ev[k-1],
                               "Cumulative variance (%)": 100*cumulative[k-1]})
        summaries.append({"Regime": name, "Daily changes": fit.n_changes,
                          "PC1 (%)": 100*cumulative[0], "PC1–PC2 (%)": 100*cumulative[1],
                          "PC1–PC3 (%)": 100*cumulative[2], "PC1–PC5 (%)": 100*cumulative[4],
                          "Components for 95%": int(np.searchsorted(cumulative, .95)+1)})
    return (pd.DataFrame(components).set_index(["Regime", "Components"]),
            pd.DataFrame(summaries).set_index("Regime"))


def rolling_factor_adequacy(curves, regimes, training_observations=127,
                            test_changes=20, step=20, dt=DT):
    """Fit once per window, then project onto nested 1/2/3/5-factor spaces.

    Training ends at row e (inclusive). Test increments run from e→e+1 to
    e+19→e+20, using the known final training curve as their first endpoint.
    Windows advance by step rows (20 by default); skips do not shift the schedule.
    Training requires every curve to be complete. Test changes require both complete
    endpoints; incomplete pairs are excluded without bridging gaps. Audit rows
    retain every scheduled window, including rank/variation/missing-data skips.
    """
    if training_observations < 7 or test_changes < 1 or step < 1:
        raise ValueError("Need at least seven training curves and positive test length/step")
    rows = []
    for name, (start, end) in regimes.items():
        panel, eligible = _regime_panel(curves, start, end)
        good = eligible.to_numpy()
        for e in range(training_observations-1, len(panel)-test_changes, step):
            training = panel.iloc[e-training_observations+1:e+1]
            test = panel.iloc[e:e+test_changes+1]
            valid_test = good[e:e+test_changes] & good[e+1:e+test_changes+1]
            training_increments = np.diff(training.to_numpy(), axis=0)
            record = {"Regime": name, "Training start": training.index[0],
                      "Training end": training.index[-1], "Test start": test.index[1],
                      "Test end": test.index[-1], "Training observations": len(training),
                      "Training changes": len(training)-1, "Test changes": int(valid_test.sum()),
                      "Training rank": np.nan, "Status": "ok",
                      **{f"R{k} (%)": np.nan for k in FACTOR_COUNTS}}
            if not good[e-training_observations+1:e+1].all():
                record["Status"] = "incomplete training"
            elif not valid_test.any():
                record["Status"] = "no complete test changes"
            elif not np.any(np.var(training_increments, axis=0) > 0):
                record["Training rank"] = 0
                record["Status"] = "no training variation"
            else:
                fit = estimate_pca_factors(training, n_factors=5, dt=dt)
                record["Training rank"] = _rank(fit)
                if record["Training rank"] < max(FACTOR_COUNTS):
                    record["Status"] = "training rank below five"
                else:
                    vectors = pca_loading_vectors(fit)
                    mean = training_increments.mean(axis=0)
                    changes = np.diff(test.to_numpy(), axis=0)[valid_test]
                    scores = reconstruction_scores(changes, mean, vectors)
                    if not np.isfinite(scores).all():
                        record["Status"] = "negligible test variation"
                    else:
                        record.update({f"R{k} (%)": 100*s for k, s in zip(FACTOR_COUNTS, scores)})
            rows.append(record)
    if not rows:
        raise ValueError("No full training/test windows fit inside the supplied regimes")
    audit = pd.DataFrame(rows)
    summaries = []
    for name in regimes:
        scheduled = audit.loc[audit.Regime == name]
        valid = scheduled.loc[scheduled.Status == "ok"]
        three = valid["R3 (%)"]
        summaries.append({"Regime": name, "Windows": len(valid),
                          **{f"Median {k} factors (%)": valid[f"R{k} (%)"].median()
                             for k in FACTOR_COUNTS},
                          "3 factors P10 (%)": three.quantile(.1),
                          "3 factors P90 (%)": three.quantile(.9),
                          "3 factors >95% windows (%)": 100*(three > 95).mean(),
                          "Excluded windows": len(scheduled)-len(valid)})
    return audit, pd.DataFrame(summaries).set_index("Regime")
