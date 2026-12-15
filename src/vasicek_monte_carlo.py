"""Monte Carlo parameter estimation for the one-factor Vasicek model.

Rates use decimals. Full-regime fits define the data-generating parameters;
shorter samples are prefixes of the same exact-transition paths. Selected
report outputs can be exported without simulating or re-estimating again.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vasicek_model import DT, fit_vasicek, regime_samples, vasicek_distribution

PARAMETERS = ("kappa", "theta", "sigma")
PARAMETER_LABELS = (r"$\kappa$ (year$^{-1}$)", r"$\theta$ (%)",
                    r"$\sigma$ (% / $\sqrt{\mathrm{year}}$)")
DISPLAY_SCALES = (1, 100, 100)


@dataclass
class MonteCarloResult:
    truth: pd.DataFrame
    estimates: pd.DataFrame
    summary: pd.DataFrame
    seed: int
    n_paths: int
    maturity: str = "10Y"


def simulate_vasicek_paths(params, r0, n_obs, n_paths, rng, dt=DT):
    """Exact conditional Gaussian paths, including the fixed initial rate.

    Uses the exact stable transition, including for zero/negative kappa.
    No stationary initialisation or burn-in is imposed.
    """
    if n_obs < 1 or n_paths < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Need at least one observation, one path and a positive finite dt")
    paths = np.empty((n_paths, n_obs))
    paths[:, 0] = r0
    for t in range(1, n_obs):
        mean, std = vasicek_distribution(paths[:, t - 1], params, 1, dt)
        paths[:, t] = mean + std * rng.standard_normal(n_paths)
    if not np.isfinite(paths).all():
        raise ValueError("Non-finite simulated yields; inspect generating parameters")
    return paths


def run_parameter_study(data, regimes, maturity="10Y", n_paths=1000,
                        fractions=(.5, .75, 1.), seed=20261104, dt=DT):
    """Refit the exact-transition OLS estimator on each path and sample length.

    N = floor(fraction * original N), counting the initial observation. Each
    regime's full-data fit stays fixed as truth across all sample lengths.
    A fit succeeds when all three parameters are finite and sigma > 0;
    negative kappa and theta are valid. Nonpositive fitted AR slopes cannot
    map to real Vasicek parameters and therefore count as failed fits.

    Moments use successful joint fits, with sample SD (ddof=1). Success and
    positive-kappa percentages both use all attempted paths as denominator;
    the latter counts only successful fits. Failed estimates remain NaN in
    the returned draws, and are never retried, clipped or silently replaced.
    """
    fractions = tuple(fractions)
    if (not fractions or len(set(fractions)) != len(fractions)
            or any(not 0 < f <= 1 for f in fractions)):
        raise ValueError("fractions must be distinct values in (0, 1]")
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 2:
        raise ValueError("n_paths must be an integer of at least two")
    rng = np.random.default_rng(seed)
    truths, draws, summaries = [], [], []
    for regime, subset in regime_samples(data, maturity, regimes):
        rates = subset[maturity].to_numpy() / 100
        lengths = [int(np.floor(f * len(rates))) for f in fractions]
        if min(lengths) < 4:
            raise ValueError(f"{regime}: each sample needs at least four observations")
        params = fit_vasicek(rates, dt)
        true_values = np.array([params[p] for p in PARAMETERS])
        if not np.isfinite(true_values).all() or params["sigma"] <= 0:
            raise ValueError(f"{regime}: invalid full-regime generating parameters")
        truths.append({"Regime": regime, "N": len(rates),
                       "Initial yield": rates[0], **params})
        paths = simulate_vasicek_paths(params, rates[0], len(rates), n_paths, rng, dt)
        for fraction, n_obs in zip(fractions, lengths):
            estimates = np.full((n_paths, len(PARAMETERS)), np.nan)
            for b, path in enumerate(paths[:, :n_obs]):
                try:
                    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                        fitted = fit_vasicek(path, dt)
                    values = np.array([fitted[p] for p in PARAMETERS])
                    if np.isfinite(values).all() and fitted["sigma"] > 0:
                        estimates[b] = values
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    pass
            valid = np.isfinite(estimates).all(axis=1)
            frame = pd.DataFrame(estimates, columns=PARAMETERS)
            frame.insert(0, "Simulation", np.arange(1, n_paths + 1))
            frame.insert(0, "N", n_obs)
            frame.insert(0, "Fraction", fraction)
            frame.insert(0, "Regime", regime)
            frame["Success"] = valid
            draws.append(frame)
            for j, parameter in enumerate(PARAMETERS):
                values = estimates[valid, j]
                error = values - true_values[j]
                summaries.append({
                    "Regime": regime, "Fraction": fraction, "N": n_obs,
                    "Parameter": parameter, "True value": true_values[j],
                    "Average": values.mean() if len(values) else np.nan,
                    "Bias": error.mean() if len(values) else np.nan,
                    "RMSE": np.sqrt(np.mean(error**2)) if len(values) else np.nan,
                    "Standard deviation": values.std(ddof=1) if len(values) > 1 else np.nan,
                    "Valid fits": int(valid.sum()),
                    "Success (%)": 100 * valid.mean(),
                    "Positive kappa (%)": 100 * np.mean(valid & (estimates[:, 0] > 0)),
                })
    return MonteCarloResult(
        pd.DataFrame(truths).set_index("Regime"),
        pd.concat(draws, ignore_index=True), pd.DataFrame(summaries), seed, n_paths,
        maturity,
    )


def plot_sampling_distributions(result, fraction=1., figsize=(13, 3.8)):
    """Empirical CDFs show all valid estimates without trimming large tails.

    Theta uses a symmetric log scale (linear within +/-1 percentage point)
    because division by near-zero kappa can produce very large estimates.
    """
    draws = result.estimates.loc[result.estimates["Fraction"] == fraction]
    if draws.empty:
        raise ValueError("fraction is not present in the study")
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for regime, group in draws.groupby("Regime", sort=False):
        for j, parameter in enumerate(PARAMETERS):
            values = np.sort(group.loc[group["Success"], parameter]) * DISPLAY_SCALES[j]
            line, = axes[j].step(values, np.arange(1, len(values) + 1) / max(1, len(values)),
                                 where="post", label=regime, linewidth=1.2)
            axes[j].axvline(result.truth.loc[regime, parameter] * DISPLAY_SCALES[j],
                           color=line.get_color(), linestyle="--", linewidth=.9, alpha=.8)
    for ax, label in zip(axes, PARAMETER_LABELS):
        ax.set(xlabel=label, ylabel="Cumulative probability", ylim=(0, 1.02))
    axes[1].set_xscale("symlog", linthresh=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, .11, 1, 1))
    return fig, axes


def plot_rmse_by_sample_size(result, figsize=(13, 3.8), stacked=False, compact=False):
    """Compare parameter RMSE versus sample fraction in the report table units."""
    fig, axes = plt.subplots(3, 1, figsize=figsize) if stacked else plt.subplots(1, 3, figsize=figsize)
    parameter_order = (0, 1, 2)  # Kappa, theta, sigma.
    for regime, group in result.summary.groupby("Regime", sort=False):
        for ax, j in zip(axes, parameter_order):
            parameter = PARAMETERS[j]
            rows = group.loc[group["Parameter"] == parameter].sort_values("Fraction")
            ax.plot(rows["Fraction"] * 100, rows["RMSE"] * (1, 100, 10000)[j],
                    marker="o", markersize=4, linewidth=1.2, label=regime)
    ticks = sorted(result.summary["Fraction"].unique() * 100)
    for ax, j in zip(axes, parameter_order):
        label = (r"$\kappa$ (year$^{-1}$)", r"$\theta$ (pp)",
                 r"$\sigma$ (bp / $\sqrt{\mathrm{year}}$)")[j]
        ax.set(xlabel="Original regime observations (%)", ylabel=f"RMSE: {label}",
               xticks=ticks, yscale="log")
    if compact:
        for ax in axes:
            ax.set_xlabel("")
            ax.yaxis.label.set_size(10)
            ax.tick_params(labelsize=9)
        fig.supxlabel("Sample length (%)", fontsize=10, y=.12)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
                   ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, .18, 1, 1), w_pad=1)
    elif stacked:
        for ax in axes:
            ax.set_xlabel("Sample length (%)", fontsize=11)
            ax.yaxis.label.set_size(11)
            ax.tick_params(labelsize=10)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
                   ncol=3, fontsize=10)
        fig.tight_layout(rect=(0, .09, 1, 1), h_pad=1.5)
    else:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
        fig.tight_layout(rect=(0, .11, 1, 1))
    return fig, axes


def parameter_performance_table(results):
    """Full-length performance; theta in percentage points, sigma in bp/sqrt(year).

    Transform display units only; retain unrounded summary metrics.
    The row order follows the supplied maturities and their regime order.
    """
    rows = []
    for maturity, result in results.items():
        full = result.summary.loc[result.summary["Fraction"] == 1.]
        for regime in result.truth.index:
            metrics = full.loc[full["Regime"] == regime].set_index("Parameter")
            rows.append({
                "Maturity": maturity, "Regime": regime,
                "Kappa bias": metrics.loc["kappa", "Bias"],
                "Kappa RMSE": metrics.loc["kappa", "RMSE"],
                "Theta RMSE (pp)": 100 * metrics.loc["theta", "RMSE"],
                "Sigma RMSE (bp/sqrt(year))": 10000 * metrics.loc["sigma", "RMSE"],
                "Positive kappa (%)": metrics.loc["kappa", "Positive kappa (%)"],
            })
    return pd.DataFrame(rows).set_index(["Maturity", "Regime"])


def export_parameter_report(results, figure_dir, table_dir, report_style):
    """Export the compact performance table and five report figures.

    Returns the numeric display-unit table and the exact figures exported so
    the notebook can display them. Does not run simulations or estimation.
    """
    figure_dir, table_dir = Path(figure_dir), Path(table_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    table = parameter_performance_table(results)
    formatted = table.reset_index().copy()
    for column in table.columns:
        precision = 1 if column == "Positive kappa (%)" else 2 if column.startswith("Sigma") else 3
        formatted[column] = formatted[column].map(lambda value: f"{value:.{precision}f}")
    tex_headers = {
        "Kappa bias": r"\shortstack{$\kappa$ bias\\($\mathrm{year}^{-1}$)}",
        "Kappa RMSE": r"\shortstack{$\kappa$ RMSE\\($\mathrm{year}^{-1}$)}",
        "Theta RMSE (pp)": r"\shortstack{$\theta$ RMSE\\(pp)}",
        "Sigma RMSE (bp/sqrt(year))": r"\shortstack{$\sigma$ RMSE\\($\mathrm{bp}/\sqrt{\mathrm{year}}$)}",
        "Positive kappa (%)": r"\shortstack{Positive $\hat\kappa$\\(\%)}",
    }
    latex = formatted.rename(columns=tex_headers).to_latex(
        index=False, escape=False, column_format="@{}llrrrrr@{}",
    )
    # Separate five-row maturity groups without adding repeated tables.
    lines = latex.splitlines()
    count = 0
    grouped = []
    for line in lines:
        if any(line.startswith(maturity + " &") for maturity in results):
            if count and count % 5 == 0:
                grouped.append(r"\addlinespace")
            count += 1
        grouped.append(line)
    (table_dir / "vasicek_mc_parameter_performance.tex").write_text("\n".join(grouped) + "\n")

    with plt.style.context(report_style), plt.rc_context({
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 9,
    }):
        figures = {}
        for maturity, kind in (("10Y", "sampling"), ("10Y", "rmse"),
                               ("1Y", "sampling"), ("30Y", "sampling"),
                               ("30Y", "rmse")):
            plot = plot_sampling_distributions if kind == "sampling" else plot_rmse_by_sample_size
            compact = kind == "rmse"
            if compact:
                fig, _ = plot(results[maturity], figsize=(150/25.4, 90/25.4), compact=True)
            else:
                fig, _ = plot(results[maturity], figsize=(150/25.4, 85/25.4))
            if kind == "sampling":
                # Fewer, plain-number ticks keep the symmetric-log panel
                # readable at the report's 150 mm text width.
                ax = fig.axes[1]
                low, high = ax.get_xlim()
                ticks = [v for v in (-10000, -100, -1, 0, 1, 100, 10000)
                         if low <= v <= high]
                ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
            elif not compact:
                for ax in fig.axes:
                    ax.set_xlabel("Sample length (%)")
            if not compact:
                fig.tight_layout(rect=(0, .11, 1, 1))
            stem = f"vasicek_{maturity.lower()}_mc_{kind}"
            fig.savefig(figure_dir / f"{stem}.pdf")
            figures[stem] = fig

        fig, ax = plt.subplots(figsize=(150/25.4, 150/25.4))
        ax.set_axis_off()
        pdf_headers = ["Maturity", "Regime", "$\\kappa$ bias\n(year$^{-1}$)",
                       "$\\kappa$ RMSE\n(year$^{-1}$)", "$\\theta$ RMSE\n(pp)",
                       "$\\sigma$ RMSE\n(bp/$\\sqrt{\\mathrm{year}}$)", "Positive $\\hat\\kappa$\n(%)"]
        artist = ax.table(cellText=formatted.to_numpy(), colLabels=pdf_headers,
                          colWidths=[.09, .23, .135, .135, .135, .135, .14],
                          cellLoc="right", loc="center")
        artist.auto_set_font_size(False)
        artist.set_fontsize(6.5)
        artist.scale(1, 1.25)
        for (row, column), cell in artist.get_celld().items():
            cell.visible_edges = "B" if row == 0 or row % 5 == 0 else ""
            cell.set_linewidth(.5)
            if row == 0:
                cell.set_height(cell.get_height() * 1.6)
            if column < 2:
                cell.set_text_props(ha="left")
        fig.tight_layout(pad=.5)
        fig.savefig(table_dir / "vasicek_mc_parameter_performance.pdf")
        plt.close(fig)
    return table, figures
