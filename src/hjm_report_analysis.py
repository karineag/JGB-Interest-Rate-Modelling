"""Report figures and tables for the HJM PCA and volatility-structure analyses.

Reuses the existing HJM curve construction, PCA estimator and factor-adequacy
code; no simulation is run. Rolling quantities use the HJM evaluation schedule:
a 127-observation PCA window ending before each origin, a new origin every
20 trading rows (269 windows). Vasicek volatilities come from vasicek_model.py.

Run from the repository root after hjm_quantitative.py:
    python3 src/hjm_report_analysis.py

Outputs (figures in results/figures/, tabulars in results/tables/):
  PCA of forward-rate changes
    hjm_pca_explained_variance.tex     variance shares, factors for 95%, out-of-sample R^2
    hjm_pca_factor_shapes.pdf          full-regime volatility functions sigma_1..3
    hjm_pca_captured_variance.pdf      share of zero-yield variance captured by 3 factors
  Volatility structure
    hjm_diffusion_term_structure.pdf   median zero-yield diffusion by regime
    hjm_vs_vasicek_volatility.pdf      HJM median/IQR per regime with Vasicek sigma
    hjm_volatility_comparison.tex      HJM median and Vasicek sigma at 1/5/10/20/30Y
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from hjm_curves import CurveConfig, load_jgb_yields, prepare_hjm_curves
from hjm_model import DT, estimate_pca_factors, select_origins, zero_yield_diffusion
from hjm_pca_adequacy import in_sample_adequacy, rolling_factor_adequacy
from hjm_quantitative import REGIMES, ROOT
from vasicek_model import estimate_regime_parameters, load_jgb_data

SOURCE = ROOT / "results/hjm_quantitative"
FIGURES = ROOT / "results/figures"
TABLES = ROOT / "results/tables"
STYLE = ROOT / "src/report.mplstyle"

# Match the notebook palette; line styles also distinguish regimes in greyscale.
COLORS = dict(zip(REGIMES, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]))
LINESTYLES = dict(zip(REGIMES, ["-", "--", "-.", ":", (0, (6, 1.5, 1, 1.5, 1, 1.5))]))
FACTOR_STYLES = ["-", "--", ":"]
INK = "#30343B"
SELECTED = (1., 5., 10., 20., 30.)
SIGMA_LABEL = r"Volatility (bp / $\sqrt{\mathrm{year}}$)"
TRAINING_OBSERVATIONS = 127


def _at(frame, tenors, column="maturity_years"):
    """Rows whose maturity matches one of the requested tenors (grid is 0.1Y)."""
    return frame[np.isclose(frame[column].to_numpy()[:, None], tenors).any(axis=1)].copy()


def _regime_dates(curves, start, end):
    dates = curves.forwards.index
    return dates[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))]


# PCA of forward-rate changes.

def full_regime_factors(curves):
    """Three-factor PCA on all complete daily forward changes within each regime.

    Signs are arbitrary; PC1 is oriented to a positive average loading and
    PC2/PC3 to a positive 30Y loading, purely for readability.
    """
    factors = {}
    for name, (start, end) in REGIMES.items():
        dates = _regime_dates(curves, start, end)
        fit = estimate_pca_factors(curves.forwards.loc[dates], n_factors=3,
                                   eligible=curves.diagnostics.all_quotes_observed.loc[dates])
        sigma = fit.sigma.copy()
        anchors = np.r_[sigma[:, 0].mean(), sigma[-1, 1:]]
        sigma *= np.where(anchors < 0, -1, 1)
        fit.sigma = sigma
        factors[name] = fit
    return factors


def rolling_windows(curves):
    """Training windows of the rolling HJM evaluation (same origin schedule)."""
    for name, (start, end) in REGIMES.items():
        dates = _regime_dates(curves, start, end)
        complete = curves.diagnostics.all_quotes_observed.loc[dates]
        origins = select_origins(complete, training_changes=TRAINING_OBSERVATIONS - 1,
                                 n_steps=60, mode="rolling", rolling_step=20)
        for i in origins:
            yield name, dates[i - TRAINING_OBSERVATIONS:i]


def captured_variance(curves):
    """Per window and maturity: share of zero-yield change variance kept by 3 factors.

    Zero yields are integrated from forwards with the same trapezoid rule as
    zero_yield_diffusion, so the ratio is the retained share (<= 1).
    Tenors with no observed variance have an undefined share (NaN).
    """
    x = curves.forwards.columns.to_numpy(dtype=float)
    rows = []
    for name, training in rolling_windows(curves):
        panel = curves.forwards.loc[training]
        fit = estimate_pca_factors(panel, n_factors=3)
        zeros = cumulative_trapezoid(panel.to_numpy(), x, axis=1, initial=0)[:, 1:] / x[1:]
        total = np.var(np.diff(zeros, axis=0), axis=0, ddof=1) / DT
        share = np.divide(zero_yield_diffusion(fit)**2, total,
                          out=np.full_like(total, np.nan), where=total > 0)
        rows.append(pd.DataFrame({"regime": name, "training_end": training[-1],
                                  "maturity_years": x[1:], "share": share}))
    detail = pd.concat(rows, ignore_index=True)
    return detail.groupby(["regime", "maturity_years"], sort=False).share.agg(
        median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75)).reset_index()


def explained_variance_table(curves):
    """Combine full-regime shares with rolling PCA and reconstruction medians."""
    components, summary = in_sample_adequacy(curves, REGIMES)
    shares = components["Explained variance (%)"].unstack("Components")
    rolling = pd.read_csv(SOURCE / "rolling_pca_explained_variance.csv")
    rolling["three"] = rolling[["pc1_share", "pc2_share", "pc3_share"]].sum(axis=1) * 100
    _, out_of_sample = rolling_factor_adequacy(curves, REGIMES)
    return pd.DataFrame({
        "Daily changes": summary["Daily changes"],
        "PC1": shares[1], "PC2": shares[2], "PC3": shares[3],
        "PC1-3": summary["PC1–PC3 (%)"],
        "Factors for 95%": summary["Components for 95%"],
        "Rolling PC1-3": rolling.groupby("regime", sort=False).three.median(),
        "Out-of-sample R2": out_of_sample["Median 3 factors (%)"],
    }).loc[list(REGIMES)]


def write_explained_variance_table(table, path):
    header = ["Regime", "Daily changes", "PC1", "PC2", "PC3", "PC1--3", "Factors", "Rolling", "Out-of-"]
    units = ["", "", r"(\%)", r"(\%)", r"(\%)", r"(\%)", r"for 95\%", r"PC1--3 (\%)", r"sample $R^2$ (\%)"]
    formats = ["{:.0f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.0f}", "{:.1f}", "{:.1f}"]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(formats) + "@{}}", r"\toprule",
             " & ".join(header) + r" \\", " & ".join(units) + r" \\", r"\midrule"]
    for name, row in table.iterrows():
        lines.append(f"{name} & " + " & ".join(f.format(v) for f, v in zip(formats, row)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def plot_factor_shapes(factors, path):
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, fit) in zip(axes.flat, factors.items()):
        ax.axhline(0, color=INK, lw=.6, zorder=0)
        for k, ls in enumerate(FACTOR_STYLES):
            ax.plot(fit.tenors, fit.sigma[:, k] * 10000, color=COLORS[name], ls=ls, lw=1.4)
        shares = ", ".join(f"{100*s:.0f}" for s in fit.explained_variance_ratio)
        ax.set_title(f"{name} ({shares}%)", loc="left")
        ax.set(xlim=(0, 30))
        ax.set_xticks([0, 10, 20, 30])
        ax.tick_params(labelbottom=True)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [plt.Line2D([], [], color="#8a8f98", ls=ls, lw=1.4) for ls in FACTOR_STYLES]
    legend_ax.legend(handles, [r"$\hat\sigma_1$ (PC1)", r"$\hat\sigma_2$ (PC2)", r"$\hat\sigma_3$ (PC3)"],
                     loc="center", handlelength=3)
    fig.supxlabel("Maturity (years)", fontsize=9)
    fig.supylabel(r"Forward-rate volatility function (bp / $\sqrt{\mathrm{year}}$)", fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_captured_variance(captured, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
    for name in REGIMES:
        data = captured[captured.regime == name]
        ax.plot(data.maturity_years, 100 * data["median"], color=COLORS[name],
                ls=LINESTYLES[name], lw=1.6, label=name)
    ax.set(xlim=(0, 30), ylim=(0, 100), xlabel="Maturity (years)",
           ylabel="Captured yield-change variance (%)")
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.legend(loc="lower right", handlelength=3)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Volatility structure across regimes.

def vasicek_sigma(maturities=SELECTED):
    """Full-regime one-factor Vasicek sigma in bp/sqrt(year), as in the report."""
    data = load_jgb_data(ROOT / "data/jgbcme_all.csv")
    table = pd.concat([estimate_regime_parameters(data, f"{m:g}Y", REGIMES) for m in maturities])
    table["maturity_years"] = table.Maturity.str[:-1].astype(float)
    table["vasicek_sigma_bp"] = table.sigma * 10000
    return table[["Regime", "maturity_years", "N", "vasicek_sigma_bp"]].rename(
        columns={"Regime": "regime"})


def volatility_comparison(profiles, vasicek):
    """HJM rolling-window median/IQR next to the Vasicek sigma, selected maturities."""
    hjm = _at(profiles, SELECTED)[["regime", "maturity_years", "n_windows", "median", "q25", "q75"]]
    return hjm.merge(vasicek, on=["regime", "maturity_years"], validate="one_to_one")


def plot_diffusion_term_structure(profiles, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
    for name in REGIMES:
        data = profiles[profiles.regime == name]
        ax.plot(data.maturity_years, data["median"], color=COLORS[name],
                ls=LINESTYLES[name], lw=1.6, label=name)
    ax.set(xlim=(0, 30), ylim=(0, None), xlabel="Maturity (years)", ylabel=r"Yield volatility (bp / $\sqrt{\mathrm{year}}$)")
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.legend(ncol=1, loc="upper left", handlelength=3)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_hjm_vs_vasicek(profiles, comparison, path):
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    top = 1.05 * max(profiles.q75.max(), comparison.vasicek_sigma_bp.max())
    for ax, name in zip(axes.flat, REGIMES):
        data = profiles[profiles.regime == name]
        vas = comparison[comparison.regime == name]
        ax.fill_between(data.maturity_years, data.q25, data.q75, color=COLORS[name],
                        alpha=.25, lw=0)
        ax.plot(data.maturity_years, data["median"], color=COLORS[name], lw=1.6)
        ax.plot(vas.maturity_years, vas.vasicek_sigma_bp, ls="none", marker="o", ms=4.5,
                mfc="white", mec=INK, mew=1.1)
        ax.set_title(f"{name} ({int(data.n_windows.iloc[0])} windows)", loc="left")
        ax.set(xlim=(0, 30), ylim=(0, top))
        ax.set_xticks([0, 10, 20, 30])
        ax.tick_params(labelbottom=True)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#8a8f98", alpha=.35, lw=0),
               plt.Line2D([], [], color="#8a8f98", lw=1.6),
               plt.Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1)]
    legend_ax.legend(handles, ["HJM rolling-window IQR", "HJM rolling-window median",
                               r"Vasicek $\hat\sigma$ (full regime)"], loc="center")
    fig.supxlabel("Maturity (years)", fontsize=9)
    fig.supylabel(SIGMA_LABEL, fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_volatility_table(comparison, path):
    lines = [r"\begin{tabular}{@{}l" + "rr" * len(SELECTED) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{m:g}Y}}" for m in SELECTED) + r" \\",
             "Regime & " + " & ".join([r"\shortstack{HJM\\(bp/$\sqrt{\mathrm{year}}$)} & \shortstack{Vas.\\(bp/$\sqrt{\mathrm{year}}$)}"] * len(SELECTED)) + r" \\", r"\midrule"]
    for name in REGIMES:
        data = comparison[comparison.regime == name].set_index("maturity_years")
        cells = [f"{data.loc[m, 'median']:.1f} & {data.loc[m, 'vasicek_sigma_bp']:.1f}" for m in SELECTED]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    curves = prepare_hjm_curves(load_jgb_yields(ROOT / "data/jgbcme_all.csv"),
                                CurveConfig(), np.linspace(0, 30, 301))
    profiles = pd.read_csv(SOURCE / "diffusion_maturity_profile_summary.csv")

    factors = full_regime_factors(curves)
    variance = explained_variance_table(curves)
    captured = captured_variance(curves)
    comparison = volatility_comparison(profiles, vasicek_sigma())

    with plt.style.context(STYLE):
        plot_factor_shapes(factors, FIGURES / "hjm_pca_factor_shapes.pdf")
        plot_captured_variance(captured, FIGURES / "hjm_pca_captured_variance.pdf")
        plot_diffusion_term_structure(profiles, FIGURES / "hjm_diffusion_term_structure.pdf")
        plot_hjm_vs_vasicek(profiles, comparison, FIGURES / "hjm_vs_vasicek_volatility.pdf")
    write_explained_variance_table(variance, TABLES / "hjm_pca_explained_variance.tex")
    write_volatility_table(comparison, TABLES / "hjm_volatility_comparison.tex")

    pd.set_option("display.width", 200)
    print(variance.round(1).to_string(), "\n")
    print((100 * _at(captured, SELECTED).pivot(index="maturity_years", columns="regime",
                                                 values="median")[list(REGIMES)]).round(1).to_string())


if __name__ == "__main__":
    main()
