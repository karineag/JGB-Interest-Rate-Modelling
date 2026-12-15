"""Plot and export the Vasicek fits and residual diagnostics.

Reuse the notebook's fitted curves, residual summaries and figures; exports
apply presentation rounding without fitting or simulating again.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _interval_table_latex(comparison):
    """Stack the two interval statistics in readable six-column panels."""
    lines = [r"\begin{tabular}{@{}l" + "r" * len(comparison.columns) + "@{}}", r"\toprule"]
    for position, heading in enumerate((r"(a) Inclusion (\%)", r"(b) Mean interval width (bp)")):
        if position:
            lines.extend([r"\midrule", r"\addlinespace[3pt]"])
        lines.extend([
            r"\multicolumn{" + str(len(comparison.columns) + 1) + r"}{@{}l}{\textit{" + heading + r"}} \\",
            r"\addlinespace[2pt]",
            "Regime & " + " & ".join(comparison.columns) + r" \\",
            r"\midrule",
        ])
        for regime, row in comparison.iterrows():
            values = [value.split(" / ")[position] for value in row]
            lines.append(regime + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def export_in_sample_fit_outputs(summary, regime_figures, figure_dir, table_dir):
    """Export the existing five figures and one compact inclusion/width table.

    No fitting or simulation is performed. Separate panels report inclusion
    (%) and mean interval width (bp), rounded only for presentation.
    """
    figure_dir, table_dir = Path(figure_dir), Path(table_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    regimes = summary["Regime"].drop_duplicates().tolist()
    comparison = pd.DataFrame(index=pd.Index(regimes, name="Regime"))
    for maturity, (fig, _) in regime_figures.items():
        rows = summary.loc[summary["Maturity"] == maturity].set_index("Regime").reindex(regimes)
        comparison[maturity] = [
            f"{inclusion:.2f} / {width:.1f}"
            for inclusion, width in zip(rows["Inclusion (%)"], rows["Mean interval width (bp)"])
        ]
        fig.savefig(figure_dir / f"vasicek_{maturity.lower()}_regimes.pdf")
    latex = _interval_table_latex(comparison)
    (table_dir / "vasicek_in_sample_intervals.tex").write_text(latex)
    return comparison


def plot_standardised_residuals(residual_plot_data, maturity, report_style):
    """Regime histograms and normal Q-Q plots with shared scales."""
    with plt.style.context(report_style):
        fig, axes = plt.subplots(
            len(residual_plot_data.values), 2, figsize=(150/25.4, 220/25.4),
            sharex="col", sharey="col", squeeze=False,
        )
        for (regime, z), (hist_ax, qq_ax) in zip(residual_plot_data.values.items(), axes):
            hist_ax.hist(z, bins=residual_plot_data.bins, density=True, color="#0072B2",
                         alpha=.65, edgecolor="white", linewidth=.25)
            hist_ax.plot(residual_plot_data.normal_grid, residual_plot_data.normal_density, color="#D55E00", linewidth=1,
                         label="Standard normal")
            hist_ax.set(title=f"{regime}: distribution", ylabel="Density",
                        xlim=(residual_plot_data.limits[0], residual_plot_data.limits[1]))
            row = residual_plot_data.summary.loc[regime]
            hist_ax.text(.98, .96,
                         f"n={int(row['N'])}\nSkew={row['Skewness']:.2f}\nExcess kurtosis={row['Excess kurtosis']:.2f}",
                         transform=hist_ax.transAxes, ha="right", va="top", fontsize=6,
                         bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=1))
            theoretical, ordered = residual_plot_data.qq_values[regime]
            qq_ax.scatter(theoretical, ordered, s=3, color="#0072B2", alpha=.6,
                          linewidths=0, rasterized=False)
            qq_ax.plot([-residual_plot_data.qq_limit, residual_plot_data.qq_limit], [-residual_plot_data.qq_limit, residual_plot_data.qq_limit],
                       color="#D55E00", linewidth=.9, linestyle="--")
            qq_ax.set(title=f"{regime}: normal Q–Q", ylabel="Residual quantile",
                      xlim=(-residual_plot_data.qq_limit, residual_plot_data.qq_limit), ylim=(residual_plot_data.limits[0]-.1, residual_plot_data.limits[1]+.1))
            for ax in (hist_ax, qq_ax):
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(True)
                ax.set_axisbelow(True)
        axes[0, 0].legend(loc="upper left", frameon=False, fontsize=6)
        axes[-1, 0].set_xlabel("Standardised residual (dimensionless)")
        axes[-1, 1].set_xlabel("Theoretical standard normal quantile")
        fig.tight_layout(rect=(0, 0, 1, 1), h_pad=1, w_pad=1.3)
    return fig, axes


def excess_kurtosis_table(plot_data, maturities):
    """Regime-by-maturity table of unrounded excess-kurtosis estimates."""
    return pd.DataFrame({
        maturity: plot_data[maturity].summary["Excess kurtosis"]
        for maturity in maturities
    })


def plot_combined_qq(plot_data, report_style, maturities=("1Y", "10Y", "30Y")):
    """Five rows by three maturities, with common scales and identity lines."""
    regimes = list(plot_data[maturities[0]].values)
    q_limit = max(plot_data[m].qq_limit for m in maturities)
    low = min(plot_data[m].limits[0] for m in maturities) - .1
    high = max(plot_data[m].limits[1] for m in maturities) + .1
    with plt.style.context(report_style), plt.rc_context({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
    }):
        fig, axes = plt.subplots(len(regimes), len(maturities),
                                 figsize=(150/25.4, 190/25.4),
                                 sharex=True, sharey=True, squeeze=False)
        for row, regime in enumerate(regimes):
            for col, maturity in enumerate(maturities):
                ax = axes[row, col]
                theoretical, ordered = plot_data[maturity].qq_values[regime]
                ax.scatter(theoretical, ordered, s=2, color="#0072B2",
                           alpha=.6, linewidths=0, rasterized=False)
                ax.plot([-q_limit, q_limit], [-q_limit, q_limit],
                        color="#D55E00", linewidth=.8, linestyle="--")
                ax.set(xlim=(-q_limit, q_limit), ylim=(low, high))
                ax.set_xticks([-3, 0, 3])
                if row == 0:
                    ax.set_title(maturity)
                if col == 0:
                    ax.set_ylabel(f"{regime}\nResidual quantile")
        fig.supxlabel("Theoretical standard normal quantile", fontsize=8)
        fig.tight_layout(rect=(0, .025, 1, 1), h_pad=.8, w_pad=.8)
    return fig, axes


def _export_table(frame, tex_path, pdf_path, headers, report_style, integer_columns=()):
    """Write an includable tabular and a standalone vector PDF of the same data."""
    text = frame.copy().astype(object)
    for column in frame:
        text[column] = frame[column].map(
            (lambda value: f"{value:.0f}") if column in integer_columns
            else (lambda value: f"{0. if abs(value) < .0005 else value:.3f}")
        )
    latex = text.rename(columns=headers).rename_axis(None).to_latex(
        index=True, index_names=False, escape=False,
        column_format="@{}l" + "r" * len(frame.columns) + "@{}",
    )
    latex = latex.replace("\n &", "\nRegime &", 1)
    tex_path.write_text(latex)
    pdf_headers = {"Excess kurtosis": "Excess\nkurtosis",
                   "Outside 95% normal band (%)": "Outside 95%\nnormal band (%)"}
    labels = [pdf_headers.get(c, headers.get(c, c)) for c in frame.columns]
    with plt.style.context(report_style):
        fig, ax = plt.subplots(figsize=(150/25.4, 43/25.4))
        ax.axis("off")
        cells = [[regime, *text.loc[regime].tolist()] for regime in text.index]
        widths = [.25] + [.75 / len(frame.columns)] * len(frame.columns)
        table = ax.table(cellText=cells, colLabels=["Regime", *labels],
                         colWidths=widths, cellLoc="right", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.25)
        for (row, col), cell in table.get_celld().items():
            cell.visible_edges = "B" if row in (0, len(frame)) else ""
            cell.set_linewidth(.5)
            if row == 0:
                cell.set_height(cell.get_height() * 1.4)
                if col == len(frame.columns) and len(frame.columns) == 6:
                    cell.set_text_props(fontsize=6)
            if col == 0:
                cell.set_text_props(ha="left")
        fig.tight_layout(pad=.25)
        fig.savefig(pdf_path)
        plt.close(fig)


def export_residual_outputs(residual_results, plot_data, kurtosis_table,
                            combined_figure, figure_dir, table_dir, report_style):
    """Reuse displayed figures and summaries; export stable PDF/LaTeX filenames."""
    figure_dir, table_dir = Path(figure_dir), Path(table_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    combined_figure.savefig(figure_dir / "vasicek_qq_selected_maturities.pdf")
    _export_table(kurtosis_table, table_dir / "vasicek_residual_excess_kurtosis.tex",
                  table_dir / "vasicek_residual_excess_kurtosis.pdf", {}, report_style)
    headers = {"N": "N", "Mean": "Mean", "SD": "SD", "Skewness": "Skewness",
               "Excess kurtosis": r"\shortstack{Excess\\kurtosis}",
               "Outside 95% normal band (%)": r"\shortstack{Outside 95\%\\normal band (\%)}"}
    for maturity, result in residual_results.items():
        stem = f"vasicek_{maturity.lower()}"
        result[0].savefig(figure_dir / f"{stem}_standardised_residuals.pdf")
        _export_table(plot_data[maturity].summary,
                      table_dir / f"{stem}_residual_summary.tex",
                      table_dir / f"{stem}_residual_summary.pdf",
                      headers, report_style, integer_columns=("N",))


