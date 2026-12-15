# Interest Rate Modelling of Japanese Government Bond Yields

This repository accompanies a project report conducted at the Norwegian University of Science and Technology (NTNU), December 2026.

## Project Overview

The project investigates how interest-rate dynamics differ across monetary policy regimes using Japanese government bond (JGB) yield data from January 2001 to August 2026.

Two interest rate models are implemented:

- A one-factor Vasicek model applied to individual maturities.
- A three-factor Gaussian Heath–Jarrow–Morton (HJM) model describing the evolution of the entire yield curve.

Exploratory analysis and principal component analysis (PCA) describe historical yield movements and their covariance structure across regimes.

## Repository Structure

```text
.
├── README.md
├── data/                 # Source JGB yield data
├── notebooks/            # Exploratory analysis and model studies
├── src/                  # Vasicek, HJM, numerical methods and export helpers
├── results/
│   ├── figures/          # Figures included in the report
│   ├── tables/           # LaTeX tables included in the report
│   └── hjm_quantitative/ # CSV inputs for HJM report figures
├── report/               # Project report, LaTeX source and bibliography
└── requirements.txt     # Python dependencies
```

## Data

The analysis is based on Japanese government bond yield data obtained from the Ministry of Finance, Japan.

The local dataset is [data/jgbcme_all.csv](data/jgbcme_all.csv). The report sample contains 6,285 observed dates from 4 January 2001 to 31 August 2026, covering maturities of 1Y–10Y, 15Y, 20Y and 30Y. The supporting yield-curve notebook also displays the shorter 25Y and 40Y histories.

Quotes are recorded in percent, with `-` indicating missing yields. Yield changes are expressed in basis points, while model calculations use decimal rates. Model time advances by `1/252` year per observed trading date. Regime boundaries follow the policy transition months specified in the report.

## Installation and Dependencies

Use Python 3.12. The numerical dependencies are NumPy, pandas, SciPy, Matplotlib, statsmodels and scikit-learn. Jinja2 supports table exports; JupyterLab, IPython, ipykernel and matplotlib-inline provide the notebook environment. Version ranges are specified in [requirements.txt](requirements.txt).

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Select the environment's Python kernel. Notebooks support kernels started in either the repository root or `notebooks/`.

## Reproducing the Results

Run each notebook from top to bottom. The suggested reading order is:

| Notebook | Purpose |
|---|---|
| [general_data_exploration.ipynb](notebooks/general_data_exploration.ipynb) | Data quality, yield history, distributions, volatility and correlations |
| [pca_analysis.ipynb](notebooks/pca_analysis.ipynb) | Full-sample PCA, factor scores and reconstruction |
| [pca_regime_analysis.ipynb](notebooks/pca_regime_analysis.ipynb) | Factor and yield-change autocorrelations across regimes |
| [yield_curve.ipynb](notebooks/yield_curve.ipynb) | Mean and daily yield curves by regime |
| [vasicek.ipynb](notebooks/vasicek.ipynb) | Parameter estimation, fitted distributions, residuals and Monte Carlo studies |
| [HJM.ipynb](notebooks/HJM.ipynb) | Forward curves, fixed-origin comparisons and rolling yield surfaces |

The Vasicek study uses 1,000 exact-transition paths per maturity and regime, re-estimated at 50%, 75% and 100% sample length with fixed seeds. HJM uses 1,000 paths over 60 trading observations, with three factors estimated from the preceding 127 observations. Its main comparison and rolling appendix figures are exported in the same run.

Figures and tables are saved in `results/`, using the shared style in [src/report.mplstyle](src/report.mplstyle). Existing filenames are overwritten. Full notebook and script runs can also recreate supplementary outputs that are not included in the report.

To regenerate HJM PCA and volatility exports using the two retained CSV inputs:

```sh
python src/hjm_report_analysis.py
```

To regenerate those CSV inputs and the simulation cache:

```sh
python src/hjm_quantitative.py
```

The cache is excluded from Git and is not required to build the report. The combined Vasicek parameter/performance table is maintained separately from the notebook exports in [vasicek_combined_parameter_performance.tex](results/tables/vasicek_combined_parameter_performance.tex).

## Project Report

The accompanying report is available as [report/main.pdf](report/main.pdf). Its LaTeX source is [report/main.tex](report/main.tex), with sections in `report/sections/` and references in [report/references.bib](report/references.bib).

To rebuild it, install a LaTeX distribution with `latexmk` and Biber, then run:

```sh
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The report reads its figures and tables from `results/`. When changing the sample or model settings, regenerate the relevant outputs and update the report's counts and findings.

## Author

Karine Grande\
Norwegian University of Science and Technology (NTNU)\
December 2026
