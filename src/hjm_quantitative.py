"""Descriptive Q-versus-realised comparisons and rolling PCA stability.

Rates enter as decimals. Reported deviations and interval widths use basis
points; instantaneous yield diffusion uses basis points per square root of year.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hjm_curves import CurveConfig, load_jgb_yields, prepare_hjm_curves
from hjm_model import (DT, GaussianHJM, estimate_pca_factors, integrated_forwards,
                       select_origins, zero_yield_diffusion)

ROOT = Path(__file__).resolve().parents[1]
REGIMES = {
    'Pre-QQE': ('2001-01-01', '2013-04-01'),
    'QQE': ('2013-04-01', '2016-09-01'),
    'YCC': ('2016-09-01', '2022-12-01'),
    'YCC relaxation': ('2022-12-01', '2024-03-01'),
    'Normalisation': ('2024-03-01', '2026-09-01'),
}
SETTINGS = dict(training_observations=127, n_factors=3, n_paths=1000,
                horizon=60, rolling_step=20, seed=20261030, dt=DT)
SELECTED = (1., 5., 10., 20., 30.)


def rolling_records(curves, cache_dir, settings=None, regimes=None):
    """Reuse per-origin NPZs or simulate terminal draws with existing HJM functions.

    Uses the evaluate_hjm origin schedule and SeedSequence
    spawn order. Avoids daily quantiles and storing unneeded daily paths. Cache
    keys include input data, model/curve source and every numerical setting.
    Terminal draws and PCA functions are retained for future analyses.
    """
    cfg, regimes = settings or SETTINGS, regimes or REGIMES
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(curves.quotes, index=True).values.tobytes())
    h.update(curves.forwards.to_numpy().tobytes())
    # Bump this version if terminal simulation or cache semantics change.
    h.update(b'terminal-cache-v1')
    for file in ('hjm_model.py', 'hjm_curves.py'):
        h.update((ROOT / 'src' / file).read_bytes())
    h.update(json.dumps([cfg, regimes, vars(curves.config)], sort_keys=True).encode())
    fingerprint = h.hexdigest()
    x = curves.forwards.columns.to_numpy(dtype=float)
    tenors = x[1:]
    sequence = np.random.SeedSequence(cfg['seed'])
    records = []
    for regime, (start, end) in regimes.items():
        dates = curves.forwards.index
        dates = dates[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))]
        complete = curves.diagnostics.all_quotes_observed.loc[dates]
        origins = select_origins(complete, training_changes=cfg['training_observations']-1,
                                 n_steps=cfg['horizon'], mode='rolling',
                                 rolling_step=cfg['rolling_step'])
        seeds = sequence.spawn(len(origins))
        for i, seed in zip(origins, seeds):
            training = dates[i-cfg['training_observations']:i]
            evaluation = dates[i:i+cfg['horizon']+1]
            cache = cache_dir / f'{evaluation[0]:%Y%m%d}_{fingerprint[:16]}.npz'
            if cache.exists():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved['fingerprint']) != fingerprint:
                        raise ValueError('Cache fingerprint mismatch')
                    r = {k: saved[k].copy() for k in saved.files
                         if k not in ('fingerprint', 'terminal_draws')}
                for k in ('origin', 'target'):
                    r[k] = pd.Timestamp(str(r[k]))
                for k in ('training_dates', 'evaluation_dates'):
                    r[k] = pd.DatetimeIndex(r[k])
                r['regime'] = str(r['regime'])
            else:
                factors = estimate_pca_factors(curves.forwards.loc[training], cfg['n_factors'], cfg['dt'])
                for terminal in GaussianHJM(factors).iter_curves(
                        curves.forwards.loc[evaluation[0]].to_numpy(), cfg['horizon'],
                        cfg['n_paths'], cfg['dt'], seed):
                    pass
                draws = integrated_forwards(terminal, x)[..., 1:]/tenors
                lower, upper = np.quantile(draws, [.05, .95], axis=0)
                r = dict(regime=regime, origin=evaluation[0], target=evaluation[-1],
                         training_dates=training, evaluation_dates=evaluation,
                         tenors=tenors, mean=draws.mean(axis=0), lower=lower, upper=upper,
                         actual=-curves.log_discount_spline(evaluation[-1])(tenors)/tenors,
                         valid=bool(complete.loc[evaluation[-1]]), factor_tenors=x,
                         sigma=factors.sigma, diffusion=zero_yield_diffusion(factors),
                         explained=factors.explained_variance_ratio, n_changes=factors.n_changes,
                         n_paths=cfg['n_paths'], terminal_draws=draws,
                         seed_spawn_key=np.array(seed.spawn_key))
                payload = dict(r, fingerprint=fingerprint)
                for k in ('origin', 'target'):
                    payload[k] = str(payload[k])
                for k in ('training_dates', 'evaluation_dates'):
                    payload[k] = payload[k].to_numpy(dtype='datetime64[ns]')
                temporary = cache.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **payload)
                temporary.replace(cache)
            # Do not hold every terminal distribution in memory.
            r.pop('terminal_draws', None)
            records.append(r)
        print(f'{regime}: {len(origins)} rolling origins (cache reused where available)', flush=True)
    return records, fingerprint


def validate_records(records, curves, regimes=None, settings=None):
    """Fail on leakage, wrong schedule/horizon, tenor mismatches or nonfinite data."""
    regimes, cfg = regimes or REGIMES, settings or SETTINGS
    audit = []
    for name, (start, end) in regimes.items():
        dates = curves.forwards.index
        dates = dates[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))]
        complete = curves.diagnostics.all_quotes_observed.loc[dates]
        expected = dates[select_origins(complete, training_changes=cfg['training_observations']-1,
                                        n_steps=cfg['horizon'], mode='rolling',
                                        rolling_step=cfg['rolling_step'])]
        runs = [r for r in records if r['regime'] == name]
        if list(expected) != [r['origin'] for r in runs]:
            raise ValueError(f'{name}: results do not match the rolling schedule')
        for r in runs:
            i = dates.get_loc(r['origin'])
            training, evaluation = r['training_dates'], r['evaluation_dates']
            if not training.equals(dates[i-cfg['training_observations']:i]) or not evaluation.equals(dates[i:i+cfg['horizon']+1]):
                raise ValueError('Training/evaluation date mismatch or regime crossing')
            if r['target'] != evaluation[-1] or r['n_changes'] != cfg['training_observations']-1 or r['n_paths'] != cfg['n_paths']:
                raise ValueError('Unexpected horizon, PCA sample or path count')
            grid = curves.forwards.columns.to_numpy()
            actual = -curves.log_discount_spline(r['target'])(r['tenors'])/r['tenors']
            if (not np.array_equal(r['factor_tenors'], grid)
                    or not np.array_equal(r['tenors'], grid[1:])
                    or not np.allclose(r['actual'], actual, rtol=0, atol=1e-14)):
                raise ValueError('Saved results do not match the curve grid or realised yields')
            if bool(r['valid']) != bool(complete.loc[r['target']]):
                raise ValueError('Target completeness mismatch')
            for key in ('mean', 'lower', 'upper', 'actual', 'sigma', 'diffusion', 'explained'):
                if not np.isfinite(r[key]).all():
                    raise ValueError(f'Nonfinite {key}')
            if np.any(r['lower'] > r['upper']):
                raise ValueError('Reversed simulation interval')
            audit.append(dict(regime=name, origin=r['origin'], target=r['target'],
                              training_start=training[0], training_end=training[-1],
                              pca_changes=int(r['n_changes']), target_complete=bool(r['valid'])))
    return pd.DataFrame(audit)


def comparison_tables(records):
    """Terminal descriptive comparisons, equal weights over valid origin/tenor pairs."""
    rows = []
    for r in records:
        if not r['valid']:
            continue
        for j, maturity in enumerate(r['tenors']):
            rows.append(dict(regime=r['regime'], origin=r['origin'], target=r['target'],
                             maturity_years=maturity, q_mean_decimal=r['mean'][j],
                             realised_decimal=r['actual'][j], q05_decimal=r['lower'][j],
                             q95_decimal=r['upper'][j],
                             absolute_deviation_bp=abs(r['mean'][j]-r['actual'][j])*10000,
                             included_90=bool(r['lower'][j] <= r['actual'][j] <= r['upper'][j]),
                             interval_width_bp=(r['upper'][j]-r['lower'][j])*10000))
    detail = pd.DataFrame(rows)
    def aggregate(keys):
        return detail.groupby(keys, sort=False).agg(
            n_pairs=('included_90', 'size'), mean_absolute_deviation_bp=('absolute_deviation_bp', 'mean'),
            inclusion_rate=('included_90', 'mean'), mean_interval_width_bp=('interval_width_bp', 'mean')).reset_index()
    profiles = aggregate(['regime', 'maturity_years'])
    # Compact summary equally weights the 13 original JGB quote maturities.
    original = tuple(float(i) for i in range(1, 11)) + (15., 20., 30.)
    selected = detail[np.isclose(detail.maturity_years.to_numpy()[:, None], original).any(axis=1)]
    summary = selected.groupby('regime', sort=False).agg(
        n_origins=('origin', 'nunique'), n_pairs=('included_90', 'size'),
        mean_absolute_deviation_bp=('absolute_deviation_bp', 'mean'),
        inclusion_rate=('included_90', 'mean'), mean_interval_width_bp=('interval_width_bp', 'mean')).reset_index()
    return detail, profiles, summary


def volatility_tables(records, selected=SELECTED):
    """Rotation/sign invariant integrated diffusion; PCA shares remain ranked by variance."""
    rows, shares, factors = [], [], []
    for r in records:
        for j, maturity in enumerate(r['tenors']):
            rows.append(dict(regime=r['regime'], origin=r['origin'], maturity_years=maturity,
                             diffusion_bp_sqrt_year=r['diffusion'][j]*10000))
        shares.append(dict(regime=r['regime'], origin=r['origin'], **{
            f'pc{k+1}_share': v for k, v in enumerate(r['explained'])}))
        for j, maturity in enumerate(r['factor_tenors']):
            factors.append(dict(regime=r['regime'], origin=r['origin'], maturity_years=maturity,
                                **{f'factor{k+1}_bp_sqrt_year': v*10000 for k, v in enumerate(r['sigma'][j])}))
    curves = pd.DataFrame(rows)
    profile = curves.groupby(['regime', 'maturity_years'], sort=False).diffusion_bp_sqrt_year.agg(
        n_windows='size', median='median', q25=lambda x: x.quantile(.25),
        q75=lambda x: x.quantile(.75), minimum='min', maximum='max').reset_index()
    profile['iqr'] = profile.q75-profile.q25
    summary = profile[np.isclose(profile.maturity_years.to_numpy()[:, None], selected).any(axis=1)].copy()
    return curves, profile, summary, pd.DataFrame(shares), pd.DataFrame(factors)


def make_figures(profiles, vol_curves, vol_profiles, destination, regimes=None):
    """Export vector PDFs and 300-dpi PNG previews of the descriptive summaries."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    regimes = regimes or REGIMES
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(regimes, ['#666666', '#009E73', '#0072B2', '#CC79A7', '#D55E00']))
    styles = ['-', '--', '-.', ':', '-']
    def save(fig, name):
        fig.savefig(destination / f'{name}.pdf', bbox_inches='tight')
        fig.savefig(destination / f'{name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    with plt.style.context(ROOT / 'src/report.mplstyle'):
        fig, axes = plt.subplots(3, 1, figsize=(6.5, 7.4), sharex=True, layout='constrained')
        for (name, color), ls in zip(colors.items(), styles):
            data = profiles[profiles.regime == name]
            for ax, key, multiplier in zip(axes, ['mean_absolute_deviation_bp', 'inclusion_rate', 'mean_interval_width_bp'], [1, 100, 1]):
                ax.plot(data.maturity_years, data[key]*multiplier, color=color, ls=ls, label=name)
        for ax, label in zip(axes, ['Mean absolute deviation (bp)', 'Inclusion in 90% Q interval (%)', 'Mean 90% Q interval width (bp)']):
            ax.set(ylabel=label, xlim=(0, 30), ylim=(0, None))
        axes[1].set_ylim(0, 100)
        axes[0].legend(ncol=3, fontsize=8)
        axes[0].set_title('Descriptive Q-versus-realised comparison: 60 trading days', loc='left')
        axes[-1].set_xlabel('Maturity (years)')
        save(fig, 'q_realised_maturity_profiles')
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True, sharey=True, layout='constrained')
        for ax, maturity in zip(axes, [10., 30.]):
            for name, (start, end) in regimes.items():
                ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=colors[name], alpha=.08)
                data = vol_curves[(vol_curves.regime == name) & np.isclose(vol_curves.maturity_years, maturity)]
                ax.plot(data.origin, data.diffusion_bp_sqrt_year, color=colors[name], lw=1, label=name)
            ax.set_title(f'{maturity:g}Y', loc='left')
            ax.set_ylim(bottom=0)
            ax.set_ylabel(r'Diffusion (bp / $\sqrt{\mathrm{year}}$)')
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axes[-1].set_xlabel('PCA estimation / simulation starting date')
        save(fig, 'rolling_zero_yield_diffusion')
        fig, axes = plt.subplots(3, 2, figsize=(7, 7.8), sharex=True, sharey=True, layout='constrained')
        for ax, name in zip(axes.flat, regimes):
            data = vol_profiles[vol_profiles.regime == name]
            ax.fill_between(data.maturity_years, data.minimum, data.maximum, color=colors[name], alpha=.09, label='Window range')
            ax.fill_between(data.maturity_years, data.q25, data.q75, color=colors[name], alpha=.3, label='Window IQR')
            ax.plot(data.maturity_years, data['median'], color=colors[name], label='Window median')
            ax.set(title=name, xlim=(0, 30), ylim=(0, None))
            ax.tick_params(labelbottom=True)
        axes.flat[-1].axis('off')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc='center')
        fig.supxlabel('Maturity (years)')
        fig.supylabel(r'Instantaneous zero-yield diffusion (bp / $\sqrt{\mathrm{year}}$)')
        save(fig, 'within_regime_diffusion_variability')


def export_analysis(records, curves, output_dir, fingerprint='existing notebook evaluations'):
    """Reusable entry point for cached or in-memory rolling results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = validate_records(records, curves)
    detail, profiles, summary = comparison_tables(records)
    vol_curves, vol_profiles, vol_summary, shares, factors = volatility_tables(records)
    share_summary = shares.groupby('regime', sort=False).agg({
        f'pc{k}_share': ['median', lambda x: x.quantile(.25), lambda x: x.quantile(.75)] for k in range(1, 4)})
    share_summary.columns = [f'pc{k}_share_{stat}' for k in range(1, 4)
                             for stat in ('median', 'q25', 'q75')]
    share_summary = share_summary.reset_index()
    tables = dict(origin_audit=audit, q_realised_by_origin_maturity=detail,
                  q_realised_by_regime_maturity=profiles, q_realised_regime_summary=summary,
                  rolling_zero_yield_diffusion=vol_curves, diffusion_maturity_profile_summary=vol_profiles,
                  diffusion_selected_maturities=vol_summary, rolling_pca_explained_variance=shares,
                  pca_explained_variance_summary=share_summary, rolling_forward_factor_functions=factors)
    for name, table in tables.items():
        table.to_csv(output_dir / f'{name}.csv', index=False, float_format='%.10g')
    compact = summary.drop(columns='n_pairs').rename(columns={
        'regime': 'Regime', 'n_origins': 'Origins',
        'mean_absolute_deviation_bp': 'MAD (bp)', 'inclusion_rate': r'Inclusion (\%)',
        'mean_interval_width_bp': 'Width (bp)'})
    compact[r'Inclusion (\%)'] *= 100
    compact.to_latex(output_dir / 'q_realised_regime_summary.tex', index=False,
                     escape=False, float_format='%.2f',
                     caption='Descriptive Q-versus-realised comparison at 60 trading days. '
                             'Equal weights over valid origins and the 13 original JGB maturities. '
                             r'Inclusion refers to the 90\% Q simulation interval.',
                     label='tab:hjm_quantitative_q_realised')
    selected_table = vol_summary[['regime', 'maturity_years', 'n_windows', 'median', 'q25', 'q75', 'iqr']].rename(
        columns={'regime': 'Regime', 'maturity_years': 'Maturity (Y)', 'n_windows': 'Windows',
                 'median': 'Median', 'q25': 'Q25', 'q75': 'Q75', 'iqr': 'IQR'})
    selected_table.to_latex(output_dir / 'diffusion_selected_maturities.tex', index=False,
                            float_format='%.2f', caption='Rolling instantaneous zero-yield diffusion '
                            'in basis points per square root of year. Quartiles describe variability '
                            'across rolling estimates.', label='tab:hjm_quantitative_diffusion')
    make_figures(profiles, vol_curves, vol_profiles, output_dir / 'figures')
    metadata = dict(settings=SETTINGS, regimes=REGIMES, fingerprint=fingerprint,
                    n_origins=len(records), n_valid_targets=int(audit.target_complete.sum()),
                    summary_maturities=list(range(1, 11))+[15, 20, 30],
                    rate_units='decimal', error_width_units='basis points',
                    diffusion_units='basis points / sqrt(year)', inclusion_rate_units='fraction [0,1]')
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/hjm_quantitative')
    args = parser.parse_args()
    curves = prepare_hjm_curves(load_jgb_yields(ROOT / 'data/jgbcme_all.csv'), CurveConfig(), np.linspace(0, 30, 301))
    records, fingerprint = rolling_records(curves, args.output / 'cache')
    tables = export_analysis(records, curves, args.output, fingerprint)
    print(tables['q_realised_regime_summary'].to_string(index=False))
    print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()
