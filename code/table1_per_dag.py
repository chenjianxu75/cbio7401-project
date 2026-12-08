"""Table 1, archived dataset: effect estimates DAG by DAG, and which subsets of DAGs give the paper's Pathway-2 column.

Step 5 of the archive averages one EIF estimate per supporting DAG. This script recomputes those per-DAG estimates with the
archived functions, unchanged, from the archived step-4 predictions, applies the archived BMA formula to every subset of DAGs
(variance = within + between x (1 + 1/N)), and reports the subsets closest to the paper.

    py -3.9 code/table1_per_dag.py
Writes results/table1_per_dag.csv and results/table1_p2_subsets.csv.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs' / 'archive_replay_table1'
NAME = 'dataset_p20_n1000_k2_par1_chn1_seed123'
TRUTH = {'V5 -> V19 -> V16': (-0.0078, 0.2500), 'V12 -> V10 -> V6': (0.0261, 0.2767)}
PAPER_P2 = dict(nde=0.0261 - 0.0007, nie=0.2767 + 0.0231, te=0.3028 + 0.0224, se_nde=0.0057, se_nie=0.0139, se_te=0.0122)


def load_step5():
    spec = importlib.util.spec_from_file_location('step5', ROOT / 'code' / 'sigma_original' / 'sg_rma_step5_effect_estimation.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    logging.disable(logging.CRITICAL)
    return mod


def per_dag(mod) -> pd.DataFrame:
    raw = json.loads((RUN / 'step4' / f'{NAME}_step4_predictions_final.json').read_text())
    sigma = raw['_metadata_info']['global_std_x_residuals_for_continuous_x']
    node_types = mod.load_metadata(str(RUN / f'{NAME}_metadata.json'))
    data = pd.read_csv(RUN / f'{NAME}_data_imputed_vae.csv')
    n = len(data)
    rows = []
    for path_str, dags in raw.items():
        if path_str.startswith('_'):
            continue
        path = tuple(path_str.split(' -> '))
        first = dags[str(min(int(d) for d in dags))]    # step 5 uses the first DAG's intervention levels for every DAG of a path
        for dag, item in dags.items():
            preds = {k: (np.array(v, dtype=float) if isinstance(v, list) else v) for k, v in item['predictions'].items()}
            nde, nie = mod.calculate_eif_scores(obs_data_df=data[list(set(path))].copy(), preds_s=preds, path=path, node_types=node_types,
                                                x_type=first.get('x_variable_type'), x_intervention_levels=first.get('x_intervention_levels'),
                                                mu_x_obs=preds.get('mu_x_obs'), global_std_x_residuals=sigma, n_samples_eif=n)
            own = mod.calculate_eif_scores(obs_data_df=data[list(set(path))].copy(), preds_s=preds, path=path, node_types=node_types,
                                           x_type=item.get('x_variable_type'), x_intervention_levels=item.get('x_intervention_levels'),
                                           mu_x_obs=preds.get('mu_x_obs'), global_std_x_residuals=sigma, n_samples_eif=n)
            cov = item.get('covariates', {})
            rows.append(dict(path=path_str, dag=int(dag), nde=np.nanmean(nde), nie=np.nanmean(nie), var_nde=np.nanvar(nde) / n,
                             nde_own_levels=np.nanmean(own[0]), nie_own_levels=np.nanmean(own[1]),
                             levels=str(np.round(item.get('x_intervention_levels'), 3).tolist()),
                             var_nie=np.nanvar(nie) / n, cov_x=','.join(cov.get(path[0], [])), cov_m=','.join(cov.get(path[1], [])),
                             cov_y=','.join(cov.get(path[2], []))))
    df = pd.DataFrame(rows).sort_values(['path', 'dag'])
    df['te'] = df.nde + df.nie
    return df


def bma(g: pd.DataFrame | np.ndarray) -> tuple:
    """g columns: nde, nie, var_nde, var_nie. The archived formula."""
    a = np.asarray(g, dtype=float)
    n = len(a)
    m1, m2 = a[:, 0].mean(), a[:, 1].mean()
    v1 = a[:, 2].mean() + ((a[:, 0] - m1) ** 2).mean() * (1 + 1 / n)
    v2 = a[:, 3].mean() + ((a[:, 1] - m2) ** 2).mean() * (1 + 1 / n)
    return m1, m2, m1 + m2, np.sqrt(v1), np.sqrt(v2), np.sqrt(v1 + v2)


def main():
    pd.set_option('display.width', 200, 'display.max_colwidth', 40)
    df = per_dag(load_step5())
    res = ROOT / 'results'
    df.to_csv(res / 'table1_per_dag.csv', index=False)
    for path, g in df.groupby('path', sort=False):
        print(f'\n=== {path} ({len(g)} DAGs); BMA of all:', np.round(bma(g[['nde', 'nie', 'var_nde', 'var_nie']]), 4))
        print(g[['dag', 'nde', 'nie', 'te', 'nde_own_levels', 'nie_own_levels', 'levels', 'cov_m', 'cov_y']].round(4).to_string(index=False))
        print('  mean with each DAG using its own levels: NDE', round(g.nde_own_levels.mean(), 4), 'NIE', round(g.nie_own_levels.mean(), 4))
    p2 = df[df.path == 'V12 -> V10 -> V6'].reset_index(drop=True)
    arr = p2[['nde', 'nie', 'var_nde', 'var_nie']].to_numpy()
    rows = []
    idx = range(len(arr))
    for r in range(1, len(arr) + 1):
        for s in itertools.combinations(idx, r):
            m1, m2, te, s1, s2, s3 = bma(arr[list(s)])
            d = np.abs([m1 - PAPER_P2['nde'], m2 - PAPER_P2['nie'], te - PAPER_P2['te']]).max()
            if d < 0.01:
                rows.append(dict(n=r, dags=','.join(str(int(p2.dag[i])) for i in s), nde=m1, nie=m2, te=te, se_nde=s1, se_nie=s2, se_te=s3, max_gap=d,
                                 se_gap=np.abs([s1 - PAPER_P2['se_nde'], s2 - PAPER_P2['se_nie'], s3 - PAPER_P2['se_te']]).max()))
    t = pd.DataFrame(rows)
    print('\npaper Pathway 2 (implied):', {k: round(v, 4) for k, v in PAPER_P2.items()})
    if t.empty:
        print('no subset within 0.01 of all three estimates')
    else:
        t = t.sort_values(['se_gap', 'max_gap'])
        t.to_csv(res / 'table1_p2_subsets.csv', index=False)
        print(f'{len(t)} of {2 ** len(arr) - 1} subsets lie within 0.01 of the three estimates; closest by SE:')
        print(t.head(8).round(4).to_string(index=False))
        print('smallest:', t.sort_values('n').head(5).round(4).to_string(index=False))
    print('median over DAGs:', p2[['nde', 'nie', 'te']].median().round(4).to_dict())


if __name__ == '__main__':
    main()
