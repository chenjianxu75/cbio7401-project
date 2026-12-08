"""Table 1, Pathway 2 (V12 -> V10 -> V6): search for a configuration of SIGMA's step 5 that gives the paper's SIGMA column.

Exploration, not the paper's procedure. Inputs: the archived step-4 predictions (runs/archive_replay_table1), scored with the
archived step-5 functions, one EIF score vector per supporting DAG (16 DAGs). Varied:
    DAG subset     every non-empty subset of the 16 DAGs (a stand-in for another draw of DAG samples)
    levels         'archived' (step 5 applies the first DAG's intervention levels to all DAGs) or 'own' (each DAG its own levels)
    SE formula     archive      within + between x (1 + 1/N); TE as the root of the NDE and NIE variances
                   archive_te   the same, TE from the TE scores (covariance kept)
                   within       mean within-DAG variance only; TE as the sum
                   within_te    mean within-DAG variance only, TE from the TE scores
                   pooled       variance of the averaged score vector / n (the influence function of the uniform average)
                   between_n    variance of the per-DAG estimates / N
    n in the SE    the sample size the score variance is divided by: 10000 (the archived data), 6000 (the n the paper states),
                   5000 (one half, as in two-fold cross-fitting)
Target (truth minus estimate, truths of table2.py): bias 0.0007 / -0.0231 / -0.0224, SE 0.0057 / 0.0139 / 0.0122.

    py -3.9 code/table1_p2_search.py
Writes results/table1_p2_search.csv (best 200) and prints the closest configurations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from table1_per_dag import NAME, RUN, load_step5  # noqa: E402

PATH = 'V12 -> V10 -> V6'
TRUTH = np.array([0.0261, 0.2767, 0.3028])
TARGET_BIAS = np.array([0.0007, -0.0231, -0.0224])
TARGET_EST = TRUTH - TARGET_BIAS
TARGET_SE = np.array([0.0057, 0.0139, 0.0122])


def scores(mod, levels: str):
    raw = json.loads((RUN / 'step4' / f'{NAME}_step4_predictions_final.json').read_text())
    sigma = raw['_metadata_info']['global_std_x_residuals_for_continuous_x']
    node_types = mod.load_metadata(str(RUN / f'{NAME}_metadata.json'))
    data = pd.read_csv(RUN / f'{NAME}_data_imputed_vae.csv')
    dags = raw[PATH]
    first = dags[str(min(int(d) for d in dags))]
    path = tuple(PATH.split(' -> '))
    out = []
    for dag in sorted(dags, key=int):
        item = dags[dag]
        src = first if levels == 'archived' else item
        preds = {k: (np.array(v, dtype=float) if isinstance(v, list) else v) for k, v in item['predictions'].items()}
        nde, nie = mod.calculate_eif_scores(obs_data_df=data[list(set(path))].copy(), preds_s=preds, path=path, node_types=node_types,
                                            x_type=src.get('x_variable_type'), x_intervention_levels=src.get('x_intervention_levels'),
                                            mu_x_obs=preds.get('mu_x_obs'), global_std_x_residuals=sigma, n_samples_eif=len(data))
        out.append(np.vstack([nde, nie, np.asarray(nde) + np.asarray(nie)]))
    return [int(d) for d in sorted(dags, key=int)], np.array(out, dtype=float)   # (dags, 3, n)


def search(phi: np.ndarray, n_se: int) -> pd.DataFrame:
    k, _, n = phi.shape
    phi = np.nan_to_num(phi - 0.0)
    est = phi.mean(axis=2)                                     # (k, 3)
    centered = phi - phi.mean(axis=2, keepdims=True)
    cov = np.einsum('ian,jan->aij', centered, centered) / n   # (3, k, k) covariance of score vectors across DAGs
    within = np.array([np.diag(cov[a]) for a in range(3)]).T / n_se   # (k, 3) variance of each DAG's estimate
    n = n_se
    rows = []
    for mask in range(1, 2 ** k):
        s = [i for i in range(k) if mask >> i & 1]
        N = len(s)
        e = est[s].mean(axis=0)
        b = est[s].var(axis=0)
        w = within[s].mean(axis=0)
        pooled = np.array([cov[a][np.ix_(s, s)].sum() / N ** 2 / n for a in range(3)])
        f = {'archive': np.sqrt([w[0] + b[0] * (1 + 1 / N), w[1] + b[1] * (1 + 1 / N), w[0] + w[1] + (b[0] + b[1]) * (1 + 1 / N)]),
             'archive_te': np.sqrt(w + b * (1 + 1 / N)),
             'within': np.sqrt([w[0], w[1], w[0] + w[1]]),
             'within_te': np.sqrt(w),
             'pooled': np.sqrt(pooled),
             'between_n': np.sqrt(b / N)}
        gap_e = np.abs(e - TARGET_EST).max()
        for name, se in f.items():
            gap_s = np.abs(se - TARGET_SE).max()
            rows.append((mask, N, name, *e, *se, gap_e, gap_s, max(gap_e, gap_s)))
    cols = ['mask', 'n_dags', 'formula', 'nde', 'nie', 'te', 'se_nde', 'se_nie', 'se_te', 'gap_est', 'gap_se', 'gap']
    return pd.DataFrame(rows, columns=cols)


def main():
    mod = load_step5()
    frames = []
    for levels in ('archived', 'own'):
        dags, phi = scores(mod, levels)
        for n_se in (phi.shape[2], 6000, 5000):
            t = search(phi, n_se)
            t['levels'], t['n_se'] = levels, n_se
            t['dags'] = t['mask'].map(lambda m: ','.join(str(dags[i]) for i in range(len(dags)) if m >> i & 1))
            frames.append(t)
    t = pd.concat(frames).sort_values('gap')
    for c in ('nde', 'nie', 'te'):
        t[f'bias_{c}'] = TRUTH[['nde', 'nie', 'te'].index(c)] - t[c]
    t.head(200).to_csv(ROOT / 'results' / 'table1_p2_search.csv', index=False)
    pd.set_option('display.width', 250)
    show = ['levels', 'n_se', 'formula', 'n_dags', 'dags', 'bias_nde', 'bias_nie', 'bias_te', 'se_nde', 'se_nie', 'se_te', 'gap_est', 'gap_se', 'gap']
    print(f'{len(t)} configurations; target bias 0.0007 / -0.0231 / -0.0224, SE 0.0057 / 0.0139 / 0.0122')
    print(t[show].head(12).round(4).to_string(index=False))
    print('\nbest per levels, n and formula:')
    print(t.groupby(['levels', 'n_se', 'formula']).head(1)[show].sort_values('gap').head(14).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
