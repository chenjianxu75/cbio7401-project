"""Table 1, Pathway 2: can another standard-error formula give the paper's SEs (0.0057 / 0.0139 / 0.0122)?

Step 5's own formula cannot: SE(TE)^2 = SE(NDE)^2 + SE(NIE)^2, so TE's SE is never below NIE's, and the paper prints 0.0122 < 0.0139.
This applies other formulas to the per-DAG estimates of results/table1_per_dag.csv, over all 16 DAGs and over every subset of DAGs
whose estimates lie within 0.01 of the paper's, and reads the spread of the three fresh repeats (runs/table1_archive/rep_h*).

    py -3.9 code/table1_p2_se_candidates.py
Writes results/table1_p2_se_candidates.csv.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_EST = np.array([0.0261 - 0.0007, 0.2767 + 0.0231, 0.3028 + 0.0224])
PAPER_SE = np.array([0.0057, 0.0139, 0.0122])


def formulas(a: np.ndarray) -> dict:
    """a columns: nde, nie, te, var_nde, var_nie, one row per DAG. Each formula returns SE of NDE, NIE, TE."""
    n = len(a)
    between = a[:, :3].var(axis=0)
    within = np.array([a[:, 3].mean(), a[:, 4].mean(), a[:, 3].mean() + a[:, 4].mean()])
    return {'archive_step5': np.sqrt([within[0] + between[0] * (1 + 1 / n), within[1] + between[1] * (1 + 1 / n),
                                      within[0] + within[1] + (between[0] + between[1]) * (1 + 1 / n)]),
            'within_only': np.sqrt(within),
            'between_only': np.sqrt(between),
            'mean_over_dags': np.sqrt(between / n),
            'within_plus_between_over_n': np.sqrt((within + between) / n)}


def main():
    t = pd.read_csv(ROOT / 'results' / 'table1_per_dag.csv')
    p2 = t[t.path == 'V12 -> V10 -> V6'][['nde', 'nie', 'te', 'var_nde', 'var_nie']].to_numpy()
    rows = [dict(subset='all 16 DAGs', n=len(p2), formula=k, se_nde=v[0], se_nie=v[1], se_te=v[2], max_se_gap=np.abs(v - PAPER_SE).max())
            for k, v in formulas(p2).items()]
    best, near = {}, 0
    for r in range(1, len(p2) + 1):
        for s in itertools.combinations(range(len(p2)), r):
            a = p2[list(s)]
            if np.abs(a[:, :3].mean(axis=0) - PAPER_EST).max() >= 0.01:
                continue
            near += 1
            for k, v in formulas(a).items():
                gap = np.abs(v - PAPER_SE).max()
                if k not in best or gap < best[k]['max_se_gap']:
                    best[k] = dict(subset='closest subset near the estimates', n=r, formula=k, se_nde=v[0], se_nie=v[1], se_te=v[2], max_se_gap=gap)
    rows += list(best.values())
    reps = [pd.read_csv(p) for p in sorted((ROOT / 'runs' / 'table1_archive').glob('rep_h*/step5_bma_effects.csv'))]
    e = np.array([r[r.Path == 'V12 -> V10 -> V6'][['NDE_BMA', 'NIE_BMA', 'TE_BMA']].to_numpy()[0] for r in reps])
    v = e.std(axis=0, ddof=1)
    rows.append(dict(subset=f'{len(reps)} repeats of steps 4-5', n=16, formula='spread_over_repeats', se_nde=v[0], se_nie=v[1], se_te=v[2],
                     max_se_gap=np.abs(v - PAPER_SE).max()))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'results' / 'table1_p2_se_candidates.csv', index=False)
    pd.set_option('display.width', 200)
    print('paper SE:', PAPER_SE, '| subsets near the estimates:', near)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
