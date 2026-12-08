"""Collect Table 1 results: (i) fresh end-to-end reproduction on our LowDim-L, (ii) replay of the archived artefacts.

    py -3.9 code/aggregate_table1.py
Writes results/table1_fresh.csv, results/table1_archive_replay.csv and results/table1.md.
Bias is reported as estimate - truth (our convention); the paper's Pathway-1 numbers match truth - estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / 'data' / 'table4' / 'LowDim-L_s2025' / 'table1'
REPLAY = ROOT / 'runs' / 'archive_replay_table1'
EFFECTS = ('NDE', 'NIE', 'TE')

# paper Table 1 (PDF text layer). Rows per pathway: bias, SE, CI_upper, CI_lower; method order as in the paper
PAPER_METHODS = ['DeepMed', 'Lasso', 'RF', 'GBM', 'SIGMA']
PAPER = {
    'Pathway 1 (V5->V19->V16)': {
        'bias': [-0.0637, -0.2098, -0.2263, 0.0713, -0.0066, 0.0777, 0.0339, 0.4347, -0.2074, 0.0811,
                 0.1414, 0.2084, -0.1360, -0.1361, 0.0746],
        'se': [0.0497, 0.0139, 0.0082, 0.0058, 0.0063, 0.0575, 0.0151, 0.0095, 0.0152, 0.0078,
               0.1008, 0.0207, 0.0064, 0.0143, 0.0078],
        'ci_upper': [0.0258, 0.2292, 0.2345, -0.0677, 0.0112, 0.2850, 0.2458, -0.1661, 0.4064, 0.1873,
                     0.2497, 0.4587, 0.0463, 0.4064, 0.1873],
        'ci_lower': [-0.1688, 0.1748, 0.2025, -0.0905, -0.0136, 0.0596, 0.1865, -0.2033, 0.3503, 0.1480,
                     -0.0481, 0.3776, 0.0213, 0.3503, 0.1479]},
    'Pathway 2 (V12->V10->V6)': {
        'bias': [0.0185, -0.0114, -0.0653, 0.0158, 0.0007, 0.1397, 0.0643, 0.1542, 0.0942, -0.0231,
                 0.1556, 0.0530, 0.0889, -0.0573, -0.0224],
        'se': [0.0306, 0.0061, 0.0081, 0.0371, 0.0057, 0.0759, 0.0090, 0.0091, 0.0328, 0.0139,
               0.0844, 0.0103, 0.0123, 0.1629, 0.0122],
        'ci_upper': [0.0677, 0.0494, 0.0366, 0.1072, 0.0829, 0.2857, 0.2300, 0.3270, 0.1403, 0.2662,
                     0.3128, 0.2700, 0.2379, 0.6795, 0.3491],
        'ci_lower': [-0.0524, 0.0255, 0.0142, 0.0757, -0.0623, -0.0118, 0.1947, 0.2727, 0.1047, 0.0689,
                     -0.0183, 0.2296, 0.1899, 0.0408, 0.3014]},
}
# ground truth hard-coded in the archived table2.py / real_NIE.py
ARCHIVE_TRUTH = {'V5 -> V19 -> V16': dict(NDE=-0.007805, NIE=0.250006),
                 'V12 -> V10 -> V6': dict(NDE=0.026149, NIE=0.276690)}


def fresh() -> pd.DataFrame:
    gt = {' -> '.join(g['path']): g['raw'] for g in json.loads((T1 / 'path_ground_truth.json').read_text())}
    rows = []
    sig = pd.read_csv(T1 / 'sigma_step5_bma_effects.csv')
    for _, r in sig.iterrows():
        for e in EFFECTS:
            rows.append(dict(path=r['Path'], method='SIGMA', setting='paper pipeline (1000 DAGs, BMA)',
                             effect=e, estimate=r[f'{e}_BMA'], se=r[f'{e}_BMA_SE'],
                             ci_lower=r[f'{e}_BMA_CI_Lower'], ci_upper=r[f'{e}_BMA_CI_Upper'],
                             n_dags=r['N_DAGs_Used_In_BMA'], pss=r['Frequency']))
    for fname, setting in (('baselines_oracle_s0.json', 'imputed data, true adjustment set'),
                           ('baselines_nocov_s0.json', 'imputed data, no covariates'),
                           ('baselines_oracle_complete_s0.json', 'complete data, true adjustment set')):
        f = T1 / fname
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            for e in EFFECTS:
                rows.append(dict(path=' -> '.join(r['path']), method=r['learner'], setting=setting, effect=e,
                                 estimate=r[e]['estimate'], se=r[e]['se'], ci_lower=r[e]['ci_lower'],
                                 ci_upper=r[e]['ci_upper']))
    df = pd.DataFrame(rows)
    df['truth'] = [gt[p][e] for p, e in zip(df.path, df.effect)]
    df['bias'] = df.estimate - df.truth
    df['abs_bias'] = df.bias.abs()
    df['covers'] = (df.ci_lower <= df.truth) & (df.truth <= df.ci_upper)
    return df


def replay() -> pd.DataFrame:
    rows = []
    for f, label in ((REPLAY / 'archived_step5_bma_effects_2025-05-15.csv', 'archived output (2025-05-15)'),
                     *[(p, 'step 5 re-run on archived step 4') for p in
                       REPLAY.glob('step5_effect_results_*replay_sg_rma_step5*/step5_bma_effects.csv')]):
        sig = pd.read_csv(f)
        for _, r in sig.iterrows():
            t = dict(ARCHIVE_TRUTH[r['Path']])
            t['TE'] = t['NDE'] + t['NIE']
            for e in EFFECTS:
                rows.append(dict(source=label, path=r['Path'], effect=e, estimate=r[f'{e}_BMA'],
                                 se=r[f'{e}_BMA_SE'], ci_lower=r[f'{e}_BMA_CI_Lower'],
                                 ci_upper=r[f'{e}_BMA_CI_Upper'], truth=t[e],
                                 truth_minus_estimate=t[e] - r[f'{e}_BMA']))
    df = pd.DataFrame(rows)
    pr = []
    for pathway, vals in PAPER.items():
        for k, e in enumerate(EFFECTS):
            for j, m in enumerate(PAPER_METHODS):
                i = 5 * k + j
                pr.append(dict(source='paper Table 1', pathway=pathway, method=m, effect=e, bias=vals['bias'][i],
                               se=vals['se'][i], ci_lower=vals['ci_lower'][i], ci_upper=vals['ci_upper'][i]))
    return df, pd.DataFrame(pr)


def main():
    res = ROOT / 'results'
    res.mkdir(exist_ok=True)
    f = fresh()
    f.to_csv(res / 'table1_fresh.csv', index=False)
    r, p = replay()
    r.to_csv(res / 'table1_archive_replay.csv', index=False)
    p.to_csv(res / 'table1_paper.csv', index=False)
    lines = ['# Table 1 reproduction', '', '## Fresh end-to-end run (our LowDim-L, seed 2025)', '']
    for setting in f.setting.unique():
        sub = f[f.setting == setting]
        lines.append(f'### {setting}')
        lines.append('')
        lines.append('| path | method | effect | truth | estimate | bias (est-truth) | SE | 95% CI | covers |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        for _, x in sub.iterrows():
            lines.append(f"| {x.path} | {x.method} | {x.effect} | {x.truth:+.4f} | {x.estimate:+.4f} | {x.bias:+.4f} | "
                         f"{x.se:.4f} | [{x.ci_lower:+.4f}, {x.ci_upper:+.4f}] | {'yes' if x.covers else 'no'} |")
        lines.append('')
    lines += ['## Replay of the archived Table 1 artefacts', '',
              '| source | path | effect | estimate | SE | 95% CI | truth (table2.py) | truth - estimate |',
              '|---|---|---|---|---|---|---|---|']
    for _, x in r.iterrows():
        lines.append(f"| {x.source} | {x.path} | {x.effect} | {x.estimate:+.4f} | {x.se:.4f} | "
                     f"[{x.ci_lower:+.4f}, {x.ci_upper:+.4f}] | {x.truth:+.4f} | {x.truth_minus_estimate:+.4f} |")
    lines += ['', '## Paper Table 1 (as printed)', '', '| pathway | method | effect | bias | SE | CI lower | CI upper |',
              '|---|---|---|---|---|---|---|']
    for _, x in p.iterrows():
        lines.append(f'| {x.pathway} | {x.method} | {x.effect} | {x.bias:+.4f} | {x.se:.4f} | {x.ci_lower:+.4f} | '
                     f'{x.ci_upper:+.4f} |')
    (res / 'table1.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:60]))


if __name__ == '__main__':
    main()
