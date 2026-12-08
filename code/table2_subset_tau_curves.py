"""Table 2 exploration: for the reduced-variable runs with background knowledge (code/t2sub_run.py, "mask"), read in the model's
convention, the scores at tau = 0.03 and at each metric's own best tau (upper bound), with Path F1 against all true X -> Y paths inside
the X, M, Y nodes and against the three designed paths only (embedded_paths).

    py -3.9 code/table2_subset_tau_curves.py
Writes results/table2_subset_tau_curves.csv.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code')); sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
from sigma_metrics_paper import read_w
from eval_sigma_discovery import xy_paths
from table2_subgraph_explore import scores, set_f1
from table2_subset_score import DATA
GRID = np.linspace(0.001, 0.1, 100)
rows = []
for cond in ('scr20_mask', 'roles_mask', 'scr50_mask'):
    for run in sorted((ROOT / 'runs/t2sub/runs').glob(f'*/{cond}/s*')):
        info = json.loads((run / 'nodes.json').read_text()); ds = run.parents[1].name
        rec = json.loads((DATA[ds] / 'repro_dataset.json').read_text())
        gt = np.loadtxt(DATA[ds] / f"{rec['dataset_id']}_adj.csv", delimiter=',').astype(int)
        m = read_w(next((run / 'step2_structure_results').glob('*_adj_weighted.csv'))).T     # model convention
        nodes = info['nodes']; roles = sorted({info['x_orig'], info['y_orig'], *info['m_orig']}); lab = {v: k for k, v in enumerate(roles)}
        x, y = lab[info['x_orig']], lab[info['y_orig']]; gs = gt[np.ix_(roles, roles)]
        want = {tuple(lab[v] for v in q) for q in xy_paths(gt, info['x_orig'], info['y_orig'])[0] if all(v in lab for v in q)}
        emb = rec['stats']['embedded_paths']; want_emb = {tuple(lab[v] for v in q) for q in emb['parallel'] + emb['chain']}
        pos = {v: i for i, v in enumerate(nodes)}; ws = np.zeros((len(roles), len(roles)))
        for a in roles:
            for b in roles:
                if a in pos and b in pos: ws[lab[a], lab[b]] = m[pos[a], pos[b]]
        g = np.array([scores(ws > t, gs, x, y, want) for t in GRID])
        ge = np.array([scores(ws > t, gs, x, y, want_emb)[2] for t in GRID])
        i3 = int(np.argmin(np.abs(GRID - 0.03)))
        rows.append(dict(cond=cond, ds=ds, seed=run.name, fixed_adj=g[i3, 0], fixed_ori=g[i3, 1], fixed_path=g[i3, 2], fixed_path_emb=ge[i3],
                         best_adj=g[:, 0].max(), best_ori=g[:, 1].max(), best_path=g[:, 2].max(), best_path_emb=ge.max(),
                         n_true_paths=len(want), n_emb=len(want_emb)))
t = pd.DataFrame(rows)
pd.set_option('display.width', 200)
t.to_csv(ROOT / "results" / "table2_subset_tau_curves.csv", index=False)
print(t.groupby(['cond', 'ds']).mean(numeric_only=True).groupby('cond').agg(['mean', 'sem']).round(3).T.to_string())
