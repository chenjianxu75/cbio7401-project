"""Monte Carlo ground truth for a single-mediator pathway A -> M -> Y (paper Appendix F.2).

For a pathway A -> M -> Y the paper defines, with reference / comparison treatment levels a* / a,
    NDE = E[Y(a, M(a*))] - E[Y(a*, M(a*))],   NIE = E[Y(a, M(a))] - E[Y(a, M(a*))],   TE = NDE + NIE,
where only M is held at its counterfactual value and every other variable responds to A as usual. This is exactly the
archived generator's calculate_ground_truth() with roles X = A, Y = Y, M = [M]; we call that function on the dataset's
own SEM (rebuilt from <id>_metadata.json), so the truth uses the same simulator as the data.

Binary A uses levels {0, 1}. The imputed table that SIGMA and the baselines read has continuous columns z-scored with
the complete data's mean / SD (step 1), so for a continuous Y the effects are also reported divided by SD(Y).

    python path_ground_truth.py --dataset-dir data/table4/LowDim-L_s2025 --path V10,V8,V2 [--n-sim 100000]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_generate as dg  # noqa: E402


def load_sem(dataset_dir: Path):
    rec = json.loads((dataset_dir / 'repro_dataset.json').read_text())
    ds = rec['dataset_id']
    meta = json.loads((dataset_dir / f'{ds}_metadata.json').read_text())
    adj = np.loadtxt(dataset_dir / f'{ds}_adj.csv', delimiter=',').astype(int)
    g = nx.DiGraph()
    g.add_nodes_from(range(adj.shape[0]))
    g.add_edges_from(zip(*np.nonzero(adj)))
    specs = {}
    for k, s in meta['sem_specs'].items():
        s = dict(s)
        s['parents'] = [int(v) for v in s.get('parents', [])]
        if 'func_params' in s:
            s['func_params'] = {int(a): float(b) for a, b in s['func_params'].items()}
        nl = s.get('nonlinear_info') or {}
        if nl and 'parent' in nl:
            s['nonlinear_info'] = dict(nl, parent=int(nl['parent']))
        s['interaction_info'] = [dict(i, parents=tuple(int(v) for v in i['parents']))
                                 for i in s.get('interaction_info', []) or []]
        specs[int(k)] = s
    for i in range(adj.shape[0]):           # parents in the spec must match the saved graph
        if sorted(specs[i]['parents']) != sorted(int(v) for v in np.nonzero(adj[:, i])[0]):
            raise ValueError(f'node {i}: spec parents {specs[i]["parents"]} differ from adj column')
    return rec, ds, meta, g, specs


def path_truth(dataset_dir: Path, path: list[str], n_sim: int = 100000, seed: int = 7) -> dict:
    rec, ds, meta, g, specs = load_sem(dataset_dir)
    a, m, y = (int(v.lstrip('V')) for v in path)
    if specs[a]['type'] != 'Binary':
        raise ValueError(f'treatment V{a} is {specs[a]["type"]}; only binary treatments are supported here')
    params = dict(meta['config'], p=len(specs))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = dg.calculate_ground_truth(specs, g, {'X': a, 'Y': y, 'M': [m]}, params, seed, N_sim=n_sim)
    out = dict(path=path, treatment_levels=[0, 1], n_sim=n_sim, seed=seed, y_type=specs[y]['type'],
               raw=dict(NDE=gt['NDE'], NIE=gt['NIE'], TE=gt['TE']),
               m_is_ancestor_of_y=nx.has_path(g, m, y), a_is_ancestor_of_m=nx.has_path(g, a, m))
    if specs[y]['type'] == 'Continuous':
        sd = float(pd.read_csv(dataset_dir / f'{ds}_data_complete.csv')[f'V{y}'].std(ddof=0))
        out['y_sd_complete'] = sd
        out['standardized'] = {k: v / sd for k, v in out['raw'].items()}
    else:
        out['standardized'] = dict(out['raw'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--path', action='append', required=True, help='e.g. V10,V8,V2 (repeatable)')
    ap.add_argument('--n-sim', type=int, default=100000)
    ap.add_argument('--out')
    args = ap.parse_args()
    res = [path_truth(Path(args.dataset_dir), p.split(','), args.n_sim) for p in args.path]
    for r in res:
        print(json.dumps(r))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
