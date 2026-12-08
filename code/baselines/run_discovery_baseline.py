"""Run one causal-discovery baseline (PC, NOTEARS, ICA-LiNGAM, GraN-DAG) on one dataset and score it.

The paper (Fig. 2 / Table 5) compares SIGMA with PC [Kalisch & Buehlmann 2007], linear NOTEARS [Zheng et al. 2018],
ICA-LiNGAM [Shimizu et al. 2006], GraN-DAG [Lachapelle et al. 2020] and DECI [Geffner et al. 2022] but gives no
baseline settings. We use each library's published defaults (listed in PARAMS) and record them in the output.
DECI runs on a cluster with causica (see run_deci.py).

Input matrix: every method sees the same table that SIGMA's structure step sees (``--data``; by default the imputed
table written by SIGMA step 1), all columns as numbers, each column z-scored. Categorical codes are used as numbers,
as SIGMA's Flow-SEM does.

    python run_discovery_baseline.py --method pc --data <csv> --truth <adj.csv> --out <dir> [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
sys.path.insert(0, str(HERE))
from metrics import edge_metrics  # noqa: E402

PARAMS = {
    'pc': dict(library='causal-learn', indep_test='fisherz', alpha=0.05, stable=True, uc_rule=0, uc_priority=2),
    'notears': dict(library='xunzheng/notears linear.py (vendored)', lambda1=0.1, loss_type='l2', max_iter=100,
                    h_tol=1e-8, rho_max=1e16, w_threshold=0.3),
    'icalingam': dict(library='lingam', model='ICALiNGAM', max_iter=1000),
    'grandag': dict(library='gcastle', model='GraNDAG', hidden_num=2, hidden_dim=10, iterations=100000,
                    lr=0.001, batch_size=64, model_name='NonLinGaussANM', nonlinear='leaky-relu',
                    optimizer='rmsprop', h_threshold=1e-8, mu_init=0.001, lambda_init=0.0, edge_clamp_range=1e-4,
                    norm_prod='paths', square_prod=False, jac_thresh=True, use_pns=False),
}


def load_matrix(path: str) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(path)
    if df.isnull().values.any():
        raise ValueError(f'{path} has missing values; pass an imputed or complete table')
    x = df.to_numpy(dtype=float)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - x.mean(axis=0)) / sd, list(df.columns)


def run_pc(x, seed, prm):
    from causallearn.search.ConstraintBased.PC import pc
    cg = pc(x, alpha=prm['alpha'], indep_test=prm['indep_test'], stable=prm['stable'], uc_rule=prm['uc_rule'],
            uc_priority=prm['uc_priority'], show_progress=False)
    g = cg.G.graph  # causal-learn: G[j,i]=1 and G[i,j]=-1  <=>  i -> j ; both -1 <=> undirected
    p = g.shape[0]
    a = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            if g[i, j] == -1 and g[j, i] == 1:
                a[i, j] = 1
            elif g[i, j] == -1 and g[j, i] == -1:
                a[i, j] = a[j, i] = 1           # undirected
            elif g[i, j] == 1 and g[j, i] == 1:
                a[i, j] = a[j, i] = 1           # bidirected (not expected from PC); keep as unoriented
    return a, None


def run_notears(x, seed, prm):
    from notears_linear import notears_linear
    w = notears_linear(x, lambda1=prm['lambda1'], loss_type=prm['loss_type'], max_iter=prm['max_iter'],
                       h_tol=prm['h_tol'], rho_max=prm['rho_max'], w_threshold=prm['w_threshold'])
    return (np.abs(w) > 0).astype(int), w


def run_icalingam(x, seed, prm):
    import lingam
    m = lingam.ICALiNGAM(random_state=seed, max_iter=prm['max_iter'])
    m.fit(x)
    b = m.adjacency_matrix_            # lingam: x_i = sum_j B[i, j] x_j, i.e. B[i, j] != 0 means j -> i
    w = b.T
    return (np.abs(w) > 0).astype(int), w


def run_grandag(x, seed, prm):
    import torch
    from castle.algorithms import GraNDAG
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = 'gpu' if torch.cuda.is_available() else 'cpu'
    kw = {k: v for k, v in prm.items() if k not in ('library', 'model')}
    m = GraNDAG(input_dim=x.shape[1], device_type=device, random_seed=seed, **kw)
    m.learn(x)
    return np.asarray(m.causal_matrix).astype(int), None


RUNNERS = dict(pc=run_pc, notears=run_notears, icalingam=run_icalingam, grandag=run_grandag)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', required=True, choices=sorted(RUNNERS))
    ap.add_argument('--data', required=True)
    ap.add_argument('--truth', required=True, help='p x p 0/1 csv without header, A[i,j]=1 means i -> j')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--grandag-iterations', type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prm = dict(PARAMS[args.method])
    if args.method == 'grandag' and args.grandag_iterations:
        prm['iterations'] = args.grandag_iterations
    os.environ.setdefault('TQDM_DISABLE', '1')

    x, cols = load_matrix(args.data)
    truth = pd.read_csv(args.truth, header=None).to_numpy(dtype=int)
    if truth.shape != (x.shape[1], x.shape[1]):
        raise ValueError(f'truth shape {truth.shape} does not match data with {x.shape[1]} columns')

    t0 = time.time()
    pred, weights = RUNNERS[args.method](x, args.seed, prm)
    runtime = time.time() - t0
    np.fill_diagonal(pred, 0)
    pd.DataFrame(pred, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    if weights is not None:
        pd.DataFrame(weights, index=cols, columns=cols).to_csv(out / 'pred_weights.csv')
    res = dict(method=args.method, data=str(Path(args.data).resolve()), truth=str(Path(args.truth).resolve()),
               seed=args.seed, n=int(x.shape[0]), p=int(x.shape[1]), runtime_sec=runtime, params=prm,
               python=sys.version.split()[0], platform=platform.platform(),
               metrics=edge_metrics(truth, pred))
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    m = res['metrics']
    print(f"{args.method}: adjF1={m['adjacency_f1']:.4f} oriF1={m['orientation_f1']:.4f} "
          f"causalAcc={m['causal_accuracy']:.4f} runtime={runtime:.1f}s")


if __name__ == '__main__':
    main()
