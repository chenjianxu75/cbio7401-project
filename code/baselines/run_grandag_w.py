"""GraN-DAG (gcastle 1.0.3) that also saves its weighted adjacency, for read-outs at other thresholds (2026-11-25).

Same settings as run_discovery_baseline.py (PARAMS['grandag'], library defaults) and the same z-scored input, with the seed, the
input table and the number of iterations as arguments. gcastle's final step (_to_dag) thresholds the averaged Jacobian A at the
smallest value that leaves a DAG; this subclass keeps A (masked by the edges still allowed after training) as pred_weights.csv,
with A[i, j] for i -> j like pred_adj.csv. The graph gcastle returns is unchanged.

    python run_grandag_w.py --data <csv> --truth <adj.csv> --out <dir> [--seed 0] [--iterations 100000] [--threads 4]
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
from run_discovery_baseline import PARAMS, load_matrix  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iterations', type=int, default=None)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = str(args.threads)
    os.environ.setdefault('TQDM_DISABLE', '1')
    import torch
    from castle.algorithms import GraNDAG
    from castle.algorithms.gradient.gran_dag.torch.base import compute_jacobian_avg
    torch.set_num_threads(args.threads)

    class GraNDAGW(GraNDAG):
        def _to_dag(self, train_data):
            self.model.eval()
            a = (compute_jacobian_avg(self.model, train_data, train_data.n_samples).t() if self.jac_thresh
                 else self.model.get_w_adj())
            self.weights_ = a.detach().cpu().numpy() * self.model.adjacency.detach().cpu().numpy()
            return super()._to_dag(train_data)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prm = dict(PARAMS['grandag'])
    if args.iterations:
        prm['iterations'] = args.iterations
    x, cols = load_matrix(args.data)
    truth = pd.read_csv(args.truth, header=None).to_numpy(dtype=int)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    kw = {k: v for k, v in prm.items() if k not in ('library', 'model')}
    m = GraNDAGW(input_dim=x.shape[1], device_type='cpu', random_seed=args.seed, **kw)
    t0 = time.time()
    m.learn(x)
    runtime = time.time() - t0
    pred = np.asarray(m.causal_matrix).astype(int)
    np.fill_diagonal(pred, 0)
    w = np.asarray(m.weights_, dtype=float)
    np.fill_diagonal(w, 0)
    pd.DataFrame(pred, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    pd.DataFrame(w, index=cols, columns=cols).to_csv(out / 'pred_weights.csv')
    res = dict(method='grandag', data=str(Path(args.data).resolve()), truth=str(Path(args.truth).resolve()), seed=args.seed,
               n=int(x.shape[0]), p=int(x.shape[1]), runtime_sec=runtime, params=prm, threads=args.threads,
               python=sys.version.split()[0], platform=platform.platform(), metrics=edge_metrics(truth, pred))
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    mm = res['metrics']
    print(f"grandag: adjF1={mm['adjacency_f1']:.4f} oriF1={mm['orientation_f1']:.4f} causalAcc={mm['causal_accuracy']:.4f} "
          f"runtime={runtime:.1f}s")


if __name__ == '__main__':
    main()
