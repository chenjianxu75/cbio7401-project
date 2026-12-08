"""Score SIGMA's learned structure (step 2 W, step 2b DAG samples) against the true DAG.

The paper does not say how SIGMA's posterior is turned into the single graph scored in Fig. 2 / Table 5. The archive's
only scoring script (evaluate_thresholds.py) thresholds |W| on a grid and keeps the threshold with the best causal
accuracy against the truth. We report three read-outs:

  fixed_tau      |W| > 0.03, step 2's own default threshold (ground-truth free)
  posterior_maj  edges present in >= 50% of the step-2b DAG samples (ground-truth free; the paper's posterior)
  oracle_tau     the archive's rule: tau in linspace(0.001, 0.1, 100) maximising causal accuracy vs the truth
                 (uses the truth, so it is an upper bound, not a deployable result)

For every read-out we give our metrics (code/common/metrics.py: a 2-cycle counts as unoriented) and, for the
thresholded W, also the archive's calculate_metrics (which counts i->j as found even when j->i is also kept).

W orientation: W[i, j] is read as i -> j, exactly as every archived downstream script reads it.

    python eval_sigma_discovery.py --dataset-dir data/table4/LowDim-L_s2025 [--n-dag 1000] [--dag-seed 42]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
sys.path.insert(0, str(HERE))
from metrics import edge_metrics, set_f1  # noqa: E402


def archive_metrics(learned_adj, gt_adj):
    """Verbatim logic of evaluate_thresholds.calculate_metrics (archive)."""
    learned_undirected = ((learned_adj + learned_adj.T) > 0).astype(int)
    gt_undirected = ((gt_adj + gt_adj.T) > 0).astype(int)
    tp_adj = np.sum((learned_undirected == 1) & (gt_undirected == 1)) // 2
    fp_adj = np.sum((learned_undirected == 1) & (gt_undirected == 0)) // 2
    fn_adj = np.sum((learned_undirected == 0) & (gt_undirected == 1)) // 2
    pa = tp_adj / (tp_adj + fp_adj) if tp_adj + fp_adj else 0
    ra = tp_adj / (tp_adj + fn_adj) if tp_adj + fn_adj else 0
    f1a = 2 * pa * ra / (pa + ra) if pa + ra else 0
    tp = np.sum((learned_adj == 1) & (gt_adj == 1))
    fp = np.sum((learned_adj == 1) & (gt_adj == 0))
    fn = np.sum((learned_adj == 0) & (gt_adj == 1))
    pd_ = tp / (tp + fp) if tp + fp else 0
    rd = tp / (tp + fn) if tp + fn else 0
    f1d = 2 * pd_ * rd / (pd_ + rd) if pd_ + rd else 0
    ca = tp / np.sum(gt_adj) if np.sum(gt_adj) else 0
    return dict(adjacency_f1=float(f1a), orientation_f1=float(f1d), causal_accuracy=float(ca))


def threshold(w, tau):
    a = (np.abs(w) > tau).astype(int)
    np.fill_diagonal(a, 0)
    return a


def sample_dags(w, n_samples, seed):
    """Same procedure as sg_rma_step2b_graph_sampling.sample_dags_from_weighted_matrix (archive), vectorised
    acyclicity check aside: sigmoid(|W|), keep the 3 largest per row, Bernoulli draws, reject cycles."""
    import networkx as nx
    from scipy.special import expit as sigmoid
    np.random.seed(seed)
    w_abs = np.abs(w)
    np.fill_diagonal(w_abs, 0)
    probs_full = sigmoid(w_abs)
    probs = np.zeros_like(probs_full)
    for i in range(probs_full.shape[0]):
        top = np.argsort(probs_full[i, :])[-3:]
        probs[i, top] = probs_full[i, top]
    dags, attempts, max_attempts = [], 0, n_samples * 100
    while len(dags) < n_samples and attempts < max_attempts:
        attempts += 1
        a = np.random.binomial(1, probs)
        np.fill_diagonal(a, 0)
        if nx.is_directed_acyclic_graph(nx.DiGraph(a)):
            dags.append(a)
    return dags, attempts


def xy_paths(adj, x, y, max_len=10, cap=200000):
    """All simple directed paths x -> ... -> y with >= 3 nodes and <= max_len edges (step 3's rule, X -> Y only)."""
    import networkx as nx
    g = nx.DiGraph(adj)
    out = set()
    if x not in g or y not in g or not nx.has_path(g, x, y):
        return out, False
    for p in nx.all_simple_paths(g, x, y, cutoff=max_len):
        if len(p) >= 3:
            out.add(tuple(int(v) for v in p))
            if len(out) >= cap:
                return out, True
    return out, False


def path_scores(truth, x, y, graph=None, dags=None, taus=(0.15, 0.05)):
    """Path F1 against the true X -> Y mediation paths, for one graph or for PSS over posterior DAG samples."""
    from collections import Counter
    true_paths, capped = xy_paths(truth, x, y)
    res = dict(n_true_paths=len(true_paths), true_paths_capped=capped)
    if graph is not None:
        pred, pcap = xy_paths(graph, x, y)
        res.update(graph=set_f1(true_paths, pred), graph_capped=pcap)
    if dags:
        cnt = Counter()
        for a in dags:
            cnt.update(xy_paths(a, x, y)[0])
        for tau in taus:
            pred = {p for p, c in cnt.items() if c / len(dags) >= tau}
            res[f'pss_tau{tau}'] = set_f1(true_paths, pred)
        res['pss_max'] = max(cnt.values()) / len(dags) if cnt else 0.0
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--step2-dir', default='step2_structure_results')
    ap.add_argument('--n-dag', type=int, default=1000)
    ap.add_argument('--dag-seed', type=int, default=42)
    ap.add_argument('--out', default='sigma_discovery_eval.json')
    ap.add_argument('--paths', action='store_true', help='also compute Path F1 for the designated X -> Y (Table 2)')
    args = ap.parse_args()

    d = Path(args.dataset_dir)
    rec = json.loads((d / 'repro_dataset.json').read_text())
    ds = rec['dataset_id']
    truth = np.loadtxt(d / f'{ds}_adj.csv', delimiter=',').astype(int)
    w = pd.read_csv(d / args.step2_dir / f'{ds}_adj_weighted.csv', index_col=0).to_numpy(dtype=float)
    res = dict(dataset=rec['name'], dataset_id=ds, p=int(truth.shape[0]), n_true_edges=int(truth.sum()),
               w_abs_max=float(np.abs(w).max()), w_abs_quantiles={q: float(np.quantile(np.abs(w), q))
                                                                  for q in (0.5, 0.9, 0.99)})
    x, y = rec['stats']['roles']['X'], rec['stats']['roles']['Y']

    a = threshold(w, 0.03)
    res['fixed_tau'] = dict(tau=0.03, ours=edge_metrics(truth, a), archive=archive_metrics(a, truth))
    if args.paths:
        res['fixed_tau']['paths'] = path_scores(truth, x, y, graph=a)

    t0 = time.time()
    dags, attempts = sample_dags(w, args.n_dag, args.dag_seed)
    if dags:
        freq = np.mean(np.stack(dags), axis=0)
        maj = (freq >= 0.5).astype(int)
        res['posterior_maj'] = dict(n_dags=len(dags), attempts=attempts, seconds=round(time.time() - t0, 1),
                                    ours=edge_metrics(truth, maj), archive=archive_metrics(maj, truth))
        if args.paths:
            res['posterior_maj']['paths'] = path_scores(truth, x, y, graph=maj, dags=dags)
    else:
        res['posterior_maj'] = dict(n_dags=0, attempts=attempts, note='no acyclic sample')

    grid = np.linspace(0.001, 0.1, 100)
    scores = [archive_metrics(threshold(w, t), truth)['causal_accuracy'] for t in grid]
    best = float(grid[int(np.argmax(scores))])
    a = threshold(w, best)
    res['oracle_tau'] = dict(tau=best, ours=edge_metrics(truth, a), archive=archive_metrics(a, truth))
    if args.paths:
        res['oracle_tau']['paths'] = path_scores(truth, x, y, graph=a)
    # diagnostic: the Flow-SEM uses W[i, j] for "x_j feeds node i", i.e. j -> i; every archived script reads i -> j
    a = threshold(w.T, 0.03)
    res['transposed_fixed_tau'] = dict(tau=0.03, ours=edge_metrics(truth, a))

    (d / args.out).write_text(json.dumps(res, indent=2))
    for k in ('fixed_tau', 'posterior_maj', 'oracle_tau'):
        if 'ours' in res[k]:
            o, ar = res[k]['ours'], res[k]['archive']
            extra = ''
            ps = res[k].get('paths')
            if ps:
                extra = f" | truePaths={ps['n_true_paths']} graphPathF1={ps['graph']['f1']:.4f}"
                if 'pss_tau0.15' in ps:
                    extra += f" pssF1@.15={ps['pss_tau0.15']['f1']:.4f} pssF1@.05={ps['pss_tau0.05']['f1']:.4f}"
            print(f"{rec['name']:9s} {k:13s} adjF1={o['adjacency_f1']:.4f} oriF1={o['orientation_f1']:.4f} "
                  f"CA={o['causal_accuracy']:.4f} | archive adj={ar['adjacency_f1']:.4f} ori={ar['orientation_f1']:.4f} "
                  f"CA={ar['causal_accuracy']:.4f} | edges={o['n_pred_edges']}{extra}")


if __name__ == '__main__':
    main()
