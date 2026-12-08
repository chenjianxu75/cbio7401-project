"""Graph-recovery metrics used in the reproduction (paper Fig. 2 / Table 5 and Table 2).

Conventions
-----------
* A graph is a (p, p) 0/1 matrix ``A`` with ``A[i, j] = 1`` meaning the edge i -> j.
* A predicted *undirected* edge (e.g. from a PC CPDAG) is encoded as ``A[i, j] = A[j, i] = 1``.
* The ground truth is always a DAG.

Definitions (the paper cites Glymour et al. 2019 for adjacency F1, Tu et al. 2019 for orientation F1 and
Claassen & Heskes 2012 for causal accuracy, the same trio DECI (Geffner et al. 2022) reports):
* adjacency F1   -- precision / recall of the skeleton (unordered pairs {i, j}).
* orientation F1 -- a true edge i -> j is recovered iff the prediction has i -> j and not j -> i.
                    precision = correctly oriented / predicted edges (an undirected edge counts as one predicted
                    edge with no orientation credit); recall = correctly oriented / true edges.
* causal accuracy -- (correctly oriented true edges + 0.5 * true edges predicted as undirected) / true edges,
                    i.e. orientation recall where an undirected edge is half correct.
"""
from __future__ import annotations

import numpy as np


def _f1(tp: float, n_pred: float, n_true: float) -> tuple[float, float, float]:
    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_true if n_true > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def _as_binary(a) -> np.ndarray:
    a = np.asarray(a)
    b = (np.abs(a) > 0).astype(np.int8)
    np.fill_diagonal(b, 0)
    return b


def skeleton_pairs(a: np.ndarray) -> set[tuple[int, int]]:
    a = _as_binary(a)
    s = np.triu(a | a.T, 1)
    return set(zip(*np.nonzero(s)))


def edge_metrics(true_dag, pred) -> dict:
    """Adjacency / orientation F1 and causal accuracy of ``pred`` against the DAG ``true_dag``."""
    t = _as_binary(true_dag)
    q = _as_binary(pred)
    if np.any(t & t.T):
        raise ValueError('ground truth must be a DAG (found a 2-cycle)')

    true_skel = skeleton_pairs(t)
    pred_skel = skeleton_pairs(q)
    adj_p, adj_r, adj_f1 = _f1(len(true_skel & pred_skel), len(pred_skel), len(true_skel))

    directed_pred = q & (1 - q.T)          # edges predicted with exactly one direction
    undirected_pred = q & q.T              # both directions = undirected (counted once per pair)
    true_edges = list(zip(*np.nonzero(t)))
    n_true = len(true_edges)
    correct = sum(int(directed_pred[i, j]) for i, j in true_edges)
    half = sum(int(undirected_pred[i, j]) for i, j in true_edges)
    n_pred_edges = len(pred_skel)
    ori_p, ori_r, ori_f1 = _f1(correct, n_pred_edges, n_true)
    causal_acc = (correct + 0.5 * half) / n_true if n_true else 0.0

    shd = _shd(t, q)
    return dict(adjacency_precision=adj_p, adjacency_recall=adj_r, adjacency_f1=adj_f1,
                orientation_precision=ori_p, orientation_recall=ori_r, orientation_f1=ori_f1,
                causal_accuracy=causal_acc, shd=shd, n_true_edges=n_true, n_pred_edges=n_pred_edges,
                n_pred_undirected=int(np.triu(undirected_pred, 1).sum()))


def _shd(t: np.ndarray, q: np.ndarray) -> int:
    """Structural Hamming distance: missing + extra skeleton pairs + wrongly oriented shared pairs."""
    ts, qs = skeleton_pairs(t), skeleton_pairs(q)
    shd = len(ts ^ qs)
    for i, j in ts & qs:
        if (t[i, j], t[j, i]) != (q[i, j], q[j, i]):
            shd += 1
    return shd


def set_f1(true_items, pred_items) -> dict:
    """Precision / recall / F1 between two sets (used for path-level F1)."""
    ts, ps = set(true_items), set(pred_items)
    p, r, f1 = _f1(len(ts & ps), len(ps), len(ts))
    return dict(precision=p, recall=r, f1=f1, n_true=len(ts), n_pred=len(ps), n_tp=len(ts & ps))


if __name__ == '__main__':  # tiny self-check
    T = np.zeros((4, 4), int); T[0, 1] = T[1, 2] = T[2, 3] = 1
    P = np.zeros((4, 4), int); P[0, 1] = 1; P[2, 1] = 1; P[2, 3] = P[3, 2] = 1; P[0, 3] = 1
    m = edge_metrics(T, P)
    assert abs(m['adjacency_f1'] - 2 * 0.75 / 1.75) < 1e-12, m   # skeleton: precision 3/4, recall 3/3
    assert abs(m['orientation_f1'] - 2 * (1 / 4) * (1 / 3) / (1 / 4 + 1 / 3)) < 1e-12, m
    assert abs(m['causal_accuracy'] - (1 + 0.5) / 3) < 1e-12, m
    print('metrics self-check ok', m)
