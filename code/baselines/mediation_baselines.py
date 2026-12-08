"""Table 1 baselines: DeepMed-style debiased mediation estimates with four nuisance learners (DNN, Lasso, RF, GBM).

DeepMed (Xu, Liu & Liu, NeurIPS 2022) estimates the natural direct / indirect effects of a binary treatment D with the
efficient influence function of Tchetgen Tchetgen & Shpitser (2012), written as in Farbmacher et al. (2022), with
cross-fitted nuisance functions; its software lets the nuisances be fitted by DNN, GBM, RF or Lasso, which matches the
four baseline columns of the paper's Table 1. The archived table2.py that produced those columns instead fits plug-in
regressions without covariates and draws its standard errors at random; we implement the estimator properly.

For theta(d, d') = E[Y(d, M(d'))] with p_d(.) = P(D = d | .):
  theta(d, d):  I(D=d)/p_d(X) * (Y - mu_d(X)) + mu_d(X)                                (AIPW)
  theta(d, d'): I(D=d) * p_d'(M,X) / (p_d(M,X) p_d'(X)) * (Y - mu(d,M,X))
                + I(D=d')/p_d'(X) * (mu(d,M,X) - omega(d,d',X)) + omega(d,d',X)
  mu(d,m,x) = E[Y | D=d, M=m, X=x],  omega(d,d',x) = E[mu(d,M,x) | D=d', X=x],  mu_d(x) = E[Y | D=d, X=x].
  NDE = theta(1,0) - theta(0,0),  NIE = theta(1,1) - theta(1,0),  TE = theta(1,1) - theta(0,0).
SE = SD(score difference) / sqrt(n); 95% CI = estimate +- 1.96 SE. Propensities are clipped to [0.01, 0.99].
K = 5 cross-fitting folds (as SIGMA's step 4).

Covariates X: 'oracle' = true parents of D, M, Y that are not D, M, Y and not descendants of D (a valid adjustment set,
given to the baselines as "pre-specified" knowledge); 'none' = no covariates (as the archived table2.py).

    python mediation_baselines.py --dataset-dir data/table4/LowDim-L_s2025 --path V10,V8,V2 [--covariates oracle]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
CLIP = (0.01, 0.99)


def learners(name: str, seed: int):
    """(regressor, classifier) for one nuisance family."""
    if name == 'DeepMed':
        kw = dict(hidden_layer_sizes=(64, 64), alpha=1e-3, learning_rate_init=1e-3, max_iter=300,
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=seed)
        return (make_pipeline(StandardScaler(), MLPRegressor(**kw)),
                make_pipeline(StandardScaler(), MLPClassifier(**kw)))
    if name == 'Lasso':
        return (make_pipeline(StandardScaler(), LassoCV(cv=3, n_alphas=30, random_state=seed)),
                make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=3, penalty='l1', solver='saga',
                                                                     max_iter=2000, random_state=seed)))
    if name == 'RF':
        kw = dict(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        return RandomForestRegressor(**kw), RandomForestClassifier(**kw)
    if name == 'GBM':
        kw = dict(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=seed)
        return HistGradientBoostingRegressor(**kw), HistGradientBoostingClassifier(**kw)
    raise ValueError(name)


def _fit_reg(reg, x, y):
    m = clone(reg)
    if x.shape[1] == 0:
        return ('const', float(np.mean(y)))
    m.fit(x, y)
    return ('model', m)


def _pred_reg(f, x):
    return np.full(len(x), f[1]) if f[0] == 'const' else f[1].predict(x)


def _fit_clf(clf, x, d):
    m = clone(clf)
    if x.shape[1] == 0 or len(np.unique(d)) < 2:
        return ('const', float(np.mean(d)))
    m.fit(x, d)
    return ('model', m)


def _pred_clf(f, x):
    return np.full(len(x), f[1]) if f[0] == 'const' else f[1].predict_proba(x)[:, 1]


def dml_mediation(y, d, m, x, learner: str, seed: int = 0, k: int = 5, y_binary: bool = False) -> dict:
    n = len(y)
    reg, clf = learners(learner, seed)
    m = m.reshape(n, -1)
    scores = {key: np.zeros(n) for key in ('11', '00', '10')}
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(y):
        xtr, xte, mtr, mte, dtr, dte, ytr, yte = x[tr], x[te], m[tr], m[te], d[tr], d[te], y[tr], y[te]
        pd_x = np.clip(_pred_clf(_fit_clf(clf, xtr, dtr), xte), *CLIP)                       # P(D=1|X)
        mx_tr, mx_te = np.hstack([mtr, xtr]), np.hstack([mte, xte])
        pd_mx = np.clip(_pred_clf(_fit_clf(clf, mx_tr, dtr), mx_te), *CLIP)                   # P(D=1|M,X)
        # mu(d, M, X): outcome model with D as an input
        dmx_tr = np.hstack([dtr[:, None], mtr, xtr])
        if y_binary:
            fy = _fit_clf(clf, dmx_tr, ytr)
            mu = lambda dd, mm, xx: _pred_clf(fy, np.hstack([np.full((len(mm), 1), dd), mm, xx]))  # noqa: E731
        else:
            fy = _fit_reg(reg, dmx_tr, ytr)
            mu = lambda dd, mm, xx: _pred_reg(fy, np.hstack([np.full((len(mm), 1), dd), mm, xx]))  # noqa: E731
        for dd in (0, 1):                                   # AIPW for theta(d, d): mu_d(X) = E[Y | D=d, X]
            sel = dtr == dd
            f = (_fit_clf if y_binary else _fit_reg)(clf if y_binary else reg, xtr[sel], ytr[sel])
            mu_dx = (_pred_clf if y_binary else _pred_reg)(f, xte)
            p = pd_x if dd == 1 else 1 - pd_x
            scores[f'{dd}{dd}'] = _set(scores[f'{dd}{dd}'], te, (dte == dd) / p * (yte - mu_dx) + mu_dx)
        # theta(1, 0) = E[Y(1, M(0))]
        mu1_tr = mu(1, mtr, xtr)
        sel0 = dtr == 0
        f_om = _fit_reg(reg, xtr[sel0], mu1_tr[sel0])        # omega(1,0,X) = E[mu(1,M,X) | D=0, X]
        omega = _pred_reg(f_om, xte)
        mu1_te = mu(1, mte, xte)
        p1_x, p0_x, p1_mx, p0_mx = pd_x, 1 - pd_x, pd_mx, 1 - pd_mx
        s10 = (dte == 1) * p0_mx / (p1_mx * p0_x) * (yte - mu1_te) + (dte == 0) / p0_x * (mu1_te - omega) + omega
        scores['10'] = _set(scores['10'], te, s10)
    th = {key: float(np.mean(v)) for key, v in scores.items()}
    out = {}
    for name, (a, b) in dict(NDE=('10', '00'), NIE=('11', '10'), TE=('11', '00')).items():
        diff = scores[a] - scores[b]
        est = float(np.mean(diff))
        se = float(np.std(diff, ddof=1) / np.sqrt(n))
        out[name] = dict(estimate=est, se=se, ci_lower=est - 1.96 * se, ci_upper=est + 1.96 * se)
    out['theta'] = th
    return out


def _set(arr, idx, vals):
    arr = arr.copy()
    arr[idx] = vals
    return arr


def adjustment_set(adj: np.ndarray, a: int, mm: int, y: int) -> list[int]:
    g = nx.DiGraph(adj)
    desc = nx.descendants(g, a)
    cand = set(np.nonzero(adj[:, a])[0]) | set(np.nonzero(adj[:, mm])[0]) | set(np.nonzero(adj[:, y])[0])
    return sorted(int(v) for v in cand - {a, mm, y} - desc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--path', action='append', required=True)
    ap.add_argument('--covariates', choices=('oracle', 'none'), default='oracle')
    ap.add_argument('--learners', default='DeepMed,Lasso,RF,GBM')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--input', default='imputed', choices=('imputed', 'complete'))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    d = Path(args.dataset_dir)
    rec = json.loads((d / 'repro_dataset.json').read_text())
    ds = rec['dataset_id']
    df = pd.read_csv(d / f'{ds}_data_{"imputed_vae" if args.input == "imputed" else "complete"}.csv')
    adj = np.loadtxt(d / f'{ds}_adj.csv', delimiter=',').astype(int)
    types = json.loads((d / f'{ds}_metadata.json').read_text())['node_types']
    results = []
    for path in args.path:
        a, mm, yy = (int(v.lstrip('V')) for v in path.split(','))
        covs = adjustment_set(adj, a, mm, yy) if args.covariates == 'oracle' else []
        y = df[f'V{yy}'].to_numpy(float)
        dvec = df[f'V{a}'].to_numpy(float)
        if not set(np.unique(dvec)) <= {0.0, 1.0}:
            raise ValueError(f'treatment V{a} is not binary in the {args.input} table')
        y_bin = types[str(yy)] == 'Binary' and set(np.unique(y)) <= {0.0, 1.0}
        for lr in args.learners.split(','):
            t0 = time.time()
            r = dml_mediation(y, dvec.astype(int), df[f'V{mm}'].to_numpy(float),
                              df[[f'V{c}' for c in covs]].to_numpy(float) if covs else np.zeros((len(df), 0)),
                              lr, seed=args.seed, y_binary=y_bin)
            results.append(dict(path=path.split(','), learner=lr, covariates=args.covariates,
                                covariate_columns=[f'V{c}' for c in covs], input=args.input, seed=args.seed,
                                y_binary=bool(y_bin), seconds=round(time.time() - t0, 1), **r))
            print(f"{path:12s} {lr:8s} NDE={r['NDE']['estimate']:+.4f}({r['NDE']['se']:.4f}) "
                  f"NIE={r['NIE']['estimate']:+.4f}({r['NIE']['se']:.4f}) TE={r['TE']['estimate']:+.4f}"
                  f"({r['TE']['se']:.4f}) covs={covs} {time.time() - t0:.0f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
