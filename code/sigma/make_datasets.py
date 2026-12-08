"""Generate the synthetic benchmark datasets with the archived SIGMA generator (patched copy: data_generate.py).

    python make_datasets.py --config ../../configs/datasets_table4.json --out ../../data/table4 [--only LowDim-L,...]
    python make_datasets.py --table2 --p 500 --seeds 1-10 --out ../../data/table2      (Table 2, no effect GT)

Each dataset lands in <out>/<name>_s<seed>/ with the generator's own files
(dataset_<id>_data.csv, _data_complete.csv, _adj.csv, _metadata.json) plus repro_dataset.json, which records the
call and the realised graph statistics.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_generate as dg  # noqa: E402


def graph_stats(out_dir: Path, dataset_id: str) -> dict:
    adj = np.loadtxt(out_dir / f'dataset_{dataset_id}_adj.csv', delimiter=',').astype(int)
    meta = json.loads((out_dir / f'dataset_{dataset_id}_metadata.json').read_text())
    p = adj.shape[0]
    types = list(meta['node_types'].values())
    return dict(p=p, n_edges=int(adj.sum()), mean_in_degree=float(adj.sum() / p),
                roles={k: meta['roles'].get(k) for k in ('X', 'Y', 'M')},
                embedded_paths=meta['mediation_info'].get('embedded_paths'),
                n_continuous=types.count('Continuous'), n_binary=types.count('Binary'),
                n_categorical=sum(t.startswith('Categorical') for t in types),
                ground_truth=meta.get('ground_truth'))


def make_one(name: str, out_root: Path, seed: int, p: int, n: int, k: float, rho: float, kappa: int, ell: int,
             nde_range, nie_range, compute_gt: bool = True, quiet: bool = True) -> dict:
    out_dir = out_root / f'{name}_s{seed}'
    marker = out_dir / 'repro_dataset.json'
    if marker.exists():
        print(f'[skip] {out_dir} exists')
        return json.loads(marker.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = io.StringIO()
    with contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext():
        dataset_id = dg.generate_synthetic_dataset(
            p=p, n=n, avg_degree=k, seed=seed, output_dir=str(out_dir),
            num_parallel_paths=kappa, max_chain_mediators=ell,
            target_nie_range=list(nie_range), target_nde_range=list(nde_range),
            prop_nonlinear=rho, compute_ground_truth=compute_gt)
    (out_dir / 'generator_stdout.log').write_text(log.getvalue(), encoding='utf-8')
    rec = dict(name=name, dataset_id=f'dataset_{dataset_id}', seed=seed,
               call=dict(p=p, n=n, avg_degree=k, prop_nonlinear=rho, num_parallel_paths=kappa,
                         max_chain_mediators=ell, target_nde_range=list(nde_range), target_nie_range=list(nie_range),
                         compute_ground_truth=compute_gt),
               seconds=round(time.time() - t0, 1), stats=graph_stats(out_dir, dataset_id))
    marker.write_text(json.dumps(rec, indent=2))
    s = rec['stats']
    print(f"[ok] {name} seed={seed}: p={s['p']} edges={s['n_edges']} in-degree={s['mean_in_degree']:.2f} "
          f"X={s['roles']['X']} Y={s['roles']['Y']} paths={s['embedded_paths']} GT={s['ground_truth']} "
          f"({rec['seconds']}s)")
    return rec


def parse_seeds(text: str) -> list[int]:
    if '-' in text:
        a, b = text.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in text.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--seeds', default='')
    ap.add_argument('--table2', action='store_true')
    ap.add_argument('--p', type=int)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    out_root = Path(args.out)
    if args.table2:
        # Table 2: n=6000, rho=0.5, parallel kappa=2, chain ell=2, 10 runs; same shared settings as Table 4
        for seed in parse_seeds(args.seeds or '1-10'):
            make_one(f'T2-p{args.p}', out_root, seed, p=args.p, n=6000, k=3, rho=0.5, kappa=2, ell=2,
                     nde_range=(0.2, 0.4), nie_range=(0.15, 0.3), compute_gt=False, quiet=not args.verbose)
        return
    cfg = json.loads(Path(args.config).read_text())
    shared = cfg['_shared']
    only = set(filter(None, args.only.split(',')))
    seeds = parse_seeds(args.seeds) if args.seeds else cfg['seeds']
    for seed in seeds:
        for d in cfg['datasets']:
            if only and d['name'] not in only:
                continue
            make_one(d['name'], out_root, seed, p=d['p'], n=shared['n'], k=shared['avg_degree'], rho=d['rho'],
                     kappa=d['kappa'], ell=d['ell'], nde_range=shared['target_nde_range'],
                     nie_range=shared['target_nie_range'], quiet=not args.verbose)


if __name__ == '__main__':
    main()
