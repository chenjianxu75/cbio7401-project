"""Generate the datasets recovered from the paper's descriptions (configs/datasets_paper_seed123.json).

    python make_paper_datasets.py --config <json> --variant stated|archive --out <folder>
Each dataset lands in <folder>/<name>_s123/; ground truth is skipped (Table 5 only needs the graph).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_datasets import make_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    v = cfg['variants'][args.variant]
    for d in cfg['datasets']:
        rho = v['rho'] if v['rho'] is not None else d['rho']
        make_one(d['name'], Path(args.out), cfg['seed'], p=d['p'], n=v['n'], k=d['k'], rho=rho, kappa=d['npp'], ell=d['ell'],
                 nde_range=v['nde'], nie_range=v['nie'], compute_gt=False)


if __name__ == '__main__':
    main()
