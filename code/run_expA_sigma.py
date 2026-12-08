"""Experiment A (paper Fig. 2 / Table 5), SIGMA side: step 1 (VAE imputation), step 2 (Flow-SEM, paper settings)
and the discovery read-outs (eval_sigma_discovery.py) for every dataset directory under --root.

    py -3.9 code/run_expA_sigma.py --root data/table4 [--only LowDim-L_s2025,...] [--seed 0]

Skips any stage whose output already exists, so it can be re-run after an interruption. Logs go next to the data
(step1.log, step2.log, eval.log).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIGMA = ROOT / 'code' / 'sigma'


def run(cmd, cwd, env, log):
    t0 = time.time()
    with open(log, 'w', encoding='utf-8', errors='replace') as fh:
        rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'data' / 'table4'))
    ap.add_argument('--only', default='')
    ap.add_argument('--seed', default='0')
    args = ap.parse_args()
    only = set(filter(None, args.only.split(',')))
    dirs = sorted(p for p in Path(args.root).iterdir() if (p / 'repro_dataset.json').is_file())
    # cheap datasets first
    dirs.sort(key=lambda p: json.loads((p / 'repro_dataset.json').read_text())['stats']['p'])
    for d in dirs:
        if only and d.name not in only:
            continue
        rec = json.loads((d / 'repro_dataset.json').read_text())
        ds = rec['dataset_id']
        env = dict(os.environ, SIGMA_DATA_DIR='.', SIGMA_DATASET_NAME=ds, SIGMA_SEED=args.seed,
                   PYTHONIOENCODING='utf-8', TQDM_MININTERVAL='30')
        timing = {}
        imputed = d / f'{ds}_data_imputed_vae.csv'
        if not imputed.exists():
            rc, sec = run([sys.executable, str(SIGMA / 'sg_rma_step1_imputation_vae.py')], d, env, d / 'step1.log')
            timing['step1'] = round(sec, 1)
            timing['step1_loss_impl'] = 'fast' if os.environ.get('SIGMA_STEP1_FAST_LOSS') == '1' else 'archived_loop'
            if rc != 0:
                print(f'[FAIL] {d.name} step1 rc={rc}', flush=True)
                continue
        if imputed.exists() and pd.read_csv(imputed).isnull().values.any():
            # archived step 1 left NaNs (VAE overflow on unstandardized heavy-tailed data): rerun with the fallback
            (d / 'step1.log').replace(d / 'step1_archived_nan.log')
            imputed.replace(d / f'{ds}_data_imputed_vae_archived_nan.csv')
            for stale in (d / 'step2_structure_results' / f'{ds}_adj_weighted.csv',):
                if stale.exists():
                    stale.replace(stale.with_name(stale.stem + '_from_nan_input.csv'))
            env_fix = dict(env, SIGMA_STEP1_STANDARDIZE_FIX='1')
            rc, sec = run([sys.executable, str(SIGMA / 'sg_rma_step1_imputation_vae.py')], d, env_fix, d / 'step1.log')
            timing['step1_fallback_standardize'] = round(sec, 1)
            (d / 'STEP1_FALLBACK_USED').write_text('archived step 1 produced NaN; rerun with SIGMA_STEP1_STANDARDIZE_FIX=1\n')
            print(f'[fallback] {d.name} step1 rerun with standardization fix rc={rc}', flush=True)
            if rc != 0 or pd.read_csv(imputed).isnull().values.any():
                print(f'[FAIL] {d.name} step1 fallback still NaN', flush=True)
                continue
        if not (d / 'step2_structure_results' / f'{ds}_adj_weighted.csv').exists():
            rc, sec = run([sys.executable, str(SIGMA / 'sg_rma_step2_structure_discovery.py')], d, env, d / 'step2.log')
            timing['step2'] = round(sec, 1)
            if rc != 0:
                print(f'[FAIL] {d.name} step2 rc={rc}', flush=True)
                continue
        rc, sec = run([sys.executable, str(SIGMA / 'eval_sigma_discovery.py'), '--dataset-dir', str(d)], ROOT, env,
                      d / 'eval.log')
        timing['eval'] = round(sec, 1)
        tf = d / 'sigma_timing.json'
        old = json.loads(tf.read_text()) if tf.exists() else {}
        old.update(timing)
        tf.write_text(json.dumps(old, indent=2))
        tail = (d / 'eval.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()[-3:]
        print(f'[done] {d.name} {timing}', *tail, sep='\n  ', flush=True)


if __name__ == '__main__':
    main()
