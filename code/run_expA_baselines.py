"""Experiment A (paper Fig. 2 / Table 5), baseline side: PC, NOTEARS, ICA-LiNGAM (CPU pool) and GraN-DAG (GPU,
one at a time) on the same imputed table SIGMA's Flow-SEM reads (<dataset>_data_imputed_vae.csv).

    .venv/Scripts/python.exe code/run_expA_baselines.py --root data/table4 [--methods pc,notears,icalingam,grandag]
        [--workers 6] [--threads 4] [--wait]

Results: <dataset dir>/baselines/<method>/{pred_adj.csv, result.json, run.log}. Existing results are kept.
--wait polls until step 1 has written the imputed table of every dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'code' / 'baselines' / 'run_discovery_baseline.py'
CPU_METHODS = ('pc', 'notears', 'icalingam')
GPU_METHODS = ('grandag',)


def job(d: Path, method: str, threads: int, python: str):
    rec = json.loads((d / 'repro_dataset.json').read_text())
    ds = rec['dataset_id']
    out = d / 'baselines' / method
    if (out / 'result.json').exists():
        return f'[skip] {d.name} {method}'
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), TQDM_DISABLE='1', PYTHONIOENCODING='utf-8')
    cmd = [python, str(RUNNER), '--method', method, '--data', str(d / f'{ds}_data_imputed_vae.csv'),
           '--truth', str(d / f'{ds}_adj.csv'), '--out', str(out), '--seed', '0']
    t0 = time.time()
    with open(out / 'run.log', 'w', encoding='utf-8', errors='replace') as fh:
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    tail = (out / 'run.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()[-1:]
    return f'[{"done" if rc == 0 else "FAIL"}] {d.name} {method} rc={rc} {time.time() - t0:.0f}s {tail}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'data' / 'table4'))
    ap.add_argument('--methods', default='pc,notears,icalingam,grandag')
    ap.add_argument('--only', default='')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--wait', action='store_true')
    args = ap.parse_args()
    methods = [m for m in args.methods.split(',') if m]
    only = set(filter(None, args.only.split(',')))
    dirs = sorted(p for p in Path(args.root).iterdir() if (p / 'repro_dataset.json').is_file()
                  and (not only or p.name in only))
    dirs.sort(key=lambda p: json.loads((p / 'repro_dataset.json').read_text())['stats']['p'])

    def ready(d):
        ds = json.loads((d / 'repro_dataset.json').read_text())['dataset_id']
        return (d / f'{ds}_data_imputed_vae.csv').exists()

    pending = list(dirs)
    python = sys.executable
    with ThreadPoolExecutor(args.workers) as cpu_pool, ThreadPoolExecutor(1) as gpu_pool:
        futures = []
        while pending:
            for d in [d for d in pending if ready(d)]:
                pending.remove(d)
                for m in methods:
                    pool = gpu_pool if m in GPU_METHODS else cpu_pool
                    fut = pool.submit(job, d, m, args.threads, python)
                    fut.add_done_callback(lambda f: print(f.result() if not f.exception() else f.exception(),
                                                          flush=True))
                    futures.append(fut)
            if pending and not args.wait:
                print('[not ready, skipped]', [d.name for d in pending], flush=True)
                break
            if pending:
                time.sleep(60)
        for f in futures:
            f.result()
    print('[all baseline jobs finished]', flush=True)


if __name__ == '__main__':
    main()
