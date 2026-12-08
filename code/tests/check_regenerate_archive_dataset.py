"""The archived generator, called with the archived dataset's config, must regenerate that dataset exactly.

    py -3.9 code/tests/check_regenerate_archive_dataset.py [--archive <folder>]
Works in a temporary folder and reads the archive only. Passed on 2026-10-31 (graph, data, roles and stored truth equal).
"""
import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = r'C:\Users\17811\Desktop\NIPS\NIPS_BMA_EIF_3NODE (2) (1)\NIPS_BMA_EIF_3NODE\synthetic_data_output_revised'
ARCHIVED = 'dataset_p20_n1000_k2_par1_chn1_seed123'
FRESH = 'dataset_p20_n10000_k2_par1_chn1_seed123'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', default=DEFAULT)
    o = Path(ap.parse_args().archive)
    spec = importlib.util.spec_from_file_location('dg', ROOT / 'code' / 'sigma_original' / 'data_generate.py')
    dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dg)
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        dg.generate_synthetic_dataset(p=20, n=10000, avg_degree=2, seed=123, output_dir='out', num_parallel_paths=1,
                                      max_chain_mediators=1, target_nie_range=[0.1, 0.3], target_nde_range=[0.2, 0.5])
        f = Path('out')
        adj = (np.loadtxt(o / f'{ARCHIVED}_adj.csv', delimiter=',') == np.loadtxt(f / f'{FRESH}_adj.csv', delimiter=',')).all()
        d0, d1 = pd.read_csv(o / f'{ARCHIVED}_data.csv').to_numpy(float), pd.read_csv(f / f'{FRESH}_data.csv').to_numpy(float)
        data = d0.shape == d1.shape and np.allclose(d0, d1, equal_nan=True)
        m0 = json.loads((o / f'{ARCHIVED}_metadata.json').read_text(encoding='utf-8'))
        m1 = json.loads((f / f'{FRESH}_metadata.json').read_text(encoding='utf-8'))
        same = {k: m0[k] == m1[k] for k in ('config', 'roles', 'ground_truth')}
        os.chdir(ROOT)
    print(f'graph identical: {adj}; data with missing values identical: {data}; metadata: {same}')
    assert adj and data and all(same.values())
    print('PASS')


if __name__ == '__main__':
    main()
