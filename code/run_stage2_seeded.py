"""Run the archived stage2_explore.py unchanged, with only the torch seed set from outside (the script sets none).

    python code/run_stage2_seeded.py <torch seed> <path to stage2_explore.py> <its arguments...>
"""
import runpy
import sys

import torch

seed, script = int(sys.argv[1]), sys.argv[2]
torch.manual_seed(seed)
print(f'[repro] torch seed {seed}; script {script}', flush=True)
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
