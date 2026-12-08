"""Check that step 1's vectorised VAE loss (calculate_vae_loss_fast) equals the archived per-column loss, value and
gradients, on real generated data; also times both.

    py -3.9 code/tests/check_step1_fast_loss.py data/table4/LowDim-L_s2025 [data/table2/T2-p500_s1 ...]
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'sigma'))
with contextlib.redirect_stdout(io.StringIO()):
    import sg_rma_step1_imputation_vae as s1  # noqa: E402


def check(dataset_dir: Path, rows: int = 1024):
    rec = json.loads((dataset_dir / 'repro_dataset.json').read_text())
    ds = rec['dataset_id']
    df = pd.read_csv(dataset_dir / f'{ds}_data.csv').iloc[:rows]
    node_types = json.loads((dataset_dir / f'{ds}_metadata.json').read_text())['node_types']
    torch.manual_seed(0)
    dev = s1.DEVICE
    model = s1.VAEImputer(df.shape[1], node_types, latent_dim=128, hidden_dim=512).to(dev)
    data = s1.VAEDataset(df)
    x, m, t = data.data_filled.to(dev), data.mask.to(dev), data.data_target.to(dev)
    out = {}
    for name, fn in (('loop', s1.calculate_vae_loss), ('fast', s1.calculate_vae_loss_fast)):
        model.zero_grad()
        torch.manual_seed(1)                       # same reparameterisation noise
        recon, mu, logvar = model(x, m)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        loss, rl, kl = fn(recon, t, m, mu, logvar, node_types, kl_weight=0)
        loss.backward()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        out[name] = dict(loss=loss.item(), recon=rl.item(), sec=time.time() - t0,
                         grads=[p.grad.detach().clone() for p in model.parameters() if p.grad is not None])
    gl, gf = out['loop']['grads'], out['fast']['grads']
    max_rel = max(((a - b).abs().max() / (a.abs().max() + 1e-12)).item() for a, b in zip(gl, gf))
    print(f"{dataset_dir.name}: p={df.shape[1]} loss loop={out['loop']['loss']:.6f} fast={out['fast']['loss']:.6f} "
          f"rel.diff={abs(out['loop']['loss'] - out['fast']['loss']) / abs(out['loop']['loss']):.2e} "
          f"max grad rel.diff={max_rel:.2e} n_grad_tensors={len(gl)}/{len(gf)} "
          f"time loop={out['loop']['sec']:.3f}s fast={out['fast']['sec']:.3f}s")
    assert len(gl) == len(gf)
    assert abs(out['loop']['loss'] - out['fast']['loss']) <= 1e-5 * abs(out['loop']['loss'])
    assert max_rel < 1e-4


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        check(Path(arg))
    print('fast-loss check passed')
