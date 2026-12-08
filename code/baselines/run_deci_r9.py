"""DECI (Geffner et al. 2022) baseline for experiment A, with Microsoft causica 0.4.5 (DECIModule, PyTorch Lightning).

Settings follow causica's shipped config/lightning/default_gaussian.yaml (Gaussian noise, embedding 32, 2-layer g and
zeta, prior sparsity lambda 5, Gumbel temperature 0.25, Adam lr 0.01/0.01/0.005, its augmented-Lagrangian schedule) and
default_data.yaml's batch size 128, as in the author's earlier DECI wrapper. The yaml's
2000 epochs would be about 94,000 steps at n = 6000; we cap training at --max-steps (default 20,000) and a wall-clock
limit, and record which one stopped it.

Input: the same imputed table every other method sees. Columns with exactly the values {0, 1} get DECI's Bernoulli
likelihood; every other column (continuous and categorical codes) is z-scored and treated as continuous.
Graph read-out: the constrained-free ENCO mode (edge probability > 0.5); if it has a cycle, the lowest-probability edge
on a remaining cycle is dropped until it is acyclic.

Revision r4 (2026-11-25; r3 = run_deci.py): --seed (default 234, the yaml's), --lr-scale (multiplies the three initial learning
rates; 1 = defaults) and --guard-every (how often the NaN guard keeps the last finite state; default 500). Used to search for the
paper's per-dataset DECI values and to get a graph at p = 200, where the default run turns NaN before step 500.

Revision r7 (2026-11-25; r5 and r6 were smoke tests whose float64 path stopped on float32 tensors inside causica): --float64
(PyTorch default dtype float64; after causica builds the model in setup(), the whole module is cast to it, which also covers the
variable-group mask causica keeps as a float32 Parameter; each batch is cast to it) and --print-every (print the step, the loss and whether all parameters are finite). At p = 200 every r4 run raised a NaN in the
first 50 steps, even with the learning rates scaled by 0.03. The r5 smoke test (HigDim-S, float32) showed why: the loss is
1e35-1.6e36 from step 1 and turns NaN near step 36. causica's DAG penalty is tr(exp(A)) - d of a relaxed adjacency sample;
with many of the 200 x 199 entries near 1 at the start it is about e^50, and the augmented-Lagrangian term rho / 2 (penalty / n)^2
comes within a few factors of float32's largest value (3.4e38). causica 0.4.5's DECIModule.training_step casts every batch to
float32, so --float64 uses a subclass whose training_step is causica's, unchanged except that it casts to the default dtype.
Everything else is as in r4. The r7 smoke test (HigDim-S and HigDim-D, float64, 60 steps): no NaN, the loss fell from 3e35 to
4e28, 1.4 s per step with 8 threads.

Revision r8 (2026-11-25): --snapshots 500,1000,... also writes the read-out at those steps (the same read-out as at the end) into
sibling folders <out>_at<step>/ (pred_adj.csv, pred_probabilities.csv, result.json). The augmented-Lagrangian schedule does not
depend on --max-steps, so a snapshot at step k is what a run with --max-steps k returns, from one run instead of several.

Revision r9 (2026-11-25): --init-exist-logit sets causica's edge-existence logits (ENCO, default 0) once, after the model is built.
With the defaults every ordered pair starts at p(i -> j) = sigmoid(0) * sigmoid(0) = 0.25, i.e. about 0.25 (d - 1) sampled parents
per node: 25 at d = 100, where DECI trains, and 50 at d = 200, where the DAG penalty tr(exp(A)) - d starts near e^50. In the r8
runs at d = 200 (float64, 3000 steps) the penalty then dominated the clipped gradient for the first ~500 steps, all edge
probabilities fell to about 0.05, and at steps 1000 and 1500 they carried no information (AUROC 0.50 against the true graph).
-1.1 gives sigmoid(-1.1) * 0.5 = 0.125, i.e. 25 expected parents at d = 200, the default's starting point at d = 100.
The model class is now always the subclass of r6/r7 (in float32 its training step equals causica's).

    python run_deci_r9.py --data <imputed.csv> --truth <adj.csv> --out <dir> [--max-steps 20000] [--threads 8]
        [--seed 234] [--lr-scale 1.0] [--guard-every 500] [--float64] [--print-every 0] [--snapshots 500,1000]
        [--init-exist-logit -1.1]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from metrics import edge_metrics  # noqa: E402

PARAMS = dict(
    noise_dist='GAUSSIAN', embedding_size=32, out_dim_g=32, num_layers_g=2, num_layers_zeta=2, init_alpha=0.0,
    init_rho=1.0, prior_sparsity_lambda=5.0, gumbel_temp=0.25,
    auglag=dict(lr_update_lag=500, lr_update_lag_best=250,
                lr_init_dict={'vardist': 0.01, 'functional_relationships': 0.01, 'noise_dist': 0.005},
                aggregation_period=20, lr_factor=0.1, penalty_progress_rate=0.65, safety_rho=1e13, safety_alpha=1e13,
                max_lr_down=3, inner_early_stopping_patience=1500, max_outer_steps=100, patience_penalty_reached=5,
                patience_max_rho=3, penalty_tolerance=1e-5, max_inner_steps=6000),
    batch_size=128, seed=234)


def find_cycle(a):
    import networkx as nx
    try:
        return nx.find_cycle(nx.DiGraph(a))
    except nx.NetworkXNoCycle:
        return None


def dagify(mode, probs):
    a = mode.copy().astype(np.uint8)
    removed = []
    while True:
        cyc = find_cycle(a)
        if cyc is None:
            return a, removed
        i, j = min(((u, v) for u, v in cyc), key=lambda e: probs[e[0], e[1]])
        a[i, j] = 0
        removed.append([int(i), int(j), float(probs[i, j])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-steps', type=int, default=20000)
    ap.add_argument('--max-minutes', type=float, default=600.0)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--grad-clip', type=float, default=0.0,
                    help='Lightning gradient_clip_val (0 = causica default, no clipping)')
    ap.add_argument('--seed', type=int, default=PARAMS['seed'])
    ap.add_argument('--lr-scale', type=float, default=1.0)
    ap.add_argument('--guard-every', type=int, default=500)
    ap.add_argument('--float64', action='store_true', help='PyTorch default dtype float64')
    ap.add_argument('--print-every', type=int, default=0, help='print step, loss and finiteness every N steps (0 = off)')
    ap.add_argument('--snapshots', default='', help='comma-separated steps at which to also save the read-out')
    ap.add_argument('--init-exist-logit', type=float, default=None, help="initial ENCO edge-existence logit (causica: 0)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(args.threads)

    import pandas as pd
    import pytorch_lightning as pl
    import torch
    from causica.datasets.causica_dataset_format import Variable
    from causica.datasets.variable_types import VariableTypeEnum
    from causica.distributions.noise.joint import ContinuousNoiseDist
    from causica.lightning.data_modules.basic_data_module import BasicDECIDataModule
    from causica.lightning.modules.deci_module import DECIModule
    from causica.training.auglag import AugLagLRConfig
    torch.set_num_threads(args.threads)
    if args.float64:
        torch.set_default_dtype(torch.float64)
    from causica.graph.dag_constraint import calculate_dagness

    class DECIModuleDtype(DECIModule):
        """causica 0.4.5's DECIModule.training_step, copied unchanged except that the batch is cast to PyTorch's default dtype
        (float64 with --float64) instead of float32; after causica's setup() the module is cast to that dtype."""
        def setup(self, stage=None):
            super().setup(stage)
            self.to(torch.get_default_dtype())
            if args.init_exist_logit is not None and not getattr(self, '_exist_init_done', False):
                enco = [m for m in self.modules() if type(m).__name__ == 'ENCOAdjacencyDistributionModule']
                assert len(enco) == 1, enco
                with torch.no_grad():
                    enco[0].logits_exist.fill_(args.init_exist_logit)
                self._exist_init_done = True
                print(f'edge-existence logits set to {args.init_exist_logit}', flush=True)

        def training_step(self, *args, **kwargs):
            _ = kwargs
            batch, *_ = args
            batch = batch.apply(lambda t: t.to(torch.get_default_dtype(), non_blocking=True))
            sem_distribution = self.sem_module()
            sem, *_ = sem_distribution.relaxed_sample(torch.Size([]), temperature=self.gumbel_temp)  # soft sample
            batch_log_prob = sem.log_prob(batch).mean()
            sem_distribution_entropy = sem_distribution.entropy()
            prior_term = self.prior.log_prob(sem.graph)
            objective = (-sem_distribution_entropy - prior_term) / self.num_samples - batch_log_prob
            constraint = calculate_dagness(sem.graph)
            step_output = {
                "alpha": self.auglag_loss.alpha,
                "rho": self.auglag_loss.rho,
                "loss": self.auglag_loss(objective, constraint / self.num_samples),
                "batch_log_prob": batch_log_prob,
                "constraint": constraint,
                "num_edges": (sem.graph > 0.0).count_nonzero(),
                "vardist_entropy": sem_distribution_entropy,
                "prior_term": prior_term,
            }
            self.log_dict(step_output, on_epoch=True)  # Only log this on epoch end
            return step_output

    df = pd.read_csv(args.data)
    if df.isnull().values.any():
        raise ValueError('input has missing values')
    cols = [str(c) for c in df.columns]
    x = df.to_numpy(dtype=float)
    binary = [set(np.unique(x[:, j])) <= {0.0, 1.0} for j in range(x.shape[1])]
    for j, b in enumerate(binary):
        if not b:
            sd = x[:, j].std()
            x[:, j] = (x[:, j] - x[:, j].mean()) / (sd if sd > 0 else 1.0)
    truth = np.loadtxt(args.truth, delimiter=',').astype(int)

    pl.seed_everything(args.seed, workers=True)
    auglag = copy.deepcopy(PARAMS['auglag'])
    auglag['lr_init_dict'] = {k: v * args.lr_scale for k, v in auglag['lr_init_dict'].items()}
    variables = [Variable(c, c, VariableTypeEnum.BINARY if b else VariableTypeEnum.CONTINUOUS)
                 for c, b in zip(cols, binary)]
    dm = BasicDECIDataModule(pd.DataFrame(x, columns=cols), variables, batch_size=PARAMS['batch_size'],
                             normalize=False)
    if list(dm.variable_shapes) != cols:
        raise RuntimeError('causica reordered the variables')
    module = DECIModuleDtype(noise_dist=ContinuousNoiseDist[PARAMS['noise_dist']], embedding_size=PARAMS['embedding_size'],
                        out_dim_g=PARAMS['out_dim_g'], num_layers_g=PARAMS['num_layers_g'],
                        num_layers_zeta=PARAMS['num_layers_zeta'], init_alpha=PARAMS['init_alpha'],
                        init_rho=PARAMS['init_rho'], prior_sparsity_lambda=PARAMS['prior_sparsity_lambda'],
                        gumbel_temp=PARAMS['gumbel_temp'],
                        auglag_config=AugLagLRConfig(**auglag))
    snap_steps = {int(s) for s in args.snapshots.split(',') if s.strip()}
    t_fit = [time.time()]

    def save_snapshot(pl_module, step):
        snap = out.parent / f'{out.name}_at{step}'
        snap.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            sdist = pl_module.sem_module.adjacency_module()
            sprobs = sdist.mean.detach().cpu().double().numpy()
            smode = (sdist.mode.detach().cpu().numpy() > 0.5).astype(np.uint8)
        sdir, srem = dagify(smode, np.nan_to_num(sprobs))
        pd.DataFrame(sdir, index=cols, columns=cols).to_csv(snap / 'pred_adj.csv')
        pd.DataFrame(sprobs, index=cols, columns=cols).to_csv(snap / 'pred_probabilities.csv')
        sm = edge_metrics(truth, sdir)
        (snap / 'result.json').write_text(json.dumps(dict(
            method='deci', snapshot_of=out.name, data=str(Path(args.data).resolve()), steps=int(step),
            runtime_sec=time.time() - t_fit[0], nan_in_probabilities=bool(np.isnan(sprobs).any()), cycle_edges_removed=srem,
            params=PARAMS, threads=args.threads, grad_clip=args.grad_clip, seed=args.seed, lr_scale=args.lr_scale,
            float64=args.float64, init_exist_logit=args.init_exist_logit, revision='r9', metrics=sm), indent=2))
        print(f"snapshot {step}: adjF1={sm['adjacency_f1']:.4f} oriF1={sm['orientation_f1']:.4f} "
              f"causalAcc={sm['causal_accuracy']:.4f} edges={int(sdir.sum())}", flush=True)

    class NaNGuard(pl.Callback):
        """Keeps the last finite parameter state (every `every` steps); if the parameters turn non-finite, restores it
        and stops. DECI with causica defaults diverged to NaN on n = 6000 tables (MidDim-C, MidDim-D)."""
        def __init__(self, every=500):
            self.every, self.good, self.good_step, self.diverged_at = every, None, 0, None

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = trainer.global_step
            if args.print_every and (step <= 5 or step % args.print_every == 0):
                loss = outputs['loss'].item() if isinstance(outputs, dict) and 'loss' in outputs else float('nan')
                fin = all(torch.isfinite(p).all() for p in pl_module.parameters())
                print(f'step {step} loss {loss:.4g} params finite {fin} dtype {next(pl_module.parameters()).dtype}', flush=True)
            if not all(torch.isfinite(p).all() for p in pl_module.parameters()):
                self.diverged_at = step
                if self.good is not None:
                    pl_module.load_state_dict(self.good)
                trainer.should_stop = True
            elif step % self.every == 0:
                self.good = copy.deepcopy(pl_module.state_dict())
                self.good_step = step
            if step in snap_steps and self.diverged_at is None:
                save_snapshot(pl_module, step)

    guard = NaNGuard(every=args.guard_every)
    trainer = pl.Trainer(accelerator='cpu', devices=1, max_steps=args.max_steps, max_epochs=-1,
                         max_time=dt.timedelta(minutes=args.max_minutes), logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
                         callbacks=[guard], gradient_clip_val=(args.grad_clip or None))
    t0 = time.time()
    t_fit[0] = t0
    fit_error = None
    try:
        trainer.fit(module, datamodule=dm)
    except (ValueError, RuntimeError) as exc:      # NaN inside a forward pass raises before the callback runs
        fit_error = f'{type(exc).__name__}: {str(exc)[:200]}'
        guard.diverged_at = guard.diverged_at or int(trainer.global_step)
        if guard.good is None:
            raise
        module.load_state_dict(guard.good)
    fit_seconds = time.time() - t0
    with torch.no_grad():
        dist = module.sem_module.adjacency_module()
        probs = dist.mean.detach().cpu().double().numpy()
        mode = (dist.mode.detach().cpu().numpy() > 0.5).astype(np.uint8)
    nan = bool(np.isnan(probs).any())
    directed, removed = dagify(mode, np.nan_to_num(probs))
    sched = module.lr_scheduler
    inner_done, _ = sched._is_inner_converged()
    outer_done, _ = sched._is_outer_converged()
    steps = int(trainer.global_step)
    stopped_by = ('diverged_restored_last_finite' if guard.diverged_at is not None else
                  'auglag_converged' if inner_done and outer_done else 'max_steps' if steps >= args.max_steps
                  else 'max_time' if fit_seconds >= 60 * args.max_minutes - 5 else 'other')
    pd.DataFrame(directed, index=cols, columns=cols).to_csv(out / 'pred_adj.csv')
    pd.DataFrame(probs, index=cols, columns=cols).to_csv(out / 'pred_probabilities.csv')
    import causica
    res = dict(method='deci', data=str(Path(args.data).resolve()), n=int(x.shape[0]), p=int(x.shape[1]),
               runtime_sec=fit_seconds, steps=steps, stopped_by=stopped_by, nan_in_probabilities=nan,
               diverged_at_step=guard.diverged_at, restored_state_step=guard.good_step if guard.diverged_at else None,
               fit_error=fit_error,
               cycle_edges_removed=removed, params=PARAMS, max_steps=args.max_steps, threads=args.threads,
               grad_clip=args.grad_clip, seed=args.seed, lr_scale=args.lr_scale, guard_every=args.guard_every,
               float64=args.float64, snapshots=sorted(snap_steps), init_exist_logit=args.init_exist_logit, revision='r9',
               lr_init=auglag['lr_init_dict'],
               versions=dict(causica=getattr(causica, '__version__', '?'), torch=torch.__version__,
                             pytorch_lightning=pl.__version__),
               metrics=edge_metrics(truth, directed))
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    m = res['metrics']
    print(f"deci: adjF1={m['adjacency_f1']:.4f} oriF1={m['orientation_f1']:.4f} causalAcc={m['causal_accuracy']:.4f} "
          f"steps={steps} stopped_by={stopped_by} runtime={fit_seconds:.0f}s nan={nan}")


if __name__ == '__main__':
    main()
