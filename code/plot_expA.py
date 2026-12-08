"""Radar plots in the style of the paper's Fig. 2: paper values (top row) vs reproduction (bottom row).

    py -3.9 code/plot_expA.py      (run code/aggregate_expA.py first)
Writes results/fig2_paper_vs_reproduction.png / .pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['LowDim-L', 'LowDim-N', 'LowDim-P', 'LowDim-D', 'MidDim-S', 'MidDim-D', 'HigDim-S', 'HigDim-D',
            'MidDim-P', 'MidDim-C']
METRICS = [('adjacency_f1', 'Adjacency F1'), ('orientation_f1', 'Orientation F1'), ('causal_accuracy', 'Causal accuracy')]
PAPER_ORDER = ['PC', 'NOTEARS', 'ICA-LiNGAM', 'GraN-DAG', 'DECI', 'SIGMA']
OURS_ORDER = ['PC', 'NOTEARS', 'ICA-LiNGAM', 'GraN-DAG', 'DECI', 'SIGMA (|W|>0.03)']
COLORS = {'PC': '#4C78A8', 'NOTEARS': '#F58518', 'ICA-LiNGAM': '#54A24B', 'GraN-DAG': '#B279A2', 'DECI': '#E45756',
          'SIGMA': '#222222', 'SIGMA (|W|>0.03)': '#222222'}


def radar(ax, frame: pd.DataFrame, order, title):
    ang = np.linspace(0, 2 * np.pi, len(DATASETS), endpoint=False)
    ang = np.concatenate([ang, ang[:1]])
    for m in order:
        if m not in frame.index:
            continue
        v = frame.loc[m].reindex(DATASETS).to_numpy(float)
        ok = ~np.isnan(v)
        v = np.concatenate([v, v[:1]])            # missing / failed runs stay NaN: drawn as gaps, not as 0
        lw = 2.2 if m.startswith('SIGMA') else 1.2
        ax.plot(ang, v, color=COLORS[m], lw=lw, marker='o', ms=2.5, label=m.replace(' (|W|>0.03)', ''))
        if ok.all():
            ax.fill(ang, v, color=COLORS[m], alpha=0.04)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(DATASETS, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(['0.25', '0.5', '0.75'], fontsize=6)
    ax.set_title(title, fontsize=9, pad=14)


def main():
    res = ROOT / 'results'
    ours = pd.read_csv(res / 'expA_reproduction_long.csv')
    paper = pd.read_csv(res / 'expA_paper_table5_long.csv')
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), subplot_kw=dict(polar=True))
    for j, (m, name) in enumerate(METRICS):
        pp = paper[paper.metric == m].pivot_table(index='method', columns='dataset', values='value')
        oo = ours[ours.metric == m].pivot_table(index='method', columns='dataset', values='value')
        radar(axes[0, j], pp, PAPER_ORDER, f'{name}: paper (Table 5)')
        radar(axes[1, j], oo, OURS_ORDER, f'{name}: reproduction')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=6, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(res / f'fig2_paper_vs_reproduction.{ext}', dpi=200)
    print('saved', res / 'fig2_paper_vs_reproduction.png')


if __name__ == '__main__':
    main()
