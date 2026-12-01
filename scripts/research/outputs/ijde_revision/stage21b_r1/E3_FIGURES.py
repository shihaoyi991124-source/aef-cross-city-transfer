# Project research code; see LICENSE and provenance/source_map.csv.
"""Candidate supplementary plots; all three allocations and adverse values shown."""
import os
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
OUT = Path(__file__).parent
FIG = OUT / 'E3_FIGURES'
FIG.mkdir(exist_ok=True)
sys.path.insert(0, 'external_inputs/scripts')
from visual_qa import audit_layout
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400})
CITIES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
REPS = [0, 20261121, 20261122]
COLORS = ['#666666', '#0072B2', '#D55E00']
MARKERS = ['o', 's', '^']
LABELS = ['Original allocation', 'Repeat 1', 'Repeat 2']
qa = {}

def save(fig, name):
    fig.canvas.draw()
    issues = audit_layout(fig)
    qa[name] = issues
    fig.savefig(FIG / (name + '.png'), dpi=400)
    fig.savefig(FIG / (name + '.pdf'))
    Image.open(FIG / (name + '.png')).convert('L').save(FIG / (name + '_grayscale.png'))
    plt.close(fig)

def main():
    ts = pd.read_csv(OUT / 'E3_TARGET_SEED_SUMMARY.csv')
    allruns = pd.read_csv(OUT / 'E3_ALL_300_RESULTS.csv')
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True, layout='constrained')
    for ax, metric, title in zip(axes, ['macro_f1', 'expansion_f1'], ['a  Macro-F1', 'b  Expansion-F1']):
        col = 'delta_ba_' + metric
        ax.axhline(0, color='black', lw=0.8, zorder=1)
        for j, rep in enumerate(REPS):
            for x, city in enumerate(CITIES):
                g = ts.loc[(ts.replicate_id == rep) & (ts.target_city == city)].sort_values('seed')
                pos = x + (j - 1) * 0.23
                ax.scatter(pos + np.linspace(-0.045, 0.045, 5), g[col], color=COLORS[j], marker=MARKERS[j], s=18, alpha=0.6, zorder=3)
                ax.scatter(pos, g[col].mean(), color=COLORS[j], marker='_', s=190, linewidths=1.8, zorder=4)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_ylabel('B − A F1 difference')
        ax.grid(axis='y', alpha=0.16)
    axes[-1].set_xticks(range(5), CITIES)
    axes[-1].set_xlabel('Development target city')
    handles = [Line2D([], [], color=c, marker=m, linestyle='None', label=l, markersize=5) for c, m, l in zip(COLORS, MARKERS, LABELS)]
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False)
    save(fig, 'E3_target_seed_allocation_comparison')
    bj = allruns.loc[allruns.target_city == 'Beijing']
    anchors = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian']
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True, layout='constrained')
    for ax, metric, title in zip(axes, ['macro_f1', 'expansion_f1'], ['a  Beijing: Macro-F1', 'b  Beijing: Expansion-F1']):
        col = 'delta_ba_' + metric
        ax.axhline(0, color='black', lw=0.8, zorder=1)
        for j, rep in enumerate(REPS):
            for x, anchor in enumerate(anchors):
                g = bj.loc[(bj.replicate_id == rep) & (bj.anchor_source == anchor)].sort_values('seed')
                pos = x + (j - 1) * 0.23
                ax.scatter(pos + np.linspace(-0.045, 0.045, 5), g[col], color=COLORS[j], marker=MARKERS[j], s=23, alpha=0.75)
                ax.scatter(pos, g[col].mean(), color=COLORS[j], marker='_', s=180, linewidths=1.8)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_ylabel('B − A F1 difference')
        ax.grid(axis='y', alpha=0.16)
    axes[-1].set_xticks(range(4), anchors)
    axes[-1].set_xlabel('Single-source anchor (target fixed to Beijing)')
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False)
    save(fig, 'E3_Beijing_all_anchor_comparisons')
    (OUT / 'E3_FIGURE_QA.json').write_text(json.dumps(qa, indent=2, default=str), encoding='utf-8')
    print(json.dumps(qa, indent=2, default=str))
if __name__ == '__main__':
    main()
