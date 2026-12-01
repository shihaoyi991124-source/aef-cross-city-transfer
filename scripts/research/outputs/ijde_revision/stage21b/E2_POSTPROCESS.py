# Project research code; see LICENSE and provenance/source_map.csv.
"""Descriptive Stage21B E2 summaries and figures from locked scenario CSV.

Run after E2_REPRODUCE.py run. This script does not fit a model.
"""
from __future__ import annotations
import os
import argparse
import hashlib
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs' / 'ijde_revision' / 'stage21b'
FIG = OUT / 'E2_FIGURES'
RESULTS = OUT / 'E2_PRIOR_SCENARIO_RESULTS.csv'
PALETTE = {'blue': '#0072B2', 'orange': '#D55E00', 'gray': '#999999'}
CITY_ORDER = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
EXP_ORDER = [0.01, 0.05, 0.1, 0.2, 0.3333333333]
B_SHARE = [0.25, 0.5, 0.75]

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load() -> pd.DataFrame:
    manifest = json.loads((OUT / 'E2_RUN_MANIFEST.json').read_text(encoding='utf-8'))
    if manifest['results_sha256'] != sha256(RESULTS):
        raise AssertionError('E2 CSV changed after locked run')
    data = pd.read_csv(RESULTS)
    if len(data) != 3200 or data.isna().any().any():
        raise AssertionError('E2 CSV missing rows or values')
    if set(data.scenario_type) != {'HYPOTHETICAL', 'FROZEN_CONTROL'}:
        raise AssertionError('Unexpected scenario type')
    return data

def model_summary(data: pd.DataFrame, model: str) -> dict:
    d = data.loc[data.model == model]
    pair = d.groupby(['scenario_id', 'scenario_type', 'source_city', 'target_city'], as_index=False).agg(macro_gap=('target_normalized_macro_gap', 'mean'), expansion_gap=('target_normalized_expansion_gap', 'mean'), source_macro=('source_macro_f1', 'mean'), source_expansion_precision=('source_expansion_precision', 'mean'))
    control = pair.loc[pair.scenario_id == 'OBSERVED_TEST'].set_index(['source_city', 'target_city'])
    hypot = pair.loc[pair.scenario_type == 'HYPOTHETICAL']
    pair_details = []
    for (source, target), grp in hypot.groupby(['source_city', 'target_city']):
        original = control.loc[source, target]
        signs = np.sign(grp.macro_gap.to_numpy())
        control_sign = np.sign(original.macro_gap)
        pair_details.append({'direction': f'{source} -> {target}', 'observed_test_macro_gap': float(original.macro_gap), 'hypothetical_macro_gap_min': float(grp.macro_gap.min()), 'hypothetical_macro_gap_max': float(grp.macro_gap.max()), 'sign_stable_vs_control': bool(np.all(signs == control_sign)), 'hypothetical_negative_scenarios': int((grp.macro_gap < 0).sum()), 'hypothetical_expansion_gap_min': float(grp.expansion_gap.min()), 'hypothetical_expansion_gap_max': float(grp.expansion_gap.max())})
    source_means = d.groupby(['scenario_id', 'scenario_type', 'target_city', 'source_city'], as_index=False).agg(source_macro=('source_macro_f1', 'mean'))
    source_means = source_means.sort_values(['scenario_id', 'target_city', 'source_macro', 'source_city'], ascending=[True, True, False, True])
    winners = source_means.groupby(['scenario_id', 'target_city'], as_index=False).first()
    control_winners = winners.loc[winners.scenario_id == 'OBSERVED_TEST'].set_index('target_city')['source_city'].to_dict()
    winner_details = {}
    for target in CITY_ORDER:
        h = winners.loc[(winners.target_city == target) & (winners.scenario_type == 'HYPOTHETICAL')]
        changed = h.loc[h.source_city != control_winners[target]]
        winner_details[target] = {'observed_test_best_source_oracle': control_winners[target], 'hypothetical_best_source_counts': h.source_city.value_counts().to_dict(), 'scenario_changes_from_observed': int(len(changed)), 'changed_scenario_ids': changed.scenario_id.tolist()}
    seed_sign = d.groupby(['scenario_id', 'scenario_type']).agg(negative_pair_seed_macro_gaps=('target_normalized_macro_gap', lambda x: int((x < 0).sum())), negative_pair_seed_expansion_gaps=('target_normalized_expansion_gap', lambda x: int((x < 0).sum()))).reset_index()
    exp_prec = hypot.groupby(['scenario_id'], as_index=False).agg(mean_source_expansion_precision=('source_expansion_precision', 'mean'))
    return {'model': model, 'pair_details': pair_details, 'pair_count_stable_macro_gap_sign': int(sum((p['sign_stable_vs_control'] for p in pair_details))), 'pair_count_sign_changed': int(sum((not p['sign_stable_vs_control'] for p in pair_details))), 'winner_details': winner_details, 'seed_sign_counts': seed_sign.to_dict(orient='records'), 'hypothetical_mean_expansion_precision_by_scenario': exp_prec.to_dict(orient='records')}

def summarize(data: pd.DataFrame) -> dict:
    return {'status': 'E2_POSTPROCESS_COMPLETE', 'source_results_sha256': sha256(RESULTS), 'models': {model: model_summary(data, model) for model in ('XGBoost', 'Logistic Regression')}, 'notes': ['All scenario priors hypothetical; no natural class prevalence measured.', 'Original model, predictions, target blocks and confusion matrices unchanged.', 'Five geographic targets; 20 directed edges and five seeds are dependent.', 'Best source is an outcome-selected retrospective oracle, not a deployment rule.']}

def configure_style() -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})

def save_preview(fig: plt.Figure, basename: str) -> list:
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f'{basename}.png'
    fig.savefig(out, dpi=300, facecolor='white')
    gray = ImageOps.grayscale(Image.open(out).convert('RGB'))
    gray.save(FIG / f'{basename}_grayscale.png')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    clipped = []
    for txt in fig.findobj(match=matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        box = txt.get_window_extent(renderer)
        if box.x0 < bounds.x0 - 2 or box.x1 > bounds.x1 + 2 or box.y0 < bounds.y0 - 2 or (box.y1 > bounds.y1 + 2):
            clipped.append(txt.get_text()[:60])
    if clipped:
        raise AssertionError(f'Text outside figure: {clipped}')
    return clipped

def plot_macro_heatmap(data: pd.DataFrame) -> plt.Figure:
    d = data.loc[(data.model == 'XGBoost') & (data.scenario_type == 'HYPOTHETICAL')]
    pair = d.groupby(['source_city', 'target_city', 'scenario_prior_class2', 'scenario_prior_class1'], as_index=False).agg(gap=('target_normalized_macro_gap', 'mean'))
    directions = [f'{source} → {target}' for target in CITY_ORDER for source in CITY_ORDER if source != target]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 7.4), sharey=True, constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.75)
    for ax, built in zip(axes, B_SHARE):
        grid = np.zeros((20, 5))
        for y, label in enumerate(directions):
            source, target = label.split(' → ')
            for x, exp in enumerate(EXP_ORDER):
                prior_built = (1 - exp) * built
                match = pair.loc[(pair.source_city == source) & (pair.target_city == target) & np.isclose(pair.scenario_prior_class2, exp) & np.isclose(pair.scenario_prior_class1, prior_built)]
                if len(match) != 1:
                    raise AssertionError('Incomplete heatmap cell')
                grid[y, x] = match.gap.iloc[0]
        image = ax.imshow(grid, cmap='RdBu_r', norm=norm, aspect='auto', interpolation='nearest')
        ax.set_title(f'b = {int(built * 100)}%')
        ax.set_xticks(range(5), ['1', '5', '10', '20', '33⅓'])
        ax.set_yticks(range(20), directions)
        ax.tick_params(axis='y', length=0)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 20, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=0.4)
        ax.tick_params(which='minor', bottom=False, left=False)
    fig.colorbar(image, ax=axes, shrink=0.63, pad=0.015, ticks=[-0.1, 0, 0.2, 0.4, 0.6], label='Target reference − transfer Macro-F1')
    fig.supxlabel('Hypothetical expansion prior (%)', fontsize=8)
    fig.suptitle('Directed transfer gaps under hypothetical class priors\nXGBoost · AEF-192 · five-seed means · b = built share of non-expansion', fontsize=10)
    return fig

def plot_expansion_precision(data: pd.DataFrame) -> plt.Figure:
    d = data.loc[(data.model == 'XGBoost') & (data.scenario_type == 'HYPOTHETICAL') & np.isclose(data.scenario_prior_class1 / (1 - data.scenario_prior_class2), 0.5)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True, constrained_layout=True)
    for ax, target in zip(axes.flat, CITY_ORDER):
        part = d.loc[d.target_city == target]
        for source in sorted(part.source_city.unique()):
            vals = part.loc[part.source_city == source].groupby('scenario_prior_class2')['source_expansion_precision'].mean().reindex(EXP_ORDER)
            ax.plot(np.array(EXP_ORDER) * 100, vals, color=PALETTE['gray'], lw=0.75, alpha=0.65)
        pooled = part.groupby('scenario_prior_class2')['source_expansion_precision'].mean().reindex(EXP_ORDER)
        reference = part.groupby('scenario_prior_class2')['target_reference_expansion_precision'].mean().reindex(EXP_ORDER)
        ax.plot(np.array(EXP_ORDER) * 100, pooled, color=PALETTE['blue'], lw=1.8, marker='o', ms=3, label='Mean of four transfers')
        ax.plot(np.array(EXP_ORDER) * 100, reference, color=PALETTE['orange'], lw=1.8, ls='--', marker='s', ms=3, label='Same-city reference')
        ax.set_title(target)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 35)
        ax.set_xticks([1, 5, 10, 20, 33.33], ['1', '5', '10', '20', '33⅓'])
        ax.grid(axis='y', color='#dddddd', lw=0.4)
    axes.flat[-1].axis('off')
    fig.supxlabel('Hypothetical expansion prior (%)', fontsize=8)
    fig.supylabel('Expansion precision', fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', bbox_to_anchor=(0.98, 0.15), frameon=False, fontsize=7)
    fig.suptitle('Expansion precision under hypothetical class priors\nXGBoost · built share among remaining classes = 50%', fontsize=10)
    return fig

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preview', 'final'])
    args = parser.parse_args()
    data = load()
    configure_style()
    summary = summarize(data)
    (OUT / 'E2_DESCRIPTIVE_SUMMARY.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    figure_specs = [('e2_macro_gap_heatmap', plot_macro_heatmap), ('e2_expansion_precision', plot_expansion_precision)]
    qa = {}
    for basename, fn in figure_specs:
        fig = fn(data)
        clipped = save_preview(fig, basename)
        qa[basename] = {'text_outside_canvas': clipped, 'png_sha256': sha256(FIG / f'{basename}.png')}
        if args.mode == 'final':
            fig.savefig(FIG / f'{basename}.pdf', facecolor='white')
            qa[basename]['pdf_sha256'] = sha256(FIG / f'{basename}.pdf')
        plt.close(fig)
    (OUT / 'E2_FIGURE_QA.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')
    print(json.dumps({'status': summary['status'], 'xgb_stable_sign': summary['models']['XGBoost']['pair_count_stable_macro_gap_sign'], 'xgb_sign_changes': summary['models']['XGBoost']['pair_count_sign_changed'], 'lr_stable_sign': summary['models']['Logistic Regression']['pair_count_stable_macro_gap_sign'], 'figures': qa}, indent=2))
if __name__ == '__main__':
    main()
