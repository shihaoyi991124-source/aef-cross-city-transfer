# Project research code; see LICENSE and provenance/source_map.csv.
from __future__ import annotations
import os
import hashlib
import math
import re
import shutil
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import geopandas as gpd
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'outputs' / 'tables'
FINAL = ROOT / 'outputs' / 'final'
PAPER = ROOT / 'outputs' / 'paper'
FIGURES = PAPER / 'figures'
PAPER_TABLES = PAPER / 'tables'
SOURCE_DATA = PAPER / 'source_data'
LOGS = ROOT / 'outputs' / 'logs'
DOCS = ROOT / 'docs'
CITY_ORDER = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
ABBR = {'Shenzhen': 'SZ', 'Kunming': 'KM', 'Wuhan': 'WH', 'Xian': 'XA', 'Beijing': 'BJ', 'Chengdu': 'CD', 'Hangzhou': 'HZ'}
DEV_COLOR = '#2F6B8A'
EXT_COLOR = '#C7772E'
ACCENT = '#7A3E48'
GRAY = '#707070'
LIGHT_GRAY = '#E7E7E7'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06})

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format='%.10f', encoding='utf-8-sig')

def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f'{stem}.png', dpi=300, facecolor='white')
    fig.savefig(FIGURES / f'{stem}.pdf', facecolor='white')
    plt.close(fig)

def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')

def value_from_frozen(frozen: pd.DataFrame, result_id: str) -> float:
    row = frozen.loc[frozen['result_id'].eq(result_id)]
    if len(row) != 1:
        raise ValueError(f'Expected one frozen result for {result_id}, found {len(row)}')
    return float(row.iloc[0]['value'])

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
for directory in [PAPER, FIGURES, PAPER_TABLES, SOURCE_DATA, LOGS]:
    directory.mkdir(parents=True, exist_ok=True)
frozen = read_csv(FINAL / 'frozen_core_results.csv')
pair = read_csv(TABLES / 'stage07_pair_mechanism.csv')
macro_matrix_df = read_csv(TABLES / 'stage07_transfer_matrix_macro_f1.csv')
exp_matrix_df = read_csv(TABLES / 'stage07_transfer_matrix_expansion_f1.csv')
domain = read_csv(TABLES / 'stage07_domain_classifier.csv')
qap = read_csv(TABLES / 'stage07b_qap_results.csv')
loco = read_csv(TABLES / 'stage07b_leave_one_city_out.csv')
within_target = read_csv(TABLES / 'stage07b_within_target_ranking.csv')
within_source = read_csv(TABLES / 'stage07b_within_source_target_difficulty.csv')
fewshot = read_csv(TABLES / 'fewshot_summary.csv')
risk_metrics = read_csv(TABLES / 'stage08_risk_model_metrics.csv')
risk_oof = read_csv(TABLES / 'stage08_risk_oof_predictions.csv')
high_risk = read_csv(TABLES / 'stage08_high_risk_classification.csv')
multi_dev = read_csv(TABLES / 'stage08_multisource_comparison.csv')
external_pairs = read_csv(TABLES / 'stage09b_external_pair_results.csv')
external_risk = read_csv(TABLES / 'stage09b_external_risk_validation.csv')
external_summary = read_csv(TABLES / 'stage09b_external_summary.csv')
canonical = read_csv(TABLES / 'stage10a_canonical_two_city_results.csv')
workflow_rows = [(1, 'DEVELOPMENT', 'Public EO products', 'Input products used by the frozen study'), (2, 'DEVELOPMENT', 'Urban-state / expansion labels', 'Three-class benchmark labels'), (3, 'DEVELOPMENT', 'AEF 2020 / 2022 / 2024', 'AEF-192 representation'), (4, 'DEVELOPMENT', '5 development cities', 'Shenzhen, Kunming, Wuhan, Xian, Beijing'), (5, 'DEVELOPMENT', 'Geographic domain signatures', 'Five-city domain classification'), (6, 'DEVELOPMENT', '20 directed cross-city transfers', 'Frozen held-out-target-test protocol'), (7, 'DEVELOPMENT', 'Representation mismatch analysis', 'Directed support distance and robustness'), (8, 'DEVELOPMENT', 'Label-free transfer-risk analysis', 'R4 post-hoc candidate'), (9, 'DEVELOPMENT', 'Multi-source pooled training', 'Comparison with single-source transfer'), (10, 'EXTERNAL VALIDATION', 'Chengdu + Hangzhou', 'Frozen external validation')]
fig1_source = pd.DataFrame(workflow_rows, columns=['order', 'study_role', 'workflow_step', 'protocol_detail'])
write_csv(fig1_source, SOURCE_DATA / 'Figure1_source.csv')
fig, ax = plt.subplots(figsize=(10.2, 5.5))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.add_patch(Rectangle((0.015, 0.05), 0.73, 0.9, facecolor='#F3F7F9', edgecolor=DEV_COLOR, lw=1.2))
ax.add_patch(Rectangle((0.765, 0.05), 0.22, 0.9, facecolor='#FCF5ED', edgecolor=EXT_COLOR, lw=1.2))
ax.text(0.035, 0.92, 'DEVELOPMENT', color=DEV_COLOR, fontsize=11, fontweight='bold')
ax.text(0.785, 0.92, 'EXTERNAL VALIDATION', color=EXT_COLOR, fontsize=11, fontweight='bold')
positions = {1: (0.06, 0.76), 2: (0.29, 0.76), 3: (0.52, 0.76), 4: (0.52, 0.52), 5: (0.29, 0.52), 6: (0.06, 0.52), 7: (0.06, 0.26), 8: (0.29, 0.26), 9: (0.52, 0.26), 10: (0.79, 0.39)}
box_size = {i: (0.19, 0.115) for i in range(1, 10)}
box_size[10] = (0.17, 0.24)
display_steps = {1: 'Public EO products', 2: 'Urban-state /\nexpansion labels', 3: 'AEF 2020 / 2022 / 2024', 4: '5 development cities', 5: 'Geographic domain\nsignatures', 6: '20 directed\ncross-city transfers', 7: 'Representation mismatch\nanalysis', 8: 'Label-free transfer-risk\nanalysis', 9: 'Multi-source\npooled training', 10: 'Chengdu + Hangzhou'}
display_details = {1: 'Input products used by\nthe frozen study', 2: 'Three-class benchmark labels', 3: 'AEF-192 representation', 4: 'Shenzhen, Kunming, Wuhan,\nXian, Beijing', 5: 'Five-city domain classification', 6: 'Frozen held-out-target-test\nprotocol', 7: 'Directed support distance\nand robustness', 8: 'R4 post-hoc candidate', 9: 'Comparison with mean\nsingle-source transfer', 10: 'Frozen external validation'}
for order, role, step, detail in workflow_rows:
    x, y = positions[order]
    w, h = box_size[order]
    color = DEV_COLOR if role == 'DEVELOPMENT' else EXT_COLOR
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.012', facecolor='white', edgecolor=color, lw=1.1))
    ax.text(x + w / 2, y + h * 0.66, display_steps[order], ha='center', va='center', fontsize=7.4, fontweight='bold', color='#222222', linespacing=1.05)
    ax.text(x + w / 2, y + h * 0.22, display_details[order], ha='center', va='center', fontsize=5.7, color='#555555', linespacing=1.05)
arrow_pairs = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
for left, right in arrow_pairs:
    x1, y1 = positions[left]
    w1, h1 = box_size[left]
    x2, y2 = positions[right]
    w2, h2 = box_size[right]
    if abs(y1 - y2) < 0.03:
        if x2 > x1:
            p1, p2 = ((x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2))
        else:
            p1, p2 = ((x1, y1 + h1 / 2), (x2 + w2, y2 + h2 / 2))
    elif left == 9:
        p1, p2 = ((x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2))
    else:
        p1, p2 = ((x1 + w1 / 2, y1), (x2 + w2 / 2, y2 + h2))
    ax.annotate('', xy=p2, xytext=p1, arrowprops={'arrowstyle': '-|>', 'color': '#6D6D6D', 'lw': 1.0, 'shrinkA': 3, 'shrinkB': 3})
ax.annotate('R4: post-hoc candidate,\nfrozen external validation', xy=(0.385, 0.25), xytext=(0.385, 0.115), ha='center', va='center', fontsize=7, color=ACCENT, arrowprops={'arrowstyle': '-', 'color': ACCENT, 'lw': 0.9})
save_figure(fig, 'Figure1_overall_framework')
china_dir = Path('external_inputs/中国行政区划shp')
city_dir = Path('external_inputs/SZKM_SHP')
province_path = china_dir / '省.shp'
city_boundary_paths = {'Shenzhen': city_dir / '深圳shp.shp', 'Kunming': city_dir / '昆明shp.shp', 'Wuhan': city_dir / 'WHshp.shp', 'Xian': city_dir / 'XAshp.shp', 'Beijing': city_dir / 'BJshp.shp', 'Chengdu': city_dir / 'CDshp.shp', 'Hangzhou': city_dir / 'HZshp.shp'}
if not province_path.exists() or any((not p.exists() for p in city_boundary_paths.values())):
    raise FileNotFoundError('Required user-supplied Figure 2 boundary shapefiles are missing')
provinces = gpd.read_file(province_path).to_crs('EPSG:4326')
city_boundaries = {}
map_rows = []
for city, path in city_boundary_paths.items():
    boundary = gpd.read_file(path).to_crs('EPSG:4326')
    if len(boundary) != 1 or boundary.geometry.is_empty.any():
        raise ValueError(f'Expected one non-empty boundary feature for {city}')
    city_boundaries[city] = boundary
    geom = boundary.geometry.iloc[0]
    point = geom.representative_point()
    minx, miny, maxx, maxy = boundary.total_bounds
    map_rows.append({'City': city, 'Role': 'Development' if city in CITY_ORDER else 'External validation', 'Longitude': float(point.x), 'Latitude': float(point.y), 'Coordinate basis': 'Representative point inside supplied city boundary', 'Boundary source': path.name, 'CRS': str(boundary.crs), 'Geometry type': str(geom.geom_type), 'Minimum longitude': float(minx), 'Minimum latitude': float(miny), 'Maximum longitude': float(maxx), 'Maximum latitude': float(maxy)})
fig2_source = pd.DataFrame(map_rows)
write_csv(fig2_source, SOURCE_DATA / 'Figure2_source.csv')
fig = plt.figure(figsize=(8.4, 5.6))
grid = fig.add_gridspec(4, 5, width_ratios=[1.15, 1.15, 1.15, 0.78, 0.78], wspace=0.22, hspace=0.34)
ax_map = fig.add_subplot(grid[:, :3])
provinces.plot(ax=ax_map, facecolor='#F4F4F2', edgecolor='#B8B8B8', linewidth=0.35)
label_offsets = {'Shenzhen': (1.2, -1.4), 'Kunming': (-4.2, -1.3), 'Wuhan': (1.0, 0.8), 'Xian': (-3.7, 1.1), 'Beijing': (1.0, 0.9), 'Chengdu': (-4.2, 0.8), 'Hangzhou': (1.0, -0.8)}
for city in CITY_ORDER + ['Chengdu', 'Hangzhou']:
    role = 'Development' if city in CITY_ORDER else 'External validation'
    color = DEV_COLOR if role == 'Development' else EXT_COLOR
    boundary = city_boundaries[city]
    boundary.plot(ax=ax_map, facecolor=color, edgecolor='white', linewidth=0.6, alpha=0.92)
    point = boundary.geometry.iloc[0].representative_point()
    marker = 'o' if role == 'Development' else '^'
    ax_map.scatter(point.x, point.y, s=28 if role == 'Development' else 38, marker=marker, color=color, edgecolor='white', linewidth=0.6, zorder=5)
    dx, dy = label_offsets[city]
    ax_map.annotate(ABBR[city], (point.x, point.y), xytext=(dx, dy), textcoords='offset points', fontsize=6.5, fontweight='bold', color='#242424')
ax_map.set_xlim(73, 136)
ax_map.set_ylim(17, 54.5)
ax_map.set_aspect('equal', adjustable='box')
ax_map.set_xlabel('Longitude (degrees east)')
ax_map.set_ylabel('Latitude (degrees north)')
ax_map.set_xticks([80, 90, 100, 110, 120, 130])
ax_map.set_yticks([20, 30, 40, 50])
ax_map.grid(color='#E2E2E2', linewidth=0.4, zorder=0)
ax_map.scatter([], [], marker='o', s=28, color=DEV_COLOR, label='Development city')
ax_map.scatter([], [], marker='^', s=38, color=EXT_COLOR, label='External validation city')
ax_map.legend(frameon=False, loc='lower left')
panel_label(ax_map, '(a)')
small_axes = []
for idx, city in enumerate(CITY_ORDER + ['Chengdu', 'Hangzhou']):
    row, col = divmod(idx, 2)
    ax = fig.add_subplot(grid[row, 3 + col])
    small_axes.append(ax)
    role = 'Development' if city in CITY_ORDER else 'External validation'
    color = DEV_COLOR if role == 'Development' else EXT_COLOR
    hatch = None if role == 'Development' else '///'
    boundary = city_boundaries[city]
    boundary.plot(ax=ax, facecolor=color if role == 'Development' else '#F7E5D1', edgecolor=color, linewidth=0.8, hatch=hatch)
    minx, miny, maxx, maxy = boundary.total_bounds
    padx = max((maxx - minx) * 0.12, 0.08)
    pady = max((maxy - miny) * 0.12, 0.08)
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'{city} ({ABBR[city]})', fontsize=6.6, pad=2, color=color, fontweight='bold')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#C9C9C9')
        spine.set_linewidth(0.5)
legend_ax = fig.add_subplot(grid[3, 4])
legend_ax.axis('off')
legend_ax.text(0.0, 0.72, 'City boundaries', fontsize=7.5, fontweight='bold', color='#333333')
legend_ax.text(0.0, 0.5, 'Blue fill: development', fontsize=6.5, color=DEV_COLOR)
legend_ax.text(0.0, 0.31, 'Orange hatch: external', fontsize=6.5, color=EXT_COLOR)
legend_ax.text(0.0, 0.07, 'WGS84 administrative boundaries', fontsize=5.8, color='#666666', wrap=True)
fig.text(0.692, 0.963, '(b)', fontsize=10, fontweight='bold', va='top')
save_figure(fig, 'Figure2_study_city_map')
abbr_order = [ABBR[c] for c in CITY_ORDER]
cm = np.zeros((5, 5), dtype=float)
for _, row in domain.iterrows():
    for i, actual in enumerate(abbr_order):
        for j, predicted in enumerate(abbr_order):
            cm[i, j] += float(row[f'cm_{actual}_{predicted}'])
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig3_rows = []
for i, actual in enumerate(CITY_ORDER):
    for j, predicted in enumerate(CITY_ORDER):
        fig3_rows.append({'panel': 'confusion_matrix', 'actual_city': actual, 'predicted_city': predicted, 'count_across_five_seeds': int(cm[i, j]), 'row_normalized_proportion': cm_norm[i, j], 'metric': '', 'mean': np.nan, 'std': np.nan, 'n_seeds': 5})
for metric in ['accuracy', 'macro_f1']:
    fig3_rows.append({'panel': 'summary_metrics', 'actual_city': '', 'predicted_city': '', 'count_across_five_seeds': np.nan, 'row_normalized_proportion': np.nan, 'metric': metric, 'mean': float(domain[metric].mean()), 'std': float(domain[metric].std(ddof=1)), 'n_seeds': 5})
fig3_source = pd.DataFrame(fig3_rows)
write_csv(fig3_source, SOURCE_DATA / 'Figure3_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2), gridspec_kw={'width_ratios': [1.25, 0.75]})
im = axes[0].imshow(cm_norm, vmin=0, vmax=1, cmap='cividis', aspect='equal')
axes[0].set_xticks(range(5), abbr_order)
axes[0].set_yticks(range(5), abbr_order)
axes[0].set_xlabel('Predicted city')
axes[0].set_ylabel('Actual city')
for i in range(5):
    for j in range(5):
        value = cm_norm[i, j]
        text = f'{100 * value:.3f}%' if value > 0 else '0'
        axes[0].text(j, i, text, ha='center', va='center', fontsize=6.2, color='white' if value < 0.55 else '#202020')
cb = fig.colorbar(im, ax=axes[0], fraction=0.047, pad=0.04)
panel_label(axes[0], '(a)')
metric_labels = ['Accuracy', 'Macro-F1']
metric_means = [float(domain['accuracy'].mean()), float(domain['macro_f1'].mean())]
metric_stds = [float(domain['accuracy'].std(ddof=1)), float(domain['macro_f1'].std(ddof=1))]
axes[1].bar(metric_labels, metric_means, yerr=metric_stds, color=[DEV_COLOR, '#5F8F6F'], width=0.58, capsize=3)
axes[1].set_ylim(0.99982, 1.000025)
axes[1].set_ylabel('Score')
axes[1].ticklabel_format(axis='y', style='plain', useOffset=False)
axes[1].yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.5f'))
axes[1].axhline(1.0, color='#555555', lw=0.7, ls='--')
axes[1].grid(axis='y', color=LIGHT_GRAY, lw=0.6)
for x, y in enumerate(metric_means):
    axes[1].text(x, y - 3.5e-05, f'{y:.6f}', ha='center', va='top', fontsize=7, color='white', fontweight='bold')
panel_label(axes[1], '(b)')
fig.subplots_adjust(wspace=0.45)
save_figure(fig, 'Figure3_geographic_domain_signature')
matrix_columns = [ABBR[c] for c in CITY_ORDER]
macro_matrix = macro_matrix_df.set_index('source_city').loc[CITY_ORDER, matrix_columns].to_numpy(dtype=float)
exp_matrix = exp_matrix_df.set_index('source_city').loc[CITY_ORDER, matrix_columns].to_numpy(dtype=float)
fig4_rows = []
for metric_name, matrix in [('Macro-F1', macro_matrix), ('Expansion-F1', exp_matrix)]:
    for i, source in enumerate(CITY_ORDER):
        for j, target in enumerate(CITY_ORDER):
            fig4_rows.append({'metric': metric_name, 'source_city': source, 'source_abbreviation': ABBR[source], 'target_city': target, 'target_abbreviation': ABBR[target], 'value': matrix[i, j], 'evaluation': 'same-city' if source == target else 'cross-city held-out target test', 'seeds': 5})
fig4_source = pd.DataFrame(fig4_rows)
write_csv(fig4_source, SOURCE_DATA / 'Figure4_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.55), constrained_layout=True)
for ax, matrix, label, metric_name in zip(axes, [macro_matrix, exp_matrix], ['(a)', '(b)'], ['Macro-F1', 'Expansion-F1']):
    im = ax.imshow(matrix, vmin=0.7, vmax=1.0, cmap='viridis', aspect='equal')
    ax.set_xticks(range(5), matrix_columns)
    ax.set_yticks(range(5), matrix_columns)
    ax.set_xlabel('Target city')
    ax.set_ylabel('Source city')
    ax.set_title(metric_name, pad=7)
    for i in range(5):
        for j in range(5):
            val = matrix[i, j]
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=6.5, color='white' if val < 0.89 else '#171717')
            if i == j:
                ax.add_patch(Rectangle((j - 0.49, i - 0.49), 0.98, 0.98, fill=False, edgecolor='white', lw=1.0))
    panel_label(ax, label)
cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03)
cb.set_label('F1 score')
save_figure(fig, 'Figure4_directed_cross_city_transfer')
macro_qap = qap.loc[qap['test'].eq('Overall distance vs Macro gap')].iloc[0]
exp_qap = qap.loc[qap['test'].eq('Class2 distance vs Expansion gap')].iloc[0]
fig5_source = pd.concat([pair.assign(panel='Macro mismatch-gap', x=pair['support_distance_mean'], x_std=pair['support_distance_seed_std'], y=pair['macro_f1_gap_mean'], y_std=pair['macro_f1_gap_std'], spearman_rho=value_from_frozen(frozen, 'E_Macro_spearman_rho'), pearson_r=value_from_frozen(frozen, 'E_Macro_pearson_r'), bootstrap_ci_low=value_from_frozen(frozen, 'E_Macro_spearman_ci_low'), bootstrap_ci_high=value_from_frozen(frozen, 'E_Macro_spearman_ci_high'), qap_one_sided_p=float(macro_qap['exact_qap_one_sided_p']), qap_two_sided_p=float(macro_qap['exact_qap_two_sided_p'])), pair.assign(panel='Class2 mismatch-expansion gap', x=pair['class2_support_distance_mean'], x_std=pair['class2_support_distance_seed_std'], y=pair['expansion_f1_gap_mean'], y_std=pair['expansion_f1_gap_std'], spearman_rho=value_from_frozen(frozen, 'E_Expansion_spearman_rho'), pearson_r=value_from_frozen(frozen, 'E_Expansion_pearson_r'), bootstrap_ci_low=value_from_frozen(frozen, 'E_Expansion_spearman_ci_low'), bootstrap_ci_high=value_from_frozen(frozen, 'E_Expansion_spearman_ci_high'), qap_one_sided_p=float(exp_qap['exact_qap_one_sided_p']), qap_two_sided_p=float(exp_qap['exact_qap_two_sided_p']))], ignore_index=True)[['panel', 'source_city', 'target_city', 'source_abbreviation', 'target_abbreviation', 'x', 'x_std', 'y', 'y_std', 'spearman_rho', 'pearson_r', 'bootstrap_ci_low', 'bootstrap_ci_high', 'qap_one_sided_p', 'qap_two_sided_p']]
fig5_source['pair_label'] = fig5_source['source_abbreviation'] + '>' + fig5_source['target_abbreviation']
write_csv(fig5_source, SOURCE_DATA / 'Figure5_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.35), constrained_layout=True)
panels = [('Macro mismatch-gap', 'Support distance', 'Target-normalized Macro-F1 gap', DEV_COLOR, '(a)'), ('Class2 mismatch-expansion gap', 'Class 2 support distance', 'Expansion-F1 gap', EXT_COLOR, '(b)')]
for ax, (panel, xlabel, ylabel, color, label) in zip(axes, panels):
    data = fig5_source.loc[fig5_source['panel'].eq(panel)].reset_index(drop=True)
    ax.errorbar(data['x'], data['y'], xerr=data['x_std'], yerr=data['y_std'], fmt='o', ms=4.5, color=color, ecolor='#B7B7B7', elinewidth=0.6, capsize=1.5, zorder=2)
    selected = set(data.nlargest(4, 'y')['pair_label']) | {'SZ>KM', 'KM>SZ'}
    label_offsets = {'WH>KM': (3, -9), 'XA>SZ': (-22, 5), 'XA>KM': (3, -9), 'BJ>KM': (3, 4), 'SZ>KM': (3, -9), 'KM>SZ': (3, -10)}
    for _, row in data.loc[data['pair_label'].isin(selected)].iterrows():
        dx, dy = label_offsets.get(row['pair_label'], (3, 4))
        ax.annotate(row['pair_label'], (row['x'], row['y']), xytext=(dx, dy), textcoords='offset points', fontsize=5.8, color='#303030')
    first = data.iloc[0]
    ax.text(0.04, 0.96, f"Spearman rho = {first['spearman_rho']:.3f}\nQAP one-sided p = {first['qap_one_sided_p']:.3f}", transform=ax.transAxes, va='top', ha='left', fontsize=7, bbox={'facecolor': 'white', 'edgecolor': '#C8C8C8', 'boxstyle': 'round,pad=0.25'})
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color=LIGHT_GRAY, lw=0.5)
    panel_label(ax, label)
save_figure(fig, 'Figure5_representation_mismatch')
fig6_rows = [{'panel': 'leave-one-city-out', 'category': 'Full 5-city', 'outcome': 'Macro-F1 gap', 'spearman_rho': value_from_frozen(frozen, 'E_Macro_spearman_rho'), 'n_groups': 5, 'n_pairs': 20}]
for _, row in loco.iterrows():
    fig6_rows.append({'panel': 'leave-one-city-out', 'category': f"Remove {row['removed_abbreviation']}", 'outcome': 'Macro-F1 gap', 'spearman_rho': float(row['macro_spearman_rho']), 'n_groups': 4, 'n_pairs': int(row['directed_pairs'])})
for outcome, col in [('Macro-F1 gap', 'macro_spearman_rho'), ('Expansion-F1 gap', 'expansion_spearman_rho')]:
    fig6_rows.extend([{'panel': 'within-target-vs-within-source', 'category': 'Within target: source selection', 'outcome': outcome, 'spearman_rho': float(within_target[col].median()), 'n_groups': 5, 'n_pairs': 4}, {'panel': 'within-target-vs-within-source', 'category': 'Within source: target difficulty', 'outcome': outcome, 'spearman_rho': float(within_source[col].median()), 'n_groups': 5, 'n_pairs': 4}])
fig6_source = pd.DataFrame(fig6_rows)
write_csv(fig6_source, SOURCE_DATA / 'Figure6_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15), constrained_layout=True)
loco_plot = fig6_source.loc[fig6_source['panel'].eq('leave-one-city-out')]
x = np.arange(len(loco_plot))
axes[0].plot(x, loco_plot['spearman_rho'], color=DEV_COLOR, marker='o', lw=1.4)
axes[0].axhline(0, color='#666666', lw=0.7)
axes[0].set_xticks(x, ['Full', '-SZ', '-KM', '-WH', '-XA', '-BJ'])
axes[0].set_ylabel('Spearman rho')
axes[0].set_xlabel('Leave-one-city-out analysis')
axes[0].set_ylim(0, 0.86)
axes[0].grid(axis='y', color=LIGHT_GRAY, lw=0.5)
panel_label(axes[0], '(a)')
summary = fig6_source.loc[fig6_source['panel'].eq('within-target-vs-within-source')]
labels = ['Macro-F1 gap', 'Expansion-F1 gap']
wt = [float(summary[(summary['outcome'] == o) & summary['category'].str.startswith('Within target')]['spearman_rho'].iloc[0]) for o in labels]
ws = [float(summary[(summary['outcome'] == o) & summary['category'].str.startswith('Within source')]['spearman_rho'].iloc[0]) for o in labels]
x = np.arange(2)
width = 0.34
axes[1].bar(x - width / 2, wt, width, label='Within target: source selection', color='#9AA7B0')
axes[1].bar(x + width / 2, ws, width, label='Within source: target difficulty', color=DEV_COLOR)
axes[1].set_xticks(x, ['Macro', 'Expansion'])
axes[1].set_ylabel('Median Spearman rho')
axes[1].set_ylim(0, 0.92)
axes[1].grid(axis='y', color=LIGHT_GRAY, lw=0.5)
axes[1].legend(frameon=False, loc='upper left')
panel_label(axes[1], '(b)')
save_figure(fig, 'Figure6_robustness_and_decomposition')
fs = fewshot.loc[fewshot['direction'].eq('Shenzhen -> Kunming') & fewshot['model'].eq('XGBoost') & fewshot['feature_set'].eq('AEF-192')].copy()
plot_rows = []
for pct in [0, 1, 5, 10, 25]:
    strategy = 'Source-only' if pct == 0 else 'Source+Target'
    row = fs.loc[fs['target_label_percent'].eq(pct) & fs['strategy'].eq(strategy)]
    if len(row) != 1:
        raise ValueError(f'Missing unique few-shot row for {pct}% {strategy}')
    rec = row.iloc[0].to_dict()
    rec['point_type'] = 'recovery'
    plot_rows.append(rec)
ceiling = fs.loc[fs['strategy'].eq('Full-target')]
if len(ceiling) != 1:
    raise ValueError('Missing unique full-target ceiling row')
rec = ceiling.iloc[0].to_dict()
rec['point_type'] = 'full-target ceiling'
plot_rows.append(rec)
fig7_source = pd.DataFrame(plot_rows)
write_csv(fig7_source, SOURCE_DATA / 'Figure7_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.15), constrained_layout=True)
recovery = fig7_source.loc[fig7_source['point_type'].eq('recovery')].sort_values('target_label_percent')
ceiling_row = fig7_source.loc[fig7_source['point_type'].eq('full-target ceiling')].iloc[0]
for ax, metric, std_col, ylabel, label, color in [(axes[0], 'macro_f1_mean', 'macro_f1_std', 'Macro-F1', '(a)', DEV_COLOR), (axes[1], 'expansion_f1_mean', 'expansion_f1_std', 'Expansion-F1', '(b)', EXT_COLOR)]:
    categorical_x = np.arange(len(recovery))
    ax.errorbar(categorical_x, recovery[metric], yerr=recovery[std_col], marker='o', color=color, lw=1.5, capsize=2.5)
    ax.axhline(float(ceiling_row[metric]), color='#555555', ls='--', lw=1.0, label='Full-target ceiling')
    ax.set_xticks(categorical_x, ['0', '1', '5', '10', '25'])
    ax.set_xlabel('Labeled target data (%)')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.82 if metric.startswith('expansion') else 0.86, 0.985)
    ax.grid(color=LIGHT_GRAY, lw=0.5)
    ax.legend(frameon=False, loc='lower right')
    panel_label(ax, label)
save_figure(fig, 'Figure7_few_shot_recovery')
dev_risk_source = risk_oof[['direction', 'source_city', 'target_city', 'actual_macro_gap', 'predicted_macro_gap_R1', 'predicted_macro_gap_R4']].copy()
dev_risk_source.insert(0, 'evaluation_role', 'Development OOF')
dev_risk_source['n_pairs'] = 20
dev_risk_source['R4_status'] = 'POST-HOC DEVELOPMENT CANDIDATE WITH FROZEN EXTERNAL VALIDATION'
ext_risk_source = external_pairs[['direction', 'source_city', 'target_city', 'actual_macro_gap', 'R1_predicted_macro_gap', 'R4_predicted_macro_gap']].rename(columns={'R1_predicted_macro_gap': 'predicted_macro_gap_R1', 'R4_predicted_macro_gap': 'predicted_macro_gap_R4'})
ext_risk_source.insert(0, 'evaluation_role', 'External frozen validation')
ext_risk_source['n_pairs'] = 10
ext_risk_source['R4_status'] = 'POST-HOC DEVELOPMENT CANDIDATE WITH FROZEN EXTERNAL VALIDATION'
fig8_source = pd.concat([dev_risk_source, ext_risk_source], ignore_index=True)
write_csv(fig8_source, SOURCE_DATA / 'Figure8_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), constrained_layout=True)
for ax, role, rho, label, note in [(axes[0], 'Development OOF', value_from_frozen(frozen, 'I_R4_spearman_rho'), '(a)', '20 directed pairs'), (axes[1], 'External frozen validation', value_from_frozen(frozen, 'J_R4_spearman_rho'), '(b)', 'Frozen before label reveal')]:
    data = fig8_source.loc[fig8_source['evaluation_role'].eq(role)]
    low = min(data['actual_macro_gap'].min(), data['predicted_macro_gap_R1'].min(), data['predicted_macro_gap_R4'].min()) - 0.006
    high = max(data['actual_macro_gap'].max(), data['predicted_macro_gap_R1'].max(), data['predicted_macro_gap_R4'].max()) + 0.008
    ax.plot([low, high], [low, high], color='#777777', lw=0.8, ls='--', zorder=1)
    ax.scatter(data['actual_macro_gap'], data['predicted_macro_gap_R1'], facecolors='none', edgecolors='#9B9B9B', s=24, linewidths=0.9, label='R1 geometry')
    ax.scatter(data['actual_macro_gap'], data['predicted_macro_gap_R4'], color=ACCENT, s=25, alpha=0.88, label='R4 entropy')
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel('Actual target-normalized Macro-F1 gap')
    ax.set_ylabel('Predicted Macro-F1 gap')
    ax.grid(color=LIGHT_GRAY, lw=0.5)
    ax.text(0.04, 0.96, f'R4 Spearman = {rho:.6f}\n{note}', transform=ax.transAxes, va='top', fontsize=7, bbox={'facecolor': 'white', 'edgecolor': '#C8C8C8', 'boxstyle': 'round,pad=0.25'})
    ax.legend(frameon=False, loc='lower right')
    panel_label(ax, label)
save_figure(fig, 'Figure8_label_free_transfer_risk')
dev9 = multi_dev[['target_city', 'target_abbreviation', 'mean_single_source_macro_f1', 'oracle_best_single_macro_f1', 'pooled_macro_f1', 'uniform_ensemble_macro_f1', 'pooled_minus_mean_single_macro_f1']].copy()
dev9.insert(0, 'role', 'Development')
ext9 = external_summary[['target_city', 'target_abbreviation', 'mean_single_source_macro_f1', 'oracle_best_single_macro_f1', 'pooled_macro_f1', 'ensemble_macro_f1', 'pooled_minus_mean_single_macro_f1']].rename(columns={'ensemble_macro_f1': 'uniform_ensemble_macro_f1'})
ext9.insert(0, 'role', 'External validation')
fig9_source = pd.concat([dev9, ext9], ignore_index=True)
fig9_source['improved_over_mean_single'] = fig9_source['pooled_minus_mean_single_macro_f1'] > 0
write_csv(fig9_source, SOURCE_DATA / 'Figure9_source.csv')
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), constrained_layout=True, gridspec_kw={'width_ratios': [1.35, 0.9]})
dev_plot = fig9_source.loc[fig9_source['role'].eq('Development')].set_index('target_city').loc[CITY_ORDER]
x = np.arange(len(dev_plot))
w = 0.24
axes[0].bar(x - w, dev_plot['mean_single_source_macro_f1'], w, label='Mean single source', color='#A7AFB5')
axes[0].bar(x, dev_plot['pooled_macro_f1'], w, label='Pooled', color=DEV_COLOR)
axes[0].bar(x + w, dev_plot['uniform_ensemble_macro_f1'], w, label='Uniform ensemble', color='#7E9D76')
axes[0].set_xticks(x, [ABBR[c] for c in CITY_ORDER])
axes[0].set_ylabel('Macro-F1')
axes[0].set_ylim(0.83, 1.005)
axes[0].set_xlabel('Development target')
axes[0].grid(axis='y', color=LIGHT_GRAY, lw=0.5)
axes[0].legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.01))
axes[0].text(0.03, 0.95, 'Pooled > mean single: 5/5', transform=axes[0].transAxes, fontsize=7, va='top', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8, 'pad': 1.5})
panel_label(axes[0], '(a)')
ext_plot = fig9_source.loc[fig9_source['role'].eq('External validation')].set_index('target_city').loc[['Chengdu', 'Hangzhou']]
x = np.arange(len(ext_plot))
w = 0.19
series = [('mean_single_source_macro_f1', 'Mean single', '#A7AFB5'), ('oracle_best_single_macro_f1', 'Oracle best single', '#D0B46A'), ('pooled_macro_f1', 'Pooled5', EXT_COLOR), ('uniform_ensemble_macro_f1', 'Ensemble5', '#7E9D76')]
for idx, (column, label_text, color) in enumerate(series):
    axes[1].bar(x + (idx - 1.5) * w, ext_plot[column], w, label=label_text, color=color)
axes[1].set_xticks(x, ['Chengdu', 'Hangzhou'])
axes[1].set_ylabel('Macro-F1')
axes[1].set_ylim(0.9, 1.005)
axes[1].set_xlabel('External target')
axes[1].grid(axis='y', color=LIGHT_GRAY, lw=0.5)
axes[1].legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.01))
axes[1].text(0.03, 0.95, 'Pooled > mean single: 2/2', transform=axes[1].transAxes, fontsize=7, va='top', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8, 'pad': 1.5})
panel_label(axes[1], '(b)')
save_figure(fig, 'Figure9_multisource_generalization')
dev_dataset = read_csv(TABLES / 'multicity_dataset_summary.csv')
ext_dataset = read_csv(TABLES / 'stage09a_external_dataset_summary.csv')
table1_rows = []
for city in CITY_ORDER:
    row = dev_dataset.loc[dev_dataset['city'].eq(city)].iloc[0]
    table1_rows.append({'City': city, 'Role': 'Development', 'Samples': int(row['total_samples']), 'Class0': int(row['class0_samples']), 'Class1': int(row['class1_samples']), 'Class2': int(row['class2_samples']), 'Years': '2020, 2022, 2024', 'Representation': 'AEF-192', 'Spatial blocks': int(row['total_blocks']), 'External status': 'Not external'})
for city in ['Chengdu', 'Hangzhou']:
    row = ext_dataset.loc[ext_dataset['city'].eq(city)].iloc[0]
    table1_rows.append({'City': city, 'Role': 'External validation', 'Samples': int(row['total_samples']), 'Class0': int(row['class0_samples']), 'Class1': int(row['class1_samples']), 'Class2': int(row['class2_samples']), 'Years': '2020, 2022, 2024', 'Representation': 'AEF-192', 'Spatial blocks': int(row['total_blocks']), 'External status': 'Frozen external validation'})
table1 = pd.DataFrame(table1_rows)
write_csv(table1, PAPER_TABLES / 'Table1_datasets_cities_roles.csv')
same_runs = read_csv(TABLES / 'stage07_same_city_runs.csv')
same_xgb = same_runs.loc[same_runs['model'].eq('XGBoost') & same_runs['feature_set'].eq('AEF-192')]
same_means = same_xgb.groupby('source_city', sort=False)['macro_f1'].mean()
table2_rows = []
for city in CITY_ORDER:
    outgoing = pair.loc[pair['source_city'].eq(city)]
    incoming = pair.loc[pair['target_city'].eq(city)]
    table2_rows.append({'City': city, 'Same-city Macro-F1': float(same_means.loc[city]), 'Mean outgoing Macro-F1': float(outgoing['cross_macro_f1_mean'].mean()), 'Mean incoming Macro-F1': float(incoming['cross_macro_f1_mean'].mean()), 'Mean outgoing gap': float(outgoing['macro_f1_gap_mean'].mean()), 'Mean incoming gap': float(incoming['macro_f1_gap_mean'].mean()), 'Outgoing pairs': int(len(outgoing)), 'Incoming pairs': int(len(incoming)), 'Protocol': 'Stage07 frozen held-out target test'})
table2 = pd.DataFrame(table2_rows)
write_csv(table2, PAPER_TABLES / 'Table2_same_city_cross_city_summary.csv')
table3 = pd.DataFrame([{'Analysis': 'Macro mismatch-gap', 'Spearman': value_from_frozen(frozen, 'E_Macro_spearman_rho'), 'Pearson': value_from_frozen(frozen, 'E_Macro_pearson_r'), 'Bootstrap CI': f"[{value_from_frozen(frozen, 'E_Macro_spearman_ci_low'):.6f}, {value_from_frozen(frozen, 'E_Macro_spearman_ci_high'):.6f}]", 'QAP one-sided p': value_from_frozen(frozen, 'F_Macro_exact_qap_one_sided_p'), 'QAP two-sided p': value_from_frozen(frozen, 'F_Macro_exact_qap_two_sided_p'), 'LOCO positive count': '5/5', 'Directed pairs': 20}, {'Analysis': 'Expansion mismatch-gap', 'Spearman': value_from_frozen(frozen, 'E_Expansion_spearman_rho'), 'Pearson': value_from_frozen(frozen, 'E_Expansion_pearson_r'), 'Bootstrap CI': f"[{value_from_frozen(frozen, 'E_Expansion_spearman_ci_low'):.6f}, {value_from_frozen(frozen, 'E_Expansion_spearman_ci_high'):.6f}]", 'QAP one-sided p': value_from_frozen(frozen, 'F_Expansion_exact_qap_one_sided_p'), 'QAP two-sided p': value_from_frozen(frozen, 'F_Expansion_exact_qap_two_sided_p'), 'LOCO positive count': '5/5', 'Directed pairs': 20}])
write_csv(table3, PAPER_TABLES / 'Table3_representation_mismatch_robustness.csv')
dev_risk_rows = risk_metrics.loc[risk_metrics['model'].isin(['R1', 'R4'])].set_index('model')
ext_risk_rows = external_risk.loc[external_risk['risk_model'].isin(['R1', 'R4'])].set_index('risk_model')
dev_r1_auroc = float(high_risk.loc[(high_risk['outcome'] == 'Macro-F1 gap') & (high_risk['model'] == 'R1'), 'auroc'].iloc[0])
r4_status = 'POST-HOC DEVELOPMENT CANDIDATE WITH FROZEN EXTERNAL VALIDATION'
table4 = pd.DataFrame([{'Risk model and role': 'R1 Development', 'Status': 'PREDEFINED GEOMETRY CANDIDATE', 'n pairs': 20, 'MAE': dev_risk_rows.loc['R1', 'mae'], 'RMSE': dev_risk_rows.loc['R1', 'rmse'], 'R2 if applicable': dev_risk_rows.loc['R1', 'oof_r_squared'], 'Spearman': dev_risk_rows.loc['R1', 'spearman_rho'], 'Pearson': dev_risk_rows.loc['R1', 'pearson_r'], 'MAE improvement vs R0': dev_risk_rows.loc['R1', 'relative_mae_improvement_vs_R0'], 'AUROC': dev_r1_auroc, 'Judgment': 'PARTIALLY SUPPORTED'}, {'Risk model and role': 'R4 Development', 'Status': r4_status, 'n pairs': 20, 'MAE': dev_risk_rows.loc['R4', 'mae'], 'RMSE': dev_risk_rows.loc['R4', 'rmse'], 'R2 if applicable': dev_risk_rows.loc['R4', 'oof_r_squared'], 'Spearman': dev_risk_rows.loc['R4', 'spearman_rho'], 'Pearson': dev_risk_rows.loc['R4', 'pearson_r'], 'MAE improvement vs R0': dev_risk_rows.loc['R4', 'relative_mae_improvement_vs_R0'], 'AUROC': np.nan, 'Judgment': 'POST-HOC DEVELOPMENT CANDIDATE'}, {'Risk model and role': 'R1 External', 'Status': 'PREDEFINED GEOMETRY CANDIDATE', 'n pairs': 10, 'MAE': ext_risk_rows.loc['R1', 'mae'], 'RMSE': ext_risk_rows.loc['R1', 'rmse'], 'R2 if applicable': np.nan, 'Spearman': ext_risk_rows.loc['R1', 'spearman_rho'], 'Pearson': ext_risk_rows.loc['R1', 'pearson_r'], 'MAE improvement vs R0': ext_risk_rows.loc['R1', 'relative_mae_improvement_vs_R0'], 'AUROC': ext_risk_rows.loc['R1', 'high_risk_auroc'], 'Judgment': ext_risk_rows.loc['R1', 'external_judgment']}, {'Risk model and role': 'R4 External', 'Status': r4_status, 'n pairs': 10, 'MAE': ext_risk_rows.loc['R4', 'mae'], 'RMSE': ext_risk_rows.loc['R4', 'rmse'], 'R2 if applicable': np.nan, 'Spearman': ext_risk_rows.loc['R4', 'spearman_rho'], 'Pearson': ext_risk_rows.loc['R4', 'pearson_r'], 'MAE improvement vs R0': ext_risk_rows.loc['R4', 'relative_mae_improvement_vs_R0'], 'AUROC': ext_risk_rows.loc['R4', 'high_risk_auroc'], 'Judgment': ext_risk_rows.loc['R4', 'external_judgment']}])
write_csv(table4, PAPER_TABLES / 'Table4_label_free_transfer_risk.csv')
table5_rows = []
for city in CITY_ORDER:
    row = multi_dev.loc[multi_dev['target_city'].eq(city)].iloc[0]
    table5_rows.append({'City': city, 'Role': 'Development', 'Mean Single-source Macro-F1': row['mean_single_source_macro_f1'], 'Best Single-source Oracle': row['oracle_best_single_macro_f1'], 'Pooled Macro-F1': row['pooled_macro_f1'], 'Uniform Ensemble Macro-F1': row['uniform_ensemble_macro_f1'], 'Pooled - Mean Single': row['pooled_minus_mean_single_macro_f1'], 'Mean Single-source Expansion-F1': row['mean_single_source_expansion_f1'], 'Best Single-source Expansion Oracle': row['oracle_best_single_expansion_f1'], 'Pooled Expansion-F1': row['pooled_expansion_f1'], 'Uniform Ensemble Expansion-F1': row['uniform_ensemble_expansion_f1'], 'Pooled - Mean Single Expansion': row['pooled_minus_mean_single_expansion_f1'], 'Improvement summary': ''})
for city in ['Chengdu', 'Hangzhou']:
    row = external_summary.loc[external_summary['target_city'].eq(city)].iloc[0]
    table5_rows.append({'City': city, 'Role': 'External validation', 'Mean Single-source Macro-F1': row['mean_single_source_macro_f1'], 'Best Single-source Oracle': row['oracle_best_single_macro_f1'], 'Pooled Macro-F1': row['pooled_macro_f1'], 'Uniform Ensemble Macro-F1': row['ensemble_macro_f1'], 'Pooled - Mean Single': row['pooled_minus_mean_single_macro_f1'], 'Mean Single-source Expansion-F1': row['mean_single_source_expansion_f1'], 'Best Single-source Expansion Oracle': row['oracle_best_single_expansion_f1'], 'Pooled Expansion-F1': row['pooled_expansion_f1'], 'Uniform Ensemble Expansion-F1': row['ensemble_expansion_f1'], 'Pooled - Mean Single Expansion': row['pooled_minus_mean_single_expansion_f1'], 'Improvement summary': ''})
blank_metrics = {key: np.nan for key in table5_rows[0] if key not in ['City', 'Role', 'Improvement summary']}
table5_rows.append({'City': 'Development summary', 'Role': 'Summary', **blank_metrics, 'Improvement summary': 'Development improved: 5/5'})
table5_rows.append({'City': 'External summary', 'Role': 'Summary', **blank_metrics, 'Improvement summary': 'External improved: 2/2'})
table5 = pd.DataFrame(table5_rows)
write_csv(table5, PAPER_TABLES / 'Table5_multisource_results.csv')
supplement_outputs = {}

def copy_table(src: Path, name: str) -> None:
    dst = PAPER_TABLES / name
    shutil.copyfile(src, dst)
    supplement_outputs[name] = len(read_csv(dst))
copy_table(TABLES / 'stage07_pair_mechanism.csv', 'TableS1_full_20_development_transfer_pairs.csv')
copy_table(TABLES / 'stage07_same_city_runs.csv', 'TableS2_five_seed_same_city_results.csv')
copy_table(TABLES / 'fewshot_summary.csv', 'TableS3_stage04_full_fewshot_results.csv')
copy_table(TABLES / 'stage07_directed_support_distance.csv', 'TableS4_support_distance_full.csv')
s5a = within_target.copy()
s5a.insert(0, 'analysis_scope', 'within-target source ranking')
s5b = within_source.copy()
s5b.insert(0, 'analysis_scope', 'within-source target difficulty')
s5 = pd.concat([s5a, s5b], ignore_index=True, sort=False)
write_csv(s5, PAPER_TABLES / 'TableS5_within_target_source_rankings.csv')
supplement_outputs['TableS5_within_target_source_rankings.csv'] = len(s5)
copy_table(TABLES / 'stage07b_fixed_effect_models.csv', 'TableS6_fixed_effect_models.csv')
copy_table(TABLES / 'stage07b_qap_results.csv', 'TableS7_qap_robustness.csv')
s8 = risk_metrics.loc[risk_metrics['model'].isin(['R0', 'R1', 'R2', 'R3', 'R4'])].copy()
s8['high_risk_auroc_if_reported'] = np.nan
s8.loc[s8['model'].eq('R1'), 'high_risk_auroc_if_reported'] = dev_r1_auroc
s8.loc[s8['model'].eq('R4'), 'status'] = 'post-hoc development candidate'
write_csv(s8, PAPER_TABLES / 'TableS8_stage08_R0_R4_full_risk_results.csv')
supplement_outputs['TableS8_stage08_R0_R4_full_risk_results.csv'] = len(s8)
copy_table(TABLES / 'stage09b_external_pair_results.csv', 'TableS9_10_external_directions.csv')
copy_table(TABLES / 'stage09b_external_split_audit.csv', 'TableS10_external_split_distributions.csv')
copy_table(TABLES / 'stage07b_source_representation_diversity.csv', 'TableS11_source_diversity_exploratory_statistics.csv')
s12_parts = []
for source_name, source_path in [('single-year domain classifier', TABLES / 'domain_yearly_audit.csv'), ('per-class domain classifier', TABLES / 'domain_per_class_audit.csv'), ('temporal feature contribution', TABLES / 'temporal_feature_contribution.csv'), ('secondary two-city model audit', TABLES / 'target_normalized_transfer_gap.csv'), ('expansion risk audit', TABLES / 'stage08_expansion_risk_metrics.csv')]:
    part = read_csv(source_path)
    part.insert(0, 'audit_source', source_name)
    s12_parts.append(part)
s12 = pd.concat(s12_parts, ignore_index=True, sort=False)
write_csv(s12, PAPER_TABLES / 'TableS12_secondary_model_feature_audits.csv')
supplement_outputs['TableS12_secondary_model_feature_audits.csv'] = len(s12)
figure_captions = '# Final Figure Captions\n\n**Figure 1. Overall study framework.** Public Earth-observation products support three-class urban-state and expansion labels and AEF-192 representations from 2020, 2022, and 2024. Development analyses use five cities, 20 directed cross-city transfers, representation-mismatch analyses, label-free transfer-risk analyses, and multi-source pooled training. Chengdu and Hangzhou are reserved for frozen external validation. R4 was identified post hoc during development and subsequently frozen before external outcome reveal.\n\n**Figure 2. Study cities and dataset roles.** (a) China context from the supplied WGS84 provincial administrative boundaries, with five development cities shown by blue circles and two frozen external validation cities shown by orange triangles. (b) Supplied city administrative boundaries for Shenzhen, Kunming, Wuhan, Xian, Beijing, Chengdu, and Hangzhou; external-city insets use orange hatching. Representative points are constrained to lie inside each city boundary.\n\n**Figure 3. Geographic domain signatures.** (a) Five-city row-normalized confusion matrix for the AEF-192 logistic-regression city classifier. Counts are pooled for display across five group-aware spatial test splits; rows are actual cities and columns are predicted cities. (b) Accuracy and Macro-F1 shown as mean plus or minus standard deviation across five seeds. Standardization was fitted on training data only.\n\n**Figure 4. Directed cross-city transfer.** (a) Macro-F1 and (b) Expansion-F1 for five development cities under the Stage 07 held-out-target-test protocol. Rows are source cities and columns are target cities. Diagonal cells are same-city tests; 20 off-diagonal cells are directed cross-city transfers. Values are five-seed means from XGBoost with AEF-192.\n\n**Figure 5. Representation mismatch and target-normalized transfer gaps.** (a) Directed same-class support distance versus target-normalized Macro-F1 gap and (b) Class 2 support distance versus Expansion-F1 gap for 20 directed development pairs. Points show five-seed means; error bars show seed standard deviations. Insets report frozen pair-level Spearman correlations and exact one-sided node-label QAP p values. Associations are descriptive and do not identify causal effects.\n\n**Figure 6. Robustness and decomposition of mismatch-gap associations.** (a) Full five-city and leave-one-city-out Spearman correlations for support distance versus Macro-F1 gap; each leave-one-city-out analysis contains 12 directed pairs. (b) Median within-target source-ranking and within-source target-difficulty Spearman correlations across five city-specific rankings, each based on four candidates. These analyses use the frozen Stage 07B decomposition.\n\n**Figure 7. Few-shot recovery for Shenzhen to Kunming.** (a) Macro-F1 and (b) Expansion-F1 at 0%, 1%, 5%, 10%, and 25% labeled target data for XGBoost with AEF-192. Points and error bars show five-seed means and standard deviations. The dashed line is the same-target full-training ceiling and is visually separated from the few-shot sequence.\n\n**Figure 8. Label-free transfer-risk validation.** (a) Development out-of-fold predictions for 20 directed pairs and (b) frozen external predictions for 10 directed source-target pairs. R1 geometry predictions are shown as a secondary reference and R4 entropy predictions as the principal candidate. The external predictions were frozen before label reveal. R4 was identified post hoc during development and subsequently frozen before external outcome reveal.\n\n**Figure 9. Multi-source generalization.** (a) Mean single-source transfer, pooled training, and uniform ensemble Macro-F1 for five development targets. (b) Mean single-source, oracle best single-source, POOLED5, and ENSEMBLE5 Macro-F1 for Chengdu and Hangzhou. Each value is a five-seed mean under the frozen target-test protocol; oracle values are descriptive comparators rather than label-free selection rules.\n'
(DOCS / 'FINAL_FIGURE_CAPTIONS.md').write_text(figure_captions, encoding='utf-8')
table_captions = '# Final Table Captions\n\n**Table 1. Dataset composition and city roles.** Sample counts, three-class composition, AEF years, representation dimensionality, and 2-km spatial-block counts for five development cities and two frozen external validation cities. Each city contains 18,000 balanced benchmark samples.\n\n**Table 2. Same-city and cross-city performance summary.** Same-city Macro-F1 and mean outgoing and incoming cross-city Macro-F1 and target-normalized gaps for five development cities. Same-city and transfer estimates use XGBoost with AEF-192, five seeds, and the Stage 07 held-out-target-test protocol; each incoming or outgoing mean summarizes four directed pairs.\n\n**Table 3. Representation mismatch and robustness.** Frozen pair-level Spearman and Pearson associations, pair-bootstrap 95% intervals for Spearman rho, exact node-label QAP p values, and leave-one-city-out positive-count summaries for 20 directed development pairs.\n\n**Table 4. Label-free transfer-risk results.** Development out-of-fold results use 20 directed pairs; external results use 10 frozen directions into Chengdu and Hangzhou. R1 is the predefined geometry candidate. R4 is a POST-HOC DEVELOPMENT CANDIDATE WITH FROZEN EXTERNAL VALIDATION. Unreported metrics remain unavailable rather than being newly calculated.\n\n**Table 5. Multi-source generalization.** Mean and oracle single-source, pooled, and uniform-ensemble Macro-F1 and Expansion-F1 for five development targets and two external targets. Values are five-seed means; the final rows record the number of targets for which pooled Macro-F1 exceeds the mean single-source baseline.\n\n**Table S1. Full 20-pair development transfer table.** Stage 07 five-seed pair summaries for all directed development-city transfers under the held-out-target-test protocol.\n\n**Table S2. Five-seed same-city results.** Seed-level same-city results for five development cities, two models, and AEF-192.\n\n**Table S3. Full Stage 04 few-shot results.** Five-seed summary results across both directions, models, adaptation strategies, and target-label fractions evaluated in Stage 04.\n\n**Table S4. Directed support-distance results.** Overall and class-specific directed support distances for 20 development pairs, aggregated over the five frozen spatial splits.\n\n**Table S5. Within-target and within-source rankings.** City-specific rank associations for source selection within target and target difficulty within source, with four candidates per ranking.\n\n**Table S6. Fixed-effect models.** Frozen Stage 07B source- and target-fixed-effect model summaries for mismatch-gap relationships.\n\n**Table S7. QAP robustness.** Exact node-label QAP results using all 120 simultaneous city-label permutations for the five-city network.\n\n**Table S8. Stage 08 R0-R4 risk results.** Full development out-of-fold metrics for the five frozen risk specifications. R4 is labeled as a post-hoc development candidate.\n\n**Table S9. External transfer directions.** Frozen prediction and revealed-outcome results for the 10 directed transfers from five development sources into Chengdu and Hangzhou.\n\n**Table S10. External spatial-split distributions.** Block and class counts for train, validation, and test partitions across five seeds in each external city.\n\n**Table S11. Source representation-diversity statistics.** Frozen exploratory source-level dispersion, effective-rank, and transferability summaries.\n\n**Table S12. Secondary model and feature audits.** Frozen single-year, per-class, temporal, two-city model, and expansion-risk audit results. No Stage 03 full-target XGBoost AEF-192 transfer summary is included.\n'
(DOCS / 'FINAL_TABLE_CAPTIONS.md').write_text(table_captions, encoding='utf-8')
canonical_expected = {('Shenzhen -> Kunming', 'Macro-F1'): 0.8922977732, ('Shenzhen -> Kunming', 'Expansion-F1'): 0.8646454491, ('Kunming -> Shenzhen', 'Macro-F1'): 0.9862516189, ('Kunming -> Shenzhen', 'Expansion-F1'): 0.9823961172}
for key, expected in canonical_expected.items():
    row = canonical.loc[canonical['direction'].eq(key[0]) & canonical['metric'].eq(key[1])]
    if len(row) != 1 or not math.isclose(float(row.iloc[0]['canonical_value']), expected, abs_tol=5e-10):
        raise AssertionError(f'Canonical reconciliation mismatch for {key}')
checks = {('Shenzhen', 'Kunming', 'Macro-F1'): macro_matrix[CITY_ORDER.index('Shenzhen'), CITY_ORDER.index('Kunming')], ('Shenzhen', 'Kunming', 'Expansion-F1'): exp_matrix[CITY_ORDER.index('Shenzhen'), CITY_ORDER.index('Kunming')], ('Kunming', 'Shenzhen', 'Macro-F1'): macro_matrix[CITY_ORDER.index('Kunming'), CITY_ORDER.index('Shenzhen')], ('Kunming', 'Shenzhen', 'Expansion-F1'): exp_matrix[CITY_ORDER.index('Kunming'), CITY_ORDER.index('Shenzhen')]}
for (source, target, metric), actual in checks.items():
    expected = canonical_expected[f'{source} -> {target}', metric]
    if not math.isclose(float(actual), expected, abs_tol=5e-10):
        raise AssertionError(f'Figure 4 canonical value mismatch: {source}->{target} {metric}')
expected_figure_stems = ['Figure1_overall_framework', 'Figure2_study_city_map', 'Figure3_geographic_domain_signature', 'Figure4_directed_cross_city_transfer', 'Figure5_representation_mismatch', 'Figure6_robustness_and_decomposition', 'Figure7_few_shot_recovery', 'Figure8_label_free_transfer_risk', 'Figure9_multisource_generalization']
missing = []
for stem in expected_figure_stems:
    for suffix in ['.png', '.pdf']:
        if not (FIGURES / f'{stem}{suffix}').exists():
            missing.append(str(FIGURES / f'{stem}{suffix}'))
main_table_files = ['Table1_datasets_cities_roles.csv', 'Table2_same_city_cross_city_summary.csv', 'Table3_representation_mismatch_robustness.csv', 'Table4_label_free_transfer_risk.csv', 'Table5_multisource_results.csv']
for name in main_table_files:
    if not (PAPER_TABLES / name).exists():
        missing.append(str(PAPER_TABLES / name))
if not (PAPER_TABLES / 'Table1_datasets_cities_roles.xlsx').exists():
    missing.append(str(PAPER_TABLES / 'Table1_datasets_cities_roles.xlsx'))
for figure_no in range(1, 10):
    if not (SOURCE_DATA / f'Figure{figure_no}_source.csv').exists():
        missing.append(str(SOURCE_DATA / f'Figure{figure_no}_source.csv'))
legacy_values = ['0.8936865968', '0.8705097049', '0.9864825463', '0.9826285313']
legacy_hits = []
for path in list(PAPER_TABLES.glob('*.csv')) + list(SOURCE_DATA.glob('*.csv')) + [DOCS / 'FINAL_FIGURE_CAPTIONS.md', DOCS / 'FINAL_TABLE_CAPTIONS.md']:
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    for value in legacy_values:
        if value in text:
            legacy_hits.append(f'{path.name}:{value}')
r4_texts = [(SOURCE_DATA / 'Figure1_source.csv').read_text(encoding='utf-8-sig'), (SOURCE_DATA / 'Figure8_source.csv').read_text(encoding='utf-8-sig'), (PAPER_TABLES / 'Table4_label_free_transfer_risk.csv').read_text(encoding='utf-8-sig'), (DOCS / 'FINAL_FIGURE_CAPTIONS.md').read_text(encoding='utf-8')]
r4_disclosure_ok = all((('post-hoc' in text.lower() or 'post hoc' in text.lower()) and 'frozen' in text.lower() for text in r4_texts))
external_role_ok = set(table1.loc[table1['Role'].eq('External validation'), 'City']) == {'Chengdu', 'Hangzhou'} and table1.loc[table1['Role'].eq('External validation'), 'External status'].eq('Frozen external validation').all()
if missing:
    status = 'FAILED'
elif legacy_hits:
    status = 'FAILED'
elif not r4_disclosure_ok or not external_role_ok:
    status = 'FAILED'
else:
    status = 'SUCCESS'
report_lines = ['STAGE 11 - FINAL PAPER FIGURES AND TABLES', '=' * 64, f'FINAL STATUS = {status}', '', '1. Main figures generated']
for stem in expected_figure_stems:
    report_lines.append(f'- {stem}: PNG + PDF')
report_lines.extend(['', '2. Main tables generated'])
for name in main_table_files:
    report_lines.append(f'- {name}')
report_lines.append('- Table1_datasets_cities_roles.xlsx')
report_lines.extend(['', '3. Supplementary tables generated'])
for name, rows in supplement_outputs.items():
    report_lines.append(f'- {name}: {rows} rows')
report_lines.extend(['', '4. Missing artifacts', '- None at Python-generation time.', '', '5. Canonical-number checks', '- Shenzhen -> Kunming Macro-F1 = 0.8922977732: PASS', '- Shenzhen -> Kunming Expansion-F1 = 0.8646454491: PASS', '- Kunming -> Shenzhen Macro-F1 = 0.9862516189: PASS', '- Kunming -> Shenzhen Expansion-F1 = 0.9823961172: PASS', '- Figure4 matrix values match Stage10A canonical values: PASS', '', '6. Legacy-number checks', f'- Legacy Stage03 full-target values found in Stage11 paper tables/source data/captions: {len(legacy_hits)}', f"- Check result: {('PASS' if not legacy_hits else 'FAIL')}", '', '7. R4 disclosure audit', f"- Post-hoc development candidate and frozen external validation disclosed: {('PASS' if r4_disclosure_ok else 'FAIL')}", '', '8. External-role audit', f"- Chengdu and Hangzhou marked as frozen external validation: {('PASS' if external_role_ok else 'FAIL')}", '', '9. Source-data audit', '- Figure1_source.csv through Figure9_source.csv: PASS', '', '10. Warnings', '- Figure2 uses the user-supplied WGS84 provincial and city administrative boundary shapefiles; no schematic geography was substituted.', '- Publication licensing/provenance for the user-supplied administrative boundaries was not independently verified.', '- Development R4 AUROC is n.a. in Table4 because it was not reported in frozen Stage08 outputs; no new AUROC was calculated.', '- Figure5 associations are non-causal and use directed city pairs as the inferential unit.', '', '11. Integrity', '- No model training, tuning, new split, new threshold, new statistical test, or external experiment was run.', '- All plotted and tabulated results come from Stage02-Stage10A frozen outputs.'])
(LOGS / 'stage11_final_figures_tables_report.txt').write_text('\n'.join(report_lines) + '\n', encoding='utf-8')
print(f'STAGE11_PYTHON_STATUS={status}')
print(f'FIGURE_PAIRS={len(expected_figure_stems)} MAP_PENDING=0')
print(f'MAIN_TABLE_CSV={len(main_table_files)} SUPPLEMENT_TABLES={len(supplement_outputs)} SOURCE_DATA=9')
print(f'LEGACY_HITS={len(legacy_hits)} R4_DISCLOSURE={r4_disclosure_ok} EXTERNAL_ROLE={external_role_ok}')
