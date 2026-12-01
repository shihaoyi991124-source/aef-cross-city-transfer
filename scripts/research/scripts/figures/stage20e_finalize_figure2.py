# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage 20E: finalize the selected Stage20D-S3 Figure 2 B candidate.

This script is intentionally limited to layout and readability.  It reloads and
revalidates the exact Stage20D-S3 Sentinel-2 rasters, fixed windows, frozen
sample coordinates, and Natural Earth locator data.  It neither trains a model
nor changes pixels, labels, sample membership, or geographic windows.
"""
from __future__ import annotations
import os
import hashlib
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import stage20d_s3_real_imagery_figure2 as s3
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/figures/STAGE20E_FIGURE2_FINAL'
BASE = OUT / 'Figure2_B_final_candidate'
CAPTION = 'Figure 2. Study-area context and matched Sentinel-2 temporal imagery. (a) Locations of the five development cities and two external evaluation targets on the Natural Earth 5.1.1 first-order administrative background; city markers are coordinate-wise medians of frozen benchmark samples and do not represent administrative boundaries. Matched 6 x 6 km Sentinel-2 SR Harmonized Q4 median true-color composites (B4/B3/B2; 10 m spatial resolution) are shown for Shenzhen in (b) 2020 and (c) 2024 and for Kunming in (d) 2020 and (e) 2024. Each city uses an identical spatial window and pixel grid across years, with a common 0.02-0.30 reflectance stretch and gamma 1.0. Orange open triangles mark all frozen 2020-2024 Strict Expansion sampled-consensus-label locations in both years; their appearance in the 2020 panels does not mean that expansion had already occurred in 2020. Strict Expansion denotes public-product consensus non-built in 2020 and built in 2024. These are sampled labels only, not independent ground truth, wall-to-wall labels, or full-area model predictions. True-color imagery supplies geographic context and does not by itself validate labels or model accuracy.'

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest().upper()

def make_final(arrays, samples, china, points):
    fig = plt.figure(figsize=(7.48, 4.92), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.04, 1.04], height_ratios=[1, 1, 0.145], wspace=0.035, hspace=0.035)
    ax_locator = fig.add_subplot(gs[:2, 0])
    axes = [ax_locator]
    locator_handles = s3.draw_locator(ax_locator, china, points, title='Seven-city study area')
    panel_specs = [(0, 1, 'Shenzhen', 2020, 'Shenzhen | 2020 Q4'), (0, 2, 'Shenzhen', 2024, 'Shenzhen | 2024 Q4'), (1, 1, 'Kunming', 2020, 'Kunming | 2020 Q4'), (1, 2, 'Kunming', 2024, 'Kunming | 2024 Q4')]
    for row, col, city, year, title in panel_specs:
        ax = fig.add_subplot(gs[row, col])
        axes.append(ax)
        s3.draw_rgb(ax, arrays[city, year], title=title, show_x=row == 1, show_y=col == 1, north=col == 1)
        expansion = samples[city].loc[samples[city]['class'].eq(2)]
        ax.scatter(expansion.x_km, expansion.y_km, s=4.8, marker='^', facecolors='none', edgecolors=s3.CLASS_COLORS[2], linewidths=0.34, alpha=0.62, zorder=12, rasterized=False)
        if col == 1:
            ax.text(0.03, 0.03, s3.EXPECTED[city]['crs'], transform=ax.transAxes, fontsize=5.8, color=s3.INK, ha='left', va='bottom', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.78, 'pad': 0.15}, zorder=22)
    loc_legend_ax = fig.add_subplot(gs[2, 0])
    loc_legend_ax.axis('off')
    loc_legend_ax.legend(handles=locator_handles, loc='center', ncol=1, frameon=False, fontsize=6.15, labelspacing=0.12, handletextpad=0.35, borderpad=0)
    expansion_legend_ax = fig.add_subplot(gs[2, 1:])
    expansion_legend_ax.axis('off')
    expansion_handle = Line2D([], [], marker='^', linestyle='none', markerfacecolor='none', markeredgecolor=s3.CLASS_COLORS[2], markeredgewidth=0.7, markersize=5.4, label='2020-2024 Strict Expansion sample locations (not expansion already present in 2020)')
    expansion_legend_ax.legend(handles=[expansion_handle], loc='center', frameon=False, fontsize=6.45, handletextpad=0.45, borderpad=0)
    s3.add_panel_ids(fig, axes)
    return (fig, s3.audit_layout(fig))

def input_manifest(raster_paths: dict[tuple[str, int], Path]) -> pd.DataFrame:
    inputs = [('Stage20D-S3 source script', Path(s3.__file__).resolve()), ('GEE metadata', s3.META), ('Frozen window table', s3.WINDOWS_CSV), ('Natural Earth ADM1 5.1.1', s3.NATURAL_EARTH), ('Frozen locator points', s3.LOCATOR_POINTS), ('Shenzhen frozen samples', s3.SAMPLE_FILES['Shenzhen']), ('Kunming frozen samples', s3.SAMPLE_FILES['Kunming'])]
    inputs.extend(((f'Sentinel-2 {city} {year}', path) for (city, year), path in sorted(raster_paths.items())))
    return pd.DataFrame([{'role': role, 'path': str(path.relative_to(ROOT)), 'size_bytes': path.stat().st_size, 'sha256': sha256(path)} for role, path in inputs])

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    s3.configure_style()
    meta = s3.validate_metadata()
    raster_paths = s3.resolve_rasters(meta)
    samples, sample_qa = s3.load_samples()
    arrays, raster_qa = s3.read_and_validate_rasters(meta, raster_paths)
    china, points = s3.load_locator()
    fig, issues = make_final(arrays, samples, china, points)
    outputs = s3.export_figure(fig, str(BASE), formats=['png', 'pdf'], dpi=400, size_inches=(7.48, 4.92), tight=False)
    plt.close(fig)
    fail = [message for severity, message in issues if severity == 'FAIL']
    (OUT / 'programmatic_layout_qa.txt').write_text('PASS - no programmatic layout issues detected\n' if not issues else '\n'.join((f'{severity}: {message}' for severity, message in issues)) + '\n', encoding='utf-8')
    if fail:
        raise RuntimeError('Figure layout QA failed: ' + '; '.join(fail))
    input_manifest(raster_paths).to_csv(OUT / 'input_sha256_manifest.csv', index=False)
    sample_qa.to_csv(OUT / 'sample_point_qa.csv', index=False)
    raster_qa.to_csv(OUT / 'raster_qa.csv', index=False)
    (OUT / 'Figure2_B_final_caption.txt').write_text(CAPTION + '\n', encoding='utf-8')
    qa = {'status': 'PASS', 'source_candidate': 'Stage20D-S3 Figure2_B_five_panel', 'scientific_content_change': 0, 'window_change': 0, 'raster_pixel_change': 0, 'label_or_sample_membership_change': 0, 'model_prediction_added': 0, 'figure_size_inches': [7.48, 4.92], 'dpi_png': 400, 'fixed_windows': {city: s3.EXPECTED[city]['bounds'] for city in s3.EXPECTED}, 'strict_expansion_samples': {city: int(samples[city]['class'].eq(2).sum()) for city in samples}, 'legend_clarifies_2020_interpretation': True, 'outputs': outputs}
    (OUT / 'figure2_final_qa.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')
    manifest_paths = sorted((p for p in OUT.iterdir() if p.is_file() and p.name != 'output_manifest.csv'))
    pd.DataFrame([{'file': p.name, 'size_bytes': p.stat().st_size, 'sha256': sha256(p)} for p in manifest_paths]).to_csv(OUT / 'output_manifest.csv', index=False)
    print(json.dumps(qa, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
