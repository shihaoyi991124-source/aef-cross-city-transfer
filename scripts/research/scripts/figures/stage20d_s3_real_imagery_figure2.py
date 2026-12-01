# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage 20D-S3: verify real Sentinel-2 exports and render Figure 2 candidates.

This script is deliberately fail-closed. It uses the frozen 6 x 6 km windows,
never trains a model, never changes an existing paper figure, and never invents
missing imagery or labels.

Preview-only QA:
    CONFIGURED_LOCAL_PATH scripts/figures/stage20d_s3_real_imagery_figure2.py --previews-only

Final candidates after visual review of the four previews:
    CONFIGURED_LOCAL_PATH scripts/figures/stage20d_s3_real_imagery_figure2.py --full
"""
from __future__ import annotations
import os
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import Window, from_bounds
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'outputs/figures/STAGE20D_S2_REAL_IMAGERY/input'
OUT = ROOT / 'outputs/figures/STAGE20D_S3_FIGURE2_CANDIDATES'
META = INPUT / 'S2SR_RGB_Stage20D_S2_metadata.csv'
WINDOWS_CSV = ROOT / 'outputs/manuscript/figure2_spatial_window_selection.csv'
LOCATOR_POINTS = ROOT / 'outputs/paper/source_data/Figure2_study_area_v2_source.csv'
NATURAL_EARTH = ROOT / 'data/reference/ne_10m_admin_1_states_provinces_v5.1.1.zip'
NE_SHA256 = 'EFC59726337323058F9446210ADC96673179CD344E053666EE3D28CB58BA2B05'
SAMPLE_FILES = {'Shenzhen': ROOT / 'data/processed/Shenzhen_AEF_195D.parquet', 'Kunming': ROOT / 'data/processed/Kunming_AEF_195D.parquet'}
EXPECTED = {'Shenzhen': {'crs': 'EPSG:32650', 'bounds': (198000, 2510000, 204000, 2516000), 'counts': {0: 145, 1: 151, 2: 296}}, 'Kunming': {'crs': 'EPSG:32648', 'bounds': (300000, 2792000, 306000, 2798000), 'counts': {0: 45, 1: 60, 2: 71}}}
YEARS = (2020, 2024)
DISPLAY_MIN, DISPLAY_MAX, GAMMA = (0.02, 0.3, 1.0)
EXPECTED_TRANSFORM = {city: (10.0, 0.0, float(v['bounds'][0]), 0.0, -10.0, float(v['bounds'][3])) for city, v in EXPECTED.items()}
DEV, EXT = ('#0072B2', '#D55E00')
INK, MUTED, GRID = ('#25343B', '#5C6A70', '#DDE4E7')
CLASS_COLORS = {0: '#009E73', 1: '#0072B2', 2: '#D55E00'}
CLASS_MARKERS = {0: 'o', 1: 's', 2: '^'}
CLASS_NAMES = {0: 'Stable Non-built', 1: 'Stable Built', 2: 'Strict Expansion'}
LOCATOR_VIEW = (101.4, 121.2, 22.0, 41.4)
LOCATOR_OFFSETS = {'Shenzhen': (-6, 9), 'Kunming': (8, 8), 'Wuhan': (7, 6), 'Xian': (-8, 8), 'Beijing': (-31, -7), 'Chengdu': (7, -9), 'Hangzhou': (-34, -10)}
SKILL_SCRIPTS = Path('external_inputs/scripts')
sys.path.insert(0, str(SKILL_SCRIPTS))
from export_figure import export_figure
from setup_style import setup_style
from visual_qa import audit_layout
from layout_tools import add_panel_labels

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest().upper()

def configure_style() -> None:
    setup_style(journal='general', lang='en', use_sciplots=False, constrained_layout=False)
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 7.2, 'axes.titlesize': 7.6, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4, 'legend.fontsize': 6.8, 'axes.linewidth': 0.55, 'xtick.major.width': 0.55, 'ytick.major.width': 0.55, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

def parse_transform(value: str) -> tuple[float, ...]:
    return tuple((float(x) for x in str(value).split('|')))

def integer_window(bounds: tuple[int, int, int, int], transform) -> Window:
    w = from_bounds(*bounds, transform=transform)
    vals = (w.col_off, w.row_off, w.width, w.height)
    rounded = tuple((round(v) for v in vals))
    if not np.allclose(vals, rounded, atol=1e-08, rtol=0):
        raise ValueError(f'Frozen bounds do not fall on the raster grid: {vals}')
    return Window(*rounded)

def validate_metadata() -> pd.DataFrame:
    if not META.exists():
        raise FileNotFoundError(META)
    meta = pd.read_csv(META)
    if len(meta) != 4:
        raise ValueError(f'Expected four metadata rows, found {len(meta)}')
    keys = set(zip(meta.city, meta.year.astype(int)))
    expected_keys = {(c, y) for c in EXPECTED for y in YEARS}
    if keys != expected_keys:
        raise ValueError(f'Metadata city/year mismatch: {keys} != {expected_keys}')
    if not meta.dataset_id.eq('COPERNICUS/S2_SR_HARMONIZED').all():
        raise ValueError('Unexpected imagery dataset ID')
    if not meta.cloud_dataset_id.eq('COPERNICUS/S2_CLOUD_PROBABILITY').all():
        raise ValueError('Unexpected cloud-probability dataset ID')
    if not meta.rgb_bands.eq('B4|B3|B2').all() or not meta.rgb_units.eq('reflectance').all():
        raise ValueError('RGB band/unit metadata mismatch')
    if not np.allclose(meta.reflectance_multiplier.astype(float), 0.0001):
        raise ValueError('Reflectance multiplier metadata mismatch')
    if not np.allclose(meta.fixed_display_min.astype(float), DISPLAY_MIN):
        raise ValueError('Fixed display minimum changed')
    if not np.allclose(meta.fixed_display_max.astype(float), DISPLAY_MAX):
        raise ValueError('Fixed display maximum changed')
    if not np.allclose(meta.fixed_display_gamma.astype(float), GAMMA):
        raise ValueError('Fixed display gamma changed')
    for row in meta.itertuples(index=False):
        city, year = (row.city, int(row.year))
        if row.crs != EXPECTED[city]['crs']:
            raise ValueError(f'Metadata CRS mismatch: {city} {year}')
        if (int(row.xmin), int(row.ymin), int(row.xmax), int(row.ymax)) != EXPECTED[city]['bounds']:
            raise ValueError(f'Metadata bounds mismatch: {city} {year}')
        if parse_transform(row.crs_transform) != EXPECTED_TRANSFORM[city]:
            raise ValueError(f'Metadata grid mismatch: {city} {year}')
        if int(row.width_pixels) != 600 or int(row.height_pixels) != 600 or int(row.pixel_metres) != 10:
            raise ValueError(f'Metadata dimensions/resolution mismatch: {city} {year}')
        dates = str(row.scene_dates).split('|')
        ids = str(row.scene_ids).split('|')
        if len(dates) != int(row.scene_count_matched) or len(ids) != int(row.scene_count_matched):
            raise ValueError(f'Scene inventory length mismatch: {city} {year}')
        start, end = (pd.Timestamp(row.start_inclusive), pd.Timestamp(row.end_exclusive))
        parsed = pd.to_datetime(pd.Series(dates))
        if not ((parsed >= start) & (parsed < end)).all():
            raise ValueError(f'Out-of-window scene date: {city} {year}')
    return meta.sort_values(['city', 'year']).reset_index(drop=True)

def resolve_rasters(meta: pd.DataFrame) -> dict[tuple[str, int], Path]:
    tifs = sorted(INPUT.glob('*.tif')) + sorted(INPUT.glob('*.tiff'))
    if len(tifs) != 4:
        raise ValueError(f'Expected four GeoTIFF inputs, found {len(tifs)}: {[p.name for p in tifs]}')
    by_stem = {p.stem: p for p in tifs}
    resolved = {}
    for row in meta.itertuples(index=False):
        p = by_stem.get(str(row.export_prefix))
        if p is None:
            raise FileNotFoundError(f'No GeoTIFF matches metadata export_prefix={row.export_prefix}')
        resolved[row.city, int(row.year)] = p
    if len(set(resolved.values())) != 4:
        raise ValueError('Metadata does not identify four distinct GeoTIFFs')
    return resolved

def load_samples() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rows, data = ([], {})
    frozen = pd.read_csv(WINDOWS_CSV).set_index('city')
    for city, path in SAMPLE_FILES.items():
        d = pd.read_parquet(path, columns=['sample_id', 'class', 'longitude', 'latitude', 'utm_x', 'utm_y'])
        if len(d) != 18000 or d.isna().any().any() or (not d.sample_id.is_unique):
            raise ValueError(f'Invalid frozen sample inventory: {city}')
        if d['class'].value_counts().sort_index().to_dict() != {0: 6000, 1: 6000, 2: 6000}:
            raise ValueError(f'Frozen class balance changed: {city}')
        tr = Transformer.from_crs('EPSG:4326', EXPECTED[city]['crs'], always_xy=True)
        x, y = tr.transform(d.longitude.to_numpy(), d.latitude.to_numpy())
        residual = np.hypot(x - d.utm_x.to_numpy(), y - d.utm_y.to_numpy())
        if not np.allclose(residual, 0, atol=1e-06):
            raise ValueError(f'Stored/projected coordinate mismatch: {city}')
        xmin, ymin, xmax, ymax = EXPECTED[city]['bounds']
        sub = d.loc[d.utm_x.ge(xmin) & d.utm_x.lt(xmax) & d.utm_y.ge(ymin) & d.utm_y.lt(ymax)].copy()
        counts = sub['class'].value_counts().sort_index().to_dict()
        if counts != EXPECTED[city]['counts']:
            raise ValueError(f'Window sample counts changed: {city}: {counts}')
        w = frozen.loc[city]
        if (int(w.xmin), int(w.ymin), int(w.xmax), int(w.ymax)) != EXPECTED[city]['bounds']:
            raise ValueError(f'Frozen window table changed: {city}')
        sub['x_km'] = (sub.utm_x - xmin) / 1000
        sub['y_km'] = (sub.utm_y - ymin) / 1000
        data[city] = sub
        rows.append({'city': city, 'source_rows': len(d), 'unique_sample_ids': d.sample_id.nunique(), 'duplicate_sample_ids': int(d.sample_id.duplicated().sum()), 'missing_values': int(d.isna().sum().sum()), 'coordinate_reprojection_max_error_m': float(residual.max()), 'window_total': len(sub), 'class_0': counts[0], 'class_1': counts[1], 'class_2': counts[2]})
    return (data, pd.DataFrame(rows))

def read_and_validate_rasters(meta: pd.DataFrame, paths: dict[tuple[str, int], Path]):
    arrays, records = ({}, [])
    for row in meta.itertuples(index=False):
        city, year = (row.city, int(row.year))
        path = paths[city, year]
        expected_bounds = EXPECTED[city]['bounds']
        with rasterio.open(path) as ds:
            if ds.driver != 'GTiff' or ds.count != 4:
                raise ValueError(f'Expected four-band GeoTIFF: {path.name}')
            if tuple(ds.descriptions) != ('red', 'green', 'blue', 'n_valid'):
                raise ValueError(f'Band descriptions changed: {path.name}: {ds.descriptions}')
            if ds.crs is None or ds.crs.to_string() != EXPECTED[city]['crs']:
                raise ValueError(f'Raster CRS mismatch: {path.name}: {ds.crs}')
            if ds.nodata != -9999 or ds.res != (10.0, 10.0) or set(ds.dtypes) != {'float32'}:
                raise ValueError(f'Raster nodata/resolution/dtype mismatch: {path.name}')
            db = tuple((float(v) for v in ds.bounds))
            xmin, ymin, xmax, ymax = expected_bounds
            if db[0] > xmin or db[1] > ymin or db[2] < xmax or (db[3] < ymax):
                raise ValueError(f'Raster does not cover frozen window: {path.name}: {db}')
            window = integer_window(expected_bounds, ds.transform)
            arr = ds.read(window=window, masked=False)
            used_transform = ds.window_transform(window)
            if arr.shape != (4, 600, 600):
                raise ValueError(f'Frozen-window array is not 4x600x600: {path.name}: {arr.shape}')
            if not np.allclose(tuple(used_transform)[:6], EXPECTED_TRANSFORM[city], atol=0, rtol=0):
                raise ValueError(f'Cropped transform mismatch: {path.name}: {used_transform}')
            original_shape = f'{ds.height}x{ds.width}'
            original_bounds = '|'.join((f'{x:.1f}' for x in db))
            crop = f'row={int(window.row_off)},col={int(window.col_off)},height={int(window.height)},width={int(window.width)}'
            descriptions = '|'.join(ds.descriptions)
        rgb, n_valid = (arr[:3], arr[3])
        valid = np.all(np.isfinite(rgb), axis=0) & np.all(rgb != -9999, axis=0) & (n_valid > 0)
        if not valid.any():
            raise ValueError(f'No valid RGB pixels: {path.name}')
        vals = rgb[:, valid]
        nv = n_valid[valid]
        if np.nanmin(vals) < 0 or not np.allclose(nv, np.rint(nv)):
            raise ValueError(f'Unexpected reflectance/observation-count content: {path.name}')
        actual_fraction = float(valid.mean())
        if abs(actual_fraction - float(row.valid_pixel_fraction)) > 1 / 360000 + 1e-12:
            raise ValueError(f'Metadata valid fraction differs from frozen-window raster: {path.name}')
        arrays[city, year] = {'rgb': rgb, 'n_valid': n_valid, 'valid': valid}
        records.append({'city': city, 'year': year, 'file': path.name, 'sha256': sha256(path), 'crs': EXPECTED[city]['crs'], 'original_shape_hw': original_shape, 'original_bounds': original_bounds, 'original_transform': '|'.join(map(str, tuple(ds.transform)[:6])), 'crop_to_frozen_window': crop, 'used_shape_hw': '600x600', 'used_bounds': '|'.join(map(str, expected_bounds)), 'used_transform': '|'.join(map(str, EXPECTED_TRANSFORM[city])), 'resolution_m': 10, 'band_count': 4, 'band_descriptions': descriptions, 'nodata': -9999, 'valid_pixel_fraction_metadata': float(row.valid_pixel_fraction), 'valid_pixel_fraction_actual': actual_fraction, 'valid_pixels': int(valid.sum()), 'nodata_pixels': int((~valid).sum()), 'reflectance_min': float(vals.min()), 'reflectance_p01': float(np.percentile(vals, 1)), 'reflectance_median': float(np.median(vals)), 'reflectance_p99': float(np.percentile(vals, 99)), 'reflectance_max': float(vals.max()), 'display_below_min_fraction': float((vals < DISPLAY_MIN).mean()), 'display_above_max_fraction': float((vals > DISPLAY_MAX).mean()), 'n_valid_min': float(nv.min()), 'n_valid_p01': float(np.percentile(nv, 1)), 'n_valid_median': float(np.median(nv)), 'n_valid_p99': float(np.percentile(nv, 99)), 'n_valid_max': float(nv.max()), 'scene_count_raw': int(row.scene_count_raw), 'scene_count_matched': int(row.scene_count_matched)})
    for city in EXPECTED:
        a, b = (arrays[city, 2020], arrays[city, 2024])
        if a['rgb'].shape != b['rgb'].shape:
            raise ValueError(f'Temporal grid shape mismatch: {city}')
    return (arrays, pd.DataFrame(records).sort_values(['city', 'year']).reset_index(drop=True))

def rgb_display(item) -> np.ndarray:
    rgb = np.moveaxis(item['rgb'], 0, -1).astype(float)
    shown = np.clip((rgb - DISPLAY_MIN) / (DISPLAY_MAX - DISPLAY_MIN), 0, 1)
    shown = np.power(shown, 1 / GAMMA)
    shown[~item['valid']] = 0.82
    return shown

def style_map_axes(ax, *, show_x: bool, show_y: bool) -> None:
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([0, 3, 6])
    ax.set_yticks([0, 3, 6])
    ax.set_xlabel('Easting within window (km)' if show_x else '')
    ax.set_ylabel('Northing within window (km)' if show_y else '')
    ax.tick_params(labelbottom=show_x, labelleft=show_y, colors=INK)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color('#6E7A80')

def add_scale_bar(ax, x0=4.45, y0=0.33, length=1.0) -> None:
    ax.plot([x0, x0 + length], [y0, y0], color='white', lw=3.1, zorder=20, solid_capstyle='butt')
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.05, zorder=21, solid_capstyle='butt')
    ax.plot([x0, x0], [y0 - 0.08, y0 + 0.08], color=INK, lw=0.8, zorder=21)
    ax.plot([x0 + length, x0 + length], [y0 - 0.08, y0 + 0.08], color=INK, lw=0.8, zorder=21)
    ax.text(x0 + length / 2, y0 + 0.14, '1 km', ha='center', va='bottom', fontsize=5.8, color=INK, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.76, 'pad': 0.15}, zorder=21)

def add_north(ax) -> None:
    ax.annotate('N', xy=(0.48, 5.62), xytext=(0.48, 5.05), ha='center', va='bottom', fontsize=6.2, color=INK, arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 0.7}, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.72, 'pad': 0.1}, zorder=22)

def draw_rgb(ax, item, *, title: str, show_x: bool, show_y: bool, north: bool=False) -> None:
    ax.imshow(rgb_display(item), extent=(0, 6, 0, 6), origin='upper', interpolation='nearest', zorder=0)
    style_map_axes(ax, show_x=show_x, show_y=show_y)
    add_scale_bar(ax)
    if north:
        add_north(ax)
    ax.set_title(title, loc='left', color=INK, pad=4.5, fontweight='semibold')

def draw_samples(ax, data: pd.DataFrame, classes=(0, 1, 2), expansion_only=False) -> None:
    for k in classes:
        part = data[data['class'].eq(k)]
        if expansion_only:
            ax.scatter(part.x_km, part.y_km, s=5.2, marker='^', facecolors='none', edgecolors=CLASS_COLORS[2], linewidths=0.32, alpha=0.58, zorder=12, rasterized=False)
        else:
            sizes = {0: 5.0, 1: 5.4, 2: 6.5}
            ax.scatter(part.x_km, part.y_km, s=sizes[k], marker=CLASS_MARKERS[k], c=CLASS_COLORS[k], edgecolors='white', linewidths=0.22, alpha=0.58 if k != 2 else 0.64, zorder=10 + k, rasterized=False)

def load_locator():
    if sha256(NATURAL_EARTH) != NE_SHA256:
        raise ValueError('Natural Earth archive SHA-256 changed')
    with zipfile.ZipFile(NATURAL_EARTH) as zf:
        version = zf.read('ne_10m_admin_1_states_provinces.VERSION.txt').decode().strip()
    if version != '5.1.1':
        raise ValueError(f'Natural Earth version changed: {version}')
    adm = gpd.read_file('zip://' + str(NATURAL_EARTH))
    china = adm.loc[adm.adm0_a3.eq('CHN')]
    if len(china) != 32 or china.crs is None or china.crs.to_epsg() != 4326:
        raise ValueError('Natural Earth China ADM1 geometry invariant failed')
    points = pd.read_csv(LOCATOR_POINTS)
    if list(points.City) != ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing', 'Chengdu', 'Hangzhou']:
        raise ValueError('Frozen locator city order changed')
    return (china, points)

def draw_locator(ax, china, points, title='Seven-city locator') -> None:
    xmin, xmax, ymin, ymax = LOCATOR_VIEW
    china.cx[xmin:xmax, ymin:ymax].boundary.plot(ax=ax, color='#AAB6BB', linewidth=0.42, zorder=1)
    for row in points.itertuples(index=False):
        external = row.Role == 'External validation'
        color, marker = (EXT, 'D') if external else (DEV, 'o')
        ax.scatter(row.Longitude, row.Latitude, s=30, marker=marker, facecolor='white', edgecolor=color, linewidth=1.05, zorder=4)
        ox, oy = LOCATOR_OFFSETS[row.City]
        ax.annotate("Xi'an" if row.City == 'Xian' else row.City, (row.Longitude, row.Latitude), xytext=(ox, oy), textcoords='offset points', fontsize=6.2, color=color, ha='center' if ox < 0 else 'left', va='center', zorder=5, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.86, 'pad': 0.15})
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(1 / np.cos(np.deg2rad(31.5)))
    ax.set_xticks([104, 110, 116, 120])
    ax.set_yticks([24, 30, 36, 40])
    ax.set_xticklabels([f'{x}°E' for x in [104, 110, 116, 120]])
    ax.set_yticklabels([f'{y}°N' for y in [24, 30, 36, 40]])
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.grid(color=GRID, lw=0.35, zorder=0)
    ax.set_title(title, loc='left', color=INK, pad=4.5, fontweight='semibold')
    return [Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor=DEV, linestyle='none', markersize=5, label='Development (5)'), Line2D([], [], marker='D', markerfacecolor='white', markeredgecolor=EXT, linestyle='none', markersize=4.7, label='External target (2)')]

def add_panel_ids(fig, axes) -> None:
    texts = add_panel_labels(fig, axes=axes, style='ieee', fontsize=7.7, x_offset_pt=2.5, y_offset_pt=-3.0, ha='left', va='top', color=INK)
    for t in texts:
        t.set_bbox({'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.82, 'pad': 0.25})
        t.set_zorder(30)

def render_preview(city: str, year: int, item) -> Path:
    fig, ax = plt.subplots(figsize=(3.25, 3.35), constrained_layout=True)
    draw_rgb(ax, item, title=f'{city} · {year} Q4 true color', show_x=True, show_y=True, north=True)
    ax.text(0.02, -0.145, 'Fixed display: 0.02-0.30 reflectance; gamma 1.0', transform=ax.transAxes, fontsize=6.0, color=MUTED, ha='left')
    path = OUT / f'RGB_preview_{city}_{year}.png'
    fig.savefig(path, dpi=350, facecolor='white', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    return path

def make_candidate_a(arrays, samples, china, points):
    fig = plt.figure(figsize=(7.48, 4.95), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, width_ratios=[1.05, 1, 1, 1], height_ratios=[1, 1, 0.17])
    ax_loc = fig.add_subplot(gs[:2, 0])
    axes = [ax_loc]
    locator_handles = draw_locator(ax_loc, china, points)
    local_axes = []
    for row, city in enumerate(('Shenzhen', 'Kunming')):
        ax20 = fig.add_subplot(gs[row, 1])
        ax24 = fig.add_subplot(gs[row, 2])
        axov = fig.add_subplot(gs[row, 3])
        local_axes.extend([ax20, ax24, axov])
        axes.extend([ax20, ax24, axov])
        show_x = row == 1
        draw_rgb(ax20, arrays[city, 2020], title=f'{city} · 2020 true color', show_x=show_x, show_y=True, north=True)
        draw_rgb(ax24, arrays[city, 2024], title=f'{city} · 2024 true color', show_x=show_x, show_y=False)
        draw_rgb(axov, arrays[city, 2024], title='Sampled consensus classes', show_x=show_x, show_y=False)
        draw_samples(axov, samples[city])
        ax20.text(0.03, 0.03, EXPECTED[city]['crs'], transform=ax20.transAxes, fontsize=5.6, color=INK, ha='left', va='bottom', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.76, 'pad': 0.15}, zorder=22)
    loc_leg_ax = fig.add_subplot(gs[2, 0])
    loc_leg_ax.axis('off')
    loc_leg_ax.legend(handles=locator_handles, loc='center', ncol=1, frameon=False, fontsize=6.2, labelspacing=0.15, handletextpad=0.35, borderpad=0)
    leg_ax = fig.add_subplot(gs[2, 1:])
    leg_ax.axis('off')
    handles = [Line2D([], [], marker=CLASS_MARKERS[k], linestyle='none', color=CLASS_COLORS[k], markeredgecolor='white', markeredgewidth=0.4, markersize=5.2, label=f'{CLASS_NAMES[k]} (Class {k})') for k in (0, 1, 2)]
    leg_ax.legend(handles=handles, loc='center', ncol=3, frameon=False, columnspacing=1.25, handletextpad=0.35)
    add_panel_ids(fig, axes)
    issues = audit_layout(fig)
    return (fig, issues)

def make_candidate_b(arrays, samples, china, points):
    fig = plt.figure(figsize=(7.48, 5.15), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.02, 1, 1], height_ratios=[1, 1, 0.17])
    ax_loc = fig.add_subplot(gs[:2, 0])
    axes = [ax_loc]
    locator_handles = draw_locator(ax_loc, china, points)
    for row, city in enumerate(('Shenzhen', 'Kunming')):
        for col, year in enumerate(YEARS, start=1):
            ax = fig.add_subplot(gs[row, col])
            axes.append(ax)
            draw_rgb(ax, arrays[city, year], title=f'{city} · {year} true color', show_x=row == 1, show_y=col == 1, north=col == 1)
            draw_samples(ax, samples[city].loc[samples[city]['class'].eq(2)], classes=(2,), expansion_only=True)
            if col == 1:
                ax.text(0.03, 0.03, EXPECTED[city]['crs'], transform=ax.transAxes, fontsize=5.8, color=INK, ha='left', va='bottom', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.76, 'pad': 0.15}, zorder=22)
    loc_leg_ax = fig.add_subplot(gs[2, 0])
    loc_leg_ax.axis('off')
    loc_leg_ax.legend(handles=locator_handles, loc='center', ncol=1, frameon=False, fontsize=6.2, labelspacing=0.15, handletextpad=0.35, borderpad=0)
    leg_ax = fig.add_subplot(gs[2, 1:])
    leg_ax.axis('off')
    handle = Line2D([], [], marker='^', linestyle='none', markerfacecolor='none', markeredgecolor=CLASS_COLORS[2], markersize=5.5, label='All frozen Strict Expansion samples (same locations in both years)')
    leg_ax.legend(handles=[handle], loc='center', frameon=False)
    add_panel_ids(fig, axes)
    issues = audit_layout(fig)
    return (fig, issues)
CAPTIONS = '# Stage 20D-S3 candidate captions\n\n## Candidate A - seven panels\n\n**Figure 2. Study-area context, matched Sentinel-2 imagery, and sampled consensus classes.** (a) Locations of the five development cities and two external evaluation targets on the Natural Earth 5.1.1 first-order administrative background; city markers are coordinate-wise medians of the frozen benchmark samples and do not represent administrative boundaries. (b, c) Shenzhen and (e, f) Kunming Sentinel-2 SR Harmonized Q4 median true-color composites for 2020 and 2024 (B4/B3/B2; 10 m), shown with one fixed 0.02-0.30 reflectance stretch and gamma 1.0. Each within-city pair uses the same pre-specified 6 x 6 km window and pixel grid. Panels (d) and (g) overlay all frozen public-product consensus samples on the corresponding 2024 RGB context: stable non-built (Class 0), stable built (Class 1), and strict expansion (Class 2). Class 2 denotes consensus non-built in 2020 and built in 2024; no 2022 state is implied. The RGB composites provide spatial context, whereas the overlaid points are sampled consensus labels, not independent ground truth, a wall-to-wall land-cover map, or model predictions. The windows were selected before imagery acquisition to contain all three sample classes and are not claimed to be statistically representative.\n\n## Candidate B - five panels\n\n**Figure 2. Study-area context and matched Sentinel-2 temporal imagery.** (a) Locations of the five development cities and two external evaluation targets on the Natural Earth 5.1.1 first-order administrative background; city markers are coordinate-wise medians of the frozen benchmark samples and do not represent administrative boundaries. Matched 6 x 6 km Sentinel-2 SR Harmonized Q4 median true-color composites (B4/B3/B2; 10 m) are shown for Shenzhen in (b) 2020 and (c) 2024 and for Kunming in (d) 2020 and (e) 2024, using a common 0.02-0.30 reflectance stretch and gamma 1.0. Open triangles show all frozen Strict Expansion sample locations in both years, not a visually or performance-selected subset. These public-product consensus samples denote non-built in 2020 and built in 2024, but they are neither independent ground truth nor continuous mapped expansion. The true-color imagery supplies geographic context and does not by itself validate labels or model accuracy; the pre-specified windows are not claimed to be statistically representative.\n'

def write_input_manifest(paths: dict[tuple[str, int], Path]) -> None:
    items = [('GEE metadata', META), ('Frozen window table', WINDOWS_CSV), ('Natural Earth ADM1 5.1.1', NATURAL_EARTH), ('Frozen locator points', LOCATOR_POINTS), ('Shenzhen frozen samples', SAMPLE_FILES['Shenzhen']), ('Kunming frozen samples', SAMPLE_FILES['Kunming'])]
    items += [(f'Sentinel-2 {c} {y}', p) for (c, y), p in sorted(paths.items())]
    rows = [{'role': role, 'path': str(path.relative_to(ROOT)), 'size_bytes': path.stat().st_size, 'sha256': sha256(path)} for role, path in items]
    pd.DataFrame(rows).to_csv(OUT / 'input_sha256_manifest.csv', index=False)

def write_output_manifest() -> None:
    paths = sorted((p for p in OUT.iterdir() if p.is_file() and p.name != 'output_manifest.csv'))
    rows = [{'file': p.name, 'size_bytes': p.stat().st_size, 'sha256': sha256(p)} for p in paths]
    pd.DataFrame(rows).to_csv(OUT / 'output_manifest.csv', index=False)

def write_layout_qa(all_issues: dict[str, list[tuple[str, str]]]) -> None:
    lines = []
    for name, issues in all_issues.items():
        if not issues:
            lines.append(f'{name}: PASS - no glyph, clipping, or tick-overlap issue detected')
        else:
            lines.append(f'{name}: ' + '; '.join((f'{sev}: {msg}' for sev, msg in issues)))
    (OUT / 'programmatic_layout_qa.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if any((sev == 'FAIL' for issues in all_issues.values() for sev, _ in issues)):
        raise RuntimeError('Programmatic layout QA found a FAIL; see programmatic_layout_qa.txt')

def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--previews-only', action='store_true')
    group.add_argument('--full', action='store_true')
    args = parser.parse_args()
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = validate_metadata()
    paths = resolve_rasters(meta)
    samples, sample_qa = load_samples()
    arrays, raster_qa = read_and_validate_rasters(meta, paths)
    write_input_manifest(paths)
    sample_qa.to_csv(OUT / 'sample_point_qa.csv', index=False)
    raster_qa.to_csv(OUT / 'raster_qa.csv', index=False)
    (OUT / 'captions.md').write_text(CAPTIONS, encoding='utf-8')
    preview_paths = [render_preview(city, year, arrays[city, year]) for city in ('Shenzhen', 'Kunming') for year in YEARS]
    result = {'mode': 'previews-only', 'previews': [str(p) for p in preview_paths]}
    if args.full:
        china, points = load_locator()
        fig_a, qa_a = make_candidate_a(arrays, samples, china, points)
        fig_b, qa_b = make_candidate_b(arrays, samples, china, points)
        write_layout_qa({'Candidate A': qa_a, 'Candidate B': qa_b})
        base_a = OUT / 'Figure2_A_seven_panel'
        base_b = OUT / 'Figure2_B_five_panel'
        paths_a = export_figure(fig_a, str(base_a), formats=['png', 'pdf'], dpi=400, size_inches=(7.48, 4.95), tight=False)
        paths_b = export_figure(fig_b, str(base_b), formats=['png', 'pdf'], dpi=400, size_inches=(7.48, 5.15), tight=False)
        plt.close(fig_a)
        plt.close(fig_b)
        result.update({'mode': 'full', 'candidate_a': paths_a, 'candidate_b': paths_b})
    write_output_manifest()
    (OUT / 'run_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    write_output_manifest()
    print(json.dumps(result, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
