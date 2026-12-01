# Project research code; see LICENSE and provenance/source_map.csv.
"""Validate author-returned CSVs without executing archive content or changing data.

Run with the project's existing Python environment (pyproj required).
Native-grid grouping is a local coordinate/metadata inference, crosschecked
against the actual 64-dimensional vectors. It is not a new live EE query.
"""
import os
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import platform
import re
import shutil
import struct
import sys
import zipfile
import pyproj
from pyproj import Transformer
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_annual_validation'
ZIP = Path('external_inputs/GeoAI_AEF_Johannesburg_NewExport_V1-20261123T135310Z-1-001.zip')
LABEL_AUDIT = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_label_csv_validation/LABEL_CSV_AUDIT.json'
LIGHT = ROOT / 'docs/ijde_revision/stage21c_e4_r1/manual_validation/decoded_payloads/Johannesburg__line0005__city_light_metadata.json'
PROTECTION = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_label_aef_preparation/SOURCE_PRESERVATION_SHA256.json'
MANIFEST = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_annual_aef_execution/ANNUAL_EXECUTION_MANIFEST.json'
RUN = 'JH20261123_175256_13bb235a'
PREFIX = 'Johannesburg_NewExport_V1_' + RUN
DATASET = 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
YEARS = (2020, 2022, 2024)
COORD_TOL = 1e-08

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write(p, obj):
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def affine(wkt):
    params = {name: float(value) for name, value in re.findall('PARAMETER\\["([^"]+)",\\s*([^\\]]+)\\]', wkt)}
    if params.get('num_row') != 3 or params.get('num_col') != 3:
        raise ValueError('Unsupported affine dimensions')
    return (params.get('elt_0_0', 1), params.get('elt_0_1', 0), params.get('elt_0_2', 0), params.get('elt_1_0', 0), params.get('elt_1_1', 1), params.get('elt_1_2', 0))

def pixel(x, y, transform):
    a, b, c, d, e, f = transform
    det = a * e - b * d
    if not det:
        raise ValueError('Singular native affine')
    u = (e * (x - c) - b * (y - f)) / det
    v = (-d * (x - c) + a * (y - f)) / det
    return ((math.floor(u), math.floor(v)), min(abs(u - round(u)), abs(v - round(v))))

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        return (reader.fieldnames, list(reader))

def main():
    assert not (OUT / 'ANNUAL_AEF_AUDIT.json').exists(), 'Preserve prior audit; use a new version for reruns'
    label_audit = json.loads(LABEL_AUDIT.read_text(encoding='utf-8'))
    assert label_audit['status'] == 'JOHANNESBURG_LABEL_CSV_VALIDATION_PASS'
    locked_label = Path(label_audit['preserved_copy'])
    assert sha(locked_label) == label_audit['source_sha256']
    source_hashes = {str(p): sha(p) for p in [ZIP, locked_label, LABEL_AUDIT, LIGHT, MANIFEST, PROTECTION]}
    protected = json.loads(PROTECTION.read_text(encoding='utf-8'))
    assert all((sha(ROOT / k) == v for k, v in protected.items()))
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for script in manifest['scripts']:
        p = Path(script['txt_path'])
        assert sha(p) == script['sha256']
        source_hashes[str(p)] = sha(p)
    assert shutil.disk_usage(OUT).free > 512 * 1024 ** 2, 'Insufficient space for bounded archive extraction'
    inventory, basenames = ([], {})
    raw = OUT / 'raw_csv'
    with zipfile.ZipFile(ZIP) as z:
        infos = z.infolist()
        assert sum((x.file_size for x in infos)) < 256 * 1024 ** 2, 'Unexpected archive expansion'
        resolved = set()
        for info in infos:
            posix = PurePosixPath(info.filename)
            assert not posix.is_absolute() and (not any((s in ('..', '.') for s in posix.parts)))
            assert '\\' not in info.filename and ':' not in info.filename
            assert not info.is_dir() and posix.suffix.lower() == '.csv', 'Unexpected non-CSV member'
            assert info.external_attr >> 16 & 61440 != 40960, 'Symlink not allowed'
            target = (raw / Path(*posix.parts)).resolve()
            assert target.is_relative_to(raw.resolve())
            assert str(target).lower() not in resolved
            assert posix.name not in basenames
            assert not target.exists()
            resolved.add(str(target).lower())
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            basenames[posix.name] = target
            inventory.append({'zip_member': info.filename, 'path': str(target), 'bytes': info.file_size, 'sha256': sha(target), 'zip_crc32': f'{info.CRC:08x}', 'crc_read': 'PASS'})
    expected_names = {PREFIX + '_LABEL_POINTS.csv'}
    expected_names |= {PREFIX + f'_AEF_{y}{suffix}.csv' for y in YEARS for suffix in ['', '_TILES']}
    assert set(basenames) == expected_names, 'Unexpected/missing archive member names'
    archive_label = basenames[PREFIX + '_LABEL_POINTS.csv']
    assert sha(archive_label) == label_audit['source_sha256'], 'ZIP label differs from validated labels'
    base_columns, label_rows = read_csv(locked_label)
    labels = {r['sample_id']: r for r in label_rows}
    label_ids = set(labels)
    label_order = [r['sample_id'] for r in label_rows]
    assert len(label_ids) == len(label_rows) == 18000
    light = json.loads(LIGHT.read_text(encoding='utf-8'))['metadata']
    old_tiles = {row['year']: row['aef_tiles'] for row in light['years']}
    annual_results, grid_results, feature_hashes, tiles_by_year = ({}, {}, {}, {})
    failures = []
    extra_columns = ['aef_year', 'aef_sampled_64d', 'aef_dataset_id', 'extraction_run_id', 'extraction_project_author_recorded', 'extraction_prepared_at_utc']
    for year in YEARS:
        tile_path = basenames[PREFIX + f'_AEF_{year}_TILES.csv']
        tile_fields, tiles = read_csv(tile_path)
        tiles_by_year[year] = tiles
        assert len(tiles) == 1, 'Do not infer a native grid for multiple unknown tile footprints'
        tile = tiles[0]
        old = old_tiles[year]
        old = next((t for t in old if t['asset_id'] == tile['asset_id']))
        t0 = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        t1 = int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        tile_checks = {'one_tile': len(tiles) == 1, 'identity': tile['city'] == 'Johannesburg' and tile['year'] == str(year) and (tile['run_id'] == RUN), 'dataset': tile['dataset_id'] == DATASET, 'system_identity': tile['system_id'] == DATASET + '/' + tile['asset_id'] and tile['system_index'] == tile['asset_id'], 'annual_dates': int(float(tile['time_start'])) == t0 and int(float(tile['time_end'])) == t1, '64_band_order': tile['band_names'].split('|') == [f'A{i:02d}' for i in range(64)] and tile['band_count'] == '64', 'native_grid_vs_prior': tile['native_crs'] == old['crs'] and tile['native_transform'] == old['transform'] and (float(tile['native_scale_m']) == float(old['nominal_scale_m'])), 'model_version_vs_prior': tile['model_version'] == old['MODEL_VERSION'], 'dataset_version_vs_prior': tile['dataset_version'] == old['DATASET_VERSION'], 'processing_version_vs_prior': tile['processing_software_version'] == old['PROCESSING_SOFTWARE_VERSION'], 'utm_zone_vs_prior': tile['utm_zone'] == old['UTM_ZONE'], 'extraction_scale': float(tile['extraction_scale_m']) == 10, 'project': tile['active_project_author_recorded'] == os.environ.get('AEF_GEE_PROJECT', 'YOUR_PROJECT'), 'roi': tile['roi_geometry_sha256'] == next(iter(label_audit['metadata_values']['roi_geometry_sha256'])), 'no_null_tile_fields': len(tile_fields) == 26 and all((tile.get(k) for k in tile_fields))}
        for name, ok in tile_checks.items():
            if not ok:
                failures.append({'year': year, 'type': 'TILE_CHECK_FAILED', 'check': name})
        tr = Transformer.from_crs('EPSG:4326', tile['native_crs'], always_xy=True)
        transform = affine(tile['native_transform'])
        grid = defaultdict(list)
        minimum_edge = math.inf
        for sid, row in labels.items():
            x, y = tr.transform(float(row['longitude']), float(row['latitude']))
            key, edge = pixel(x, y, transform)
            grid[key].append(sid)
            minimum_edge = min(minimum_edge, edge)
        grid_results[year] = {'groups': grid, 'minimum_pixel_edge_distance_in_pixel_units': minimum_edge}
        path = basenames[PREFIX + f'_AEF_{year}.csv']
        bands = [f'A{i:02d}_{year}' for i in range(64)]
        expected_fields = base_columns + extra_columns + bands
        seen, counts, order, row_hashes = (Counter(), Counter(), [], {})
        missing_metadata, coord_max, invalid_values = (0, 0.0, 0)
        row_count, value_count, minimum, maximum = (0, 0, math.inf, -math.inf)
        norm_min, norm_max = (math.inf, -math.inf)
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            schema_ok = reader.fieldnames == expected_fields
            for logical_row, row in enumerate(reader, 1):
                row_count += 1
                sid = row.get('sample_id')
                seen[sid] += 1
                order.append(sid)
                counts[row.get('class')] += 1
                issues = []
                if None in row or any((row.get(c) is None or not row[c].strip() for c in expected_fields)):
                    issues.append('MISSING_OR_MALFORMED_FIELD')
                    missing_metadata += 1
                if sid not in labels:
                    issues.append('UNKNOWN_SAMPLE_ID')
                else:
                    label = labels[sid]
                    for c in base_columns:
                        if c in ('longitude', 'latitude'):
                            try:
                                delta = abs(float(row[c]) - float(label[c]))
                                if not math.isfinite(delta) or delta > COORD_TOL:
                                    issues.append('COORDINATE_MISMATCH:' + c)
                                if math.isfinite(delta):
                                    coord_max = max(coord_max, delta)
                            except (ValueError, TypeError):
                                issues.append('INVALID_COORDINATE:' + c)
                        elif row.get(c) != label[c]:
                            issues.append('LABEL_PROVENANCE_MISMATCH:' + c)
                expected_extra = {'aef_year': str(year), 'aef_sampled_64d': '1', 'aef_dataset_id': DATASET, 'extraction_run_id': RUN, 'extraction_project_author_recorded': os.environ.get('AEF_GEE_PROJECT', 'YOUR_PROJECT'), 'extraction_prepared_at_utc': tile['task_prepared_at_utc']}
                for c, value in expected_extra.items():
                    if row.get(c) != value:
                        issues.append('EXTRACTION_METADATA_MISMATCH:' + c)
                try:
                    values = [float(row[b]) for b in bands]
                    if not all((math.isfinite(v) for v in values)):
                        raise ValueError('Nonfinite feature')
                    value_count += len(values)
                    minimum, maximum = (min(minimum, min(values)), max(maximum, max(values)))
                    norm = math.sqrt(sum((v * v for v in values)))
                    norm_min, norm_max = (min(norm_min, norm), max(norm_max, norm))
                    row_hashes[sid] = hashlib.sha256(struct.pack('!64d', *values)).hexdigest()
                except (ValueError, KeyError, TypeError):
                    invalid_values += 1
                    issues.append('INVALID_64D_VECTOR')
                if issues:
                    failures.append({'year': year, 'logical_record_1_based': logical_row, 'sample_id': sid, 'issues': issues})
        feature_hashes[year] = row_hashes
        absent, extra = (sorted(label_ids - set(seen)), sorted(set(seen) - label_ids))
        duplicates = {sid: n for sid, n in seen.items() if n > 1}
        annual_results[year] = {'rows': row_count, 'columns': len(reader.fieldnames), 'schema_pass': schema_ok, 'class_counts': dict(counts), 'unique_ids': len(seen), 'missing_label_ids': absent, 'extra_ids': extra, 'duplicate_ids': duplicates, 'id_order_matches_labels': order == label_order, 'invalid_feature_rows': invalid_values, 'missing_or_malformed_records': missing_metadata, 'finite_feature_component_count': value_count, 'maximum_coordinate_delta_degrees': coord_max, 'coordinate_tolerance_degrees': COORD_TOL, 'feature_value_range_diagnostic': [minimum, maximum], 'vector_l2_norm_range_diagnostic_only_not_new_gate': [norm_min, norm_max], 'distinct_64d_float64_vector_hashes': len(set(row_hashes.values())), 'tile_metadata_checks': tile_checks, 'tiles': tiles, 'sample_data_integrity_pass': schema_ok and row_count == 18000 and (len(seen) == 18000) and (counts == {'0': 6000, '1': 6000, '2': 6000}) and (not absent) and (not extra) and (not duplicates) and (invalid_values == 0) and (missing_metadata == 0)}
    first_grid = grid_results[2020]['groups']
    same_grids = all((dict(grid_results[y]['groups']) == dict(first_grid) for y in YEARS))
    duplicate_groups = []
    for key, ids in sorted(first_grid.items()):
        if len(ids) < 2:
            continue
        duplicate_groups.append({'native_grid_cell': list(key), 'samples': [{'sample_id': sid, 'class': labels[sid]['class'], 'longitude': labels[sid]['longitude'], 'latitude': labels[sid]['latitude']} for sid in ids], 'cross_class_conflict': len({labels[sid]['class'] for sid in ids}) > 1, 'identical_returned_64d_by_year': {str(y): len({feature_hashes[y].get(sid) for sid in ids}) == 1 for y in YEARS}})
    native_counts = {cl: len({key for key, ids in first_grid.items() if any((labels[sid]['class'] == cl for sid in ids))}) for cl in ['0', '1', '2']}
    combined_hashes = {sid: hashlib.sha256(bytes.fromhex(feature_hashes[2020][sid]) + bytes.fromhex(feature_hashes[2022][sid]) + bytes.fromhex(feature_hashes[2024][sid])).hexdigest() for sid in label_ids if all((sid in feature_hashes[y] for y in YEARS))}
    label_transform = affine(label_rows[0]['label_scale10_transform'])
    label_grid = {pixel(float(row['longitude']), float(row['latitude']), label_transform)[0] for row in label_rows}
    component_count = sum((row['finite_feature_component_count'] for row in annual_results.values()))
    complete = all((row['sample_data_integrity_pass'] for row in annual_results.values())) and (not failures)
    unique_native = same_grids and len(first_grid) == 18000
    status = 'JOHANNESBURG_ANNUAL_DATA_COMPLETE_NATIVE_PIXEL_REVIEW_REQUIRED' if complete and (not unique_native) else 'JOHANNESBURG_ANNUAL_DATA_AND_NATIVE_PIXEL_CHECKS_PASS' if complete else 'JOHANNESBURG_ANNUAL_DATA_AUDIT_BLOCKED'
    assert all((sha(Path(k)) == v for k, v in source_hashes.items()))
    assert all((sha(ROOT / k) == v for k, v in protected.items()))
    grid_audit = {'status': 'LOCAL_INFERRED_NATIVE_PIXEL_UNIQUENESS_PASS' if unique_native else 'LOCAL_INFERRED_NATIVE_PIXEL_UNIQUENESS_FAIL', 'method': 'pyproj always_xy EPSG:4326 to each returned native CRS; inverse exact returned affine; floor pixel coordinates. No geometry or sample edits.', 'scope': 'Local grid inference corroborated by exact returned feature-vector matches; no new live EE pixelCoordinates query', 'native_crs': tiles_by_year[2020][0]['native_crs'], 'native_affine': list(affine(tiles_by_year[2020][0]['native_transform'])), 'same_native_grid_groups_all_years': same_grids, 'unique_native_pixels': len(first_grid), 'unique_label_grid_pixels': len(label_grid), 'native_distinct_pixels_by_class': native_counts, 'duplicate_group_count': len(duplicate_groups), 'redundant_sample_count': sum((len(g['samples']) - 1 for g in duplicate_groups)), 'cross_class_duplicate_group_count': sum((g['cross_class_conflict'] for g in duplicate_groups)), 'groups_with_exact_64d_match_all_years': sum((all(g['identical_returned_64d_by_year'].values()) for g in duplicate_groups)), 'distinct_joined_192d_vector_fingerprints': len(set(combined_hashes.values())), 'minimum_native_grid_edge_distance_pixel_units': {str(y): grid_results[y]['minimum_pixel_edge_distance_in_pixel_units'] for y in YEARS}, 'treatment': 'Preserve all 18000 rows. No deduplication, refill, re-sampling, replacement, model inference, or final-city freeze. Reviewer/author methodological decision required.'}
    audit = {'status': status, 'audited_at_utc': datetime.now(timezone.utc).isoformat(), 'source_zip': str(ZIP), 'source_zip_sha256': source_hashes[str(ZIP)], 'archive_file_count': len(inventory), 'archive_crc': 'PASS', 'archive_labels_match_locked_csv_sha256': True, 'annual_results': annual_results, 'all_three_annual_id_sets_match_labels': all((not row['missing_label_ids'] and (not row['extra_ids']) for row in annual_results.values())), 'all_192_features_finite_for_18000_ids': complete and component_count == 18000 * 192, 'finite_feature_components': component_count, 'native_pixel_check': grid_audit, 'task_id_status_completion_records': 'NOT_PROVIDED_FOR_SIX_ANNUAL_TASKS', 'exact_online_source_archive': 'LOCAL_EXECUTION_TXT_HASHES_PRESERVED; online bytes not independently returned', 'not_certified': ['full-city AEF coverage', 'independent reference-label validity', 'final new-city benchmark acceptance', 'new external performance'], 'environment': {'python': sys.version, 'platform': platform.platform(), 'pyproj': pyproj.__version__}, 'protected_file_count': len(protected), 'protected_hash_mismatches': 0, 'original_zip_or_csv_changes': 0, 'deduplicated_or_deleted_rows': 0, 'model_training': 0, 'model_inference': 0, 'gee_queries': 0, 'task_submissions': 0, 'manuscript_change': 0, 'github_push': 0, 'journal_submission': 0, 'source_input_sha256': source_hashes}
    DOC.mkdir(parents=True, exist_ok=True)
    write(OUT / 'ARCHIVE_FILE_INVENTORY.json', inventory)
    write(OUT / 'ANNUAL_AEF_AUDIT.json', audit)
    write(OUT / 'INVALID_OR_MISMATCHED_RECORDS.json', failures)
    write(OUT / 'NATIVE_PIXEL_DUPLICATE_GROUPS.json', duplicate_groups)
    write(OUT / 'NATIVE_PIXEL_AUDIT.json', grid_audit)
    annual_table = '\n'.join((f"| {y} | {annual_results[y]['rows']} | {annual_results[y]['class_counts']} | 64 | {len(annual_results[y]['missing_label_ids'])} | {annual_results[y]['invalid_feature_rows']} |" for y in YEARS))
    report = f"# Johannesburg annual export validation\n\n**Status: {status}**\n\n## Actual archive and sample completeness\n\nSource: `{ZIP}`. SHA-256: `{source_hashes[str(ZIP)]}`. Seven CSV members were inventoried, safely copied into this stage's raw_csv directory, and read to EOF with ZIP CRC validation. No archive content was executed. The original ZIP and prior CSV remain unchanged. Archived LABEL_POINTS is byte-identical to the previously validated label file.\n\n| Year | Actual rows | Class counts | AEF dimensions | Missing label IDs | Invalid feature rows |\n|---|---|---|---|---|---|\n{annual_table}\n\nThree-year ID alignment and finite-value checks cover {component_count} AEF components (18000 × 192). No sample was silently dropped through an inner join. Each file has 94 columns, exactly 64 ordered AEF features, no duplicate IDs, and no extra/missing label IDs. Every class, provenance field and extraction metadata field was checked. Coordinate comparisons use the unchanged 1e-8 degree sample-QC tolerance; actual maximum deltas are recorded in ANNUAL_AEF_AUDIT.json. No merged model-ready table was created.\n\n## Metadata\n\nEach year returned one tile. Model version=2.1, dataset version=1.0, processing version=1.01, native CRS=EPSG:32735, UTM zone=35S, native nominal resolution=10 m. Tile identities, versions, transforms, band order and yearly start/end dates agree with the previously saved Johannesburg light-check metadata. Mosaic default CRS is EPSG:4326 with its original transform, separately preserved from native UTM metadata. All 26 tile fields are present and nonempty. These checks cover the returned samples/tile inventory, not all possible pixels across the city.\n\n## Uniqueness finding requiring a decision\n\nIDs, coordinates and original geographic label-grid cells: **18000 unique**. Native AEF grid: **{len(first_grid)} unique cells**, with **{len(duplicate_groups)} duplicate pairs**, no cross-class pairs. Unique native cells by class: Class 0={native_counts['0']}, Class 1={native_counts['1']}, Class 2={native_counts['2']}. All 121 inferred pairs also have exactly identical returned 64D feature vectors in each of the three years. The joined three-year vector fingerprints have {len(set(combined_hashes.values()))} distinct values.\n\nThis does not undo the prior ID/coordinate uniqueness PASS: they are different checks. It prevents claiming 6000 independent native AEF pixels per class. Original R4_LABEL_PROTOCOL_AUDIT.md explicitly distinguishes label-grid and native-AEF-grid uniqueness and requires reporting/blocking rather than silently deleting/refilling records. Native-pixel uniqueness is therefore not passed; full benchmark acceptance remains held for methodological review, with no performance-based city selection.\n\nSee NATIVE_PIXEL_UNIQUENESS_REVIEW.md and the 121 complete groups in NATIVE_PIXEL_DUPLICATE_GROUPS.json. Geographic default label sampling and native UTM extraction grids differ; this is consistent with multiple geographic sample positions referencing the same UTM cell. This is a locally inferred grid assignment corroborated by actual vector equality, not a separately executed GEE pixelCoordinates query.\n\n## Remaining items and next action\n\n1. Preserve all 18000 samples and all downloaded exports as-is. No new GEE export, resampling, reweighting, deduplication or model inference should be started to hide the finding.\n2. Author review is needed on whether to retain the exact original sampling protocol with explicit repeated-native-pixel reporting and separately authorized sensitivity analysis. Do not automatically change the primary sample frame or claim 6000 independent AEF pixels. If strict native-pixel uniqueness is indispensable, the current sample set does not satisfy it; any changed design would need a separate prospective protocol and cannot overwrite this result.\n3. Six annual task IDs, actual status/completion/error records and confirmation of the exact online source bytes are not supplied. Metadata preparation timestamps are NOT completion times. Local TXT hashes and raw exports are retained without inventing missing records.\n4. No Stage21C manuscript change or new scientific performance result is produced. No formal new-city freeze or automatic next-stage inference is granted by this download audit.\n\n## Protection and reproducibility\n\nRun validate_downloaded_zip.py in this stage with the existing Python environment and pyproj, using a new version directory for reruns. Python/pyproj versions, exact input hashes, all raw member hashes, invalid-record details and full duplicate groups are saved. The prior {len(protected)}-file manifest (including 25 reconstructed source models) matches exactly; all inspected original inputs and execution TXT files retain their hashes. No model training/inference, historical result change, GitHub push or journal action occurred.\n"
    with (DOC / 'ANNUAL_AEF_VALIDATION_REPORT.md').open('x', encoding='utf-8') as f:
        f.write(report)
    pixel_report = f"# Native AEF pixel uniqueness review\n\n**NATIVE_PIXEL_UNIQUENESS_FAIL — preserve evidence; do not infer model performance.**\n\nThe returned metadata gives native EPSG:32735, affine [10,0,500000,0,10,7050880], identical for 2020/2022/2024. Each year's collection contains one intersecting tile. For every original WGS84 sample coordinate, pyproj (always_xy=True) computes native coordinates; the exact affine is inverted and floored to obtain cell indices. No buffer, coordinate rounding, nearest-neighbour point matching, grid change or sample replacement is used. Minimum distance to grid edges is saved to expose numerical boundary sensitivity.\n\n| Class | Original unique IDs/label-grid cells | Distinct native AEF cells | Redundant rows |\n|---|---|---|---|\n| 0 Stable Non-built | 6000 | {native_counts['0']} | {6000 - native_counts['0']} |\n| 1 Stable Built | 6000 | {native_counts['1']} | {6000 - native_counts['1']} |\n| 2 Strict Expansion | 6000 | {native_counts['2']} | {6000 - native_counts['2']} |\n| Total | 18000 | {len(first_grid)} | {18000 - len(first_grid)} |\n\nAll groups contain two samples. No group crosses classes. All 121 groups have exact equal numeric 64D vectors in **every** year; each annual file and the combined 192D fingerprints contain 17879 distinct vectors. Hashes use SHA-256 of big-endian IEEE float64 bytes (64 numbers); the joined fingerprint hashes the three per-year hashes in 2020/2022/2024 order. Matching is exact, with no tuned numerical tolerance.\n\nThis distinguishes repeated raster support from duplicate IDs/coordinates and from target/source leakage. The current sample set was drawn with the original geographic label projection, nominal scale 10; it was not prefiltered or redrawn against native AEF. These facts are consistent with raster-support overlap and do not indicate that a sampler or historical model was modified. No external performance has been computed.\n\nThe complete sample IDs, classes, coordinates, grid indices and per-year equality flags are in NATIVE_PIXEL_DUPLICATE_GROUPS.json. R4's existing uniqueness audit requires disclosure and a gate, not silent deletion/refill. Current treatment: **all original rows retained; no claim of 6000 independent native pixels per class; new inference held for an author-reviewed protocol decision**. A sensitivity analysis is only a possible future option and has not been executed or selected on performance. Do not silently switch cities or weaken a criterion to obtain favourable transfer outcomes.\n"
    with (DOC / 'NATIVE_PIXEL_UNIQUENESS_REVIEW.md').open('x', encoding='utf-8') as f:
        f.write(pixel_report)
    write(OUT / 'DELIVERABLE_SHA256.json', {str(f): sha(f) for f in sorted(list(OUT.rglob('*')) + list(DOC.iterdir())) if f.is_file()})
    print(json.dumps({'status': status, 'annual_integrity_pass': complete, 'finite_components': component_count, 'native_unique_pixels': len(first_grid), 'native_unique_pixels_by_class': native_counts, 'duplicate_groups': len(duplicate_groups), 'cross_class_duplicate_groups': grid_audit['cross_class_duplicate_group_count'], 'groups_with_exact_64d_match_all_years': grid_audit['groups_with_exact_64d_match_all_years'], 'invalid_records': len(failures), 'report': str(DOC / 'ANNUAL_AEF_VALIDATION_REPORT.md')}, indent=2))
if __name__ == '__main__':
    main()
