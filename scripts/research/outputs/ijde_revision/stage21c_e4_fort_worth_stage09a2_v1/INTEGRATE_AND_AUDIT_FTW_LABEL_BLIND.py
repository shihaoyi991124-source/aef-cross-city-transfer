# Project research code; see LICENSE and provenance/source_map.csv.
"""Four CSVs only as data inputs. Labels/model inference/outcome metrics absent.

src_id is NEVER converted to a number. Original CSVs are never changed.
Native-index group findings are conditional on missing CRS/affine/tile provenance.
"""
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast, csv, hashlib, importlib.metadata, json, math, platform, sys, traceback
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_fort_worth_stage09a2_v1'
YEARS = [2020, 2022, 2024]
SEEDS = list(range(20261008, 20261013))
CITY = 'FortWorth'
BANDS = [f'A{i:02d}' for i in range(64)]
FEATURES = [f'{b}_{y}' for y in YEARS for b in BANDS]
INPUTS = {'keys': ROOT / 'FTW_E4_S09A3_PA_V1_CANDIDATE_KEYS_ONLY.csv', **{str(y): ROOT / f'FTW_E4_S09A3_PA_V1_AEF64_{y}.csv' for y in YEARS}}
REFERENCES = [ROOT / 'GEE脚本/Stage 09A-2.txt', ROOT / 'scripts/09a_external_dataset_audit.py', ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py']
FORBIDDEN = {'class', 'label', 'true_class', 'land_cover', 'landcover', 'class_id', 'target_label'}

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(name, obj):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def csvout(name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')

def idsha(ids):
    return hashlib.sha256(json.dumps(list(map(str, ids)), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def numbers(s):
    return pd.to_numeric(s, errors='coerce').to_numpy(np.float64)

def split_function():
    path = ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py'
    fn = next((n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef) and n.name == 'label_blind_block_split'))
    ns = {'TARGETS': [CITY], 'SEEDS': SEEDS, 'hashlib': hashlib}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'ORIGINAL_STAGE09B_BLOCK_SPLIT', 'exec'), ns)
    return (ns['label_blind_block_split'], hashlib.sha256(ast.dump(fn).encode()).hexdigest())

def main():
    assert not (OUT / 'FINAL_FTW_LABEL_BLIND_AUDIT.json').exists(), 'Existing completed version preserved'
    DOC.mkdir(parents=True, exist_ok=True)
    protected = {}
    for p in [ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_pooled5_comparison_v1/PROTECTED_INPUTS_BEFORE.json', ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_pooled5_comparison_v1/FINAL_REVIEW_SHA256.json']:
        protected.update(load(p))
        protected[str(p)] = sha(p)
    for path, h in protected.items():
        assert sha(path).lower() == h.lower(), path
    save('HISTORICAL_PROTECTION_BEFORE.json', protected)
    inventory = []
    frames = {}
    issues = []
    warnings = []
    quality = []
    id_details = []
    anomalies = []
    for tag, path in INPUTS.items():
        assert path.is_file(), path
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f))
        assert len(header) == len(set(header)), f'Duplicate headers {path}'
        allowed = ['src_id', 'orig_lon', 'orig_lat'] + ([] if tag == 'keys' else ['aef_year', 'native_col', 'native_row'] + BANDS)
        assert set(allowed) <= set(header), path
        f = pd.read_csv(path, usecols=allowed, dtype=str, keep_default_na=False, na_filter=False, encoding='utf-8-sig')
        assert f.src_id.map(type).eq(str).all()
        q = {'tag': tag, 'path': str(path), 'sha256': sha(path), 'rows': len(f), 'unique_src_id': f.src_id.nunique(), 'missing_id_rows': int((f.src_id == '').sum()), 'duplicate_id_rows': int(f.src_id.duplicated(keep=False).sum()), 'ids_with_whitespace': int((f.src_id != f.src_id.str.strip()).sum()), 'ids_with_leading_zero': int(f.src_id.str.startswith('0').sum()), 'minimum_id_length': int(f.src_id.str.len().min()), 'maximum_id_length': int(f.src_id.str.len().max()), 'coordinate_duplicate_members': int(f.duplicated(['orig_lon', 'orig_lat'], keep=False).sum()), 'header': header, 'loaded_columns': allowed, 'excluded_columns': [x for x in header if x not in allowed], 'label_column_values_read': False, 'ordered_src_id_sha256': idsha(f.src_id)}
        lon = numbers(f.orig_lon)
        lat = numbers(f.orig_lat)
        q['invalid_longitude_rows'] = int((~np.isfinite(lon) | (lon < -180) | (lon > 180)).sum())
        q['invalid_latitude_rows'] = int((~np.isfinite(lat) | (lat < -90) | (lat > 90)).sum())
        if len(f) != 18000 or f.src_id.nunique() != 18000 or q['missing_id_rows'] or q['ids_with_whitespace'] or q['invalid_longitude_rows'] or q['invalid_latitude_rows']:
            issues.append(f'{tag}: row/ID/coordinate basic check failed')
        frames[tag] = f
        inventory.append(q)
    save('INPUT_FILE_INVENTORY_AND_SHA256.json', inventory)
    reference_ids = set(frames['keys'].src_id)
    for tag, f in frames.items():
        missing = reference_ids - set(f.src_id)
        extra = set(f.src_id) - reference_ids
        for sid in sorted(missing):
            id_details.append({'file_tag': tag, 'src_id': sid, 'problem': 'missing_from_file'})
        for sid in sorted(extra):
            id_details.append({'file_tag': tag, 'src_id': sid, 'problem': 'not_in_keys_file'})
        if missing or extra:
            issues.append(f'{tag}: full src_id set differs from keys file')
    csvout('ID_SET_DIFFERENCES.csv', id_details, ['file_tag', 'src_id', 'problem'])
    if issues:
        save('FINAL_FTW_LABEL_BLIND_AUDIT.json', {'status': 'FTW_BASIC_QC_BLOCKED', 'issues': issues, 'data_inputs': inventory, 'splits_generated': False, 'labels_read': False})
        return
    ids = frames['2020'].src_id.tolist()
    aligned = {tag: f.set_index('src_id', drop=False).loc[ids].reset_index(drop=True) for tag, f in frames.items()}
    base = aligned['keys']
    lon = numbers(base.orig_lon)
    lat = numbers(base.orig_lat)
    coords = []
    for tag, f in aligned.items():
        dl = np.abs(numbers(f.orig_lon) - lon)
        da = np.abs(numbers(f.orig_lat) - lat)
        coords.append({'tag': tag, 'numeric_longitude_mismatch_rows': int((dl != 0).sum()), 'numeric_latitude_mismatch_rows': int((da != 0).sum()), 'max_longitude_difference': float(dl.max()), 'max_latitude_difference': float(da.max()), 'longitude_text_mismatches': int((f.orig_lon != base.orig_lon).sum()), 'latitude_text_mismatches': int((f.orig_lat != base.orig_lat).sum())})
        if (dl != 0).any() or (da != 0).any():
            issues.append(f'{tag}: original coordinates differ across files')
    numeric_coord_duplicates = int(pd.DataFrame({'lon': lon, 'lat': lat}).duplicated(keep=False).sum())
    if numeric_coord_duplicates:
        issues.append('Original coordinate pairs are not unique')
    arrays = {}
    native = {}
    feature_stats = []
    native_stats = []
    for year in YEARS:
        f = aligned[str(year)]
        a = np.column_stack([numbers(f[b]) for b in BANDS])
        arrays[year] = a
        bad = ~np.isfinite(a)
        for row, col in zip(*np.where(bad)):
            anomalies.append({'src_id': ids[row], 'year': year, 'field': BANDS[col], 'raw_value': f.iloc[row][BANDS[col]], 'issue': 'nonfinite_or_non_numeric'})
        if bad.any():
            issues.append(f'{year}: nonfinite/invalid features')
        year_bad = int((f.aef_year != str(year)).sum())
        if year_bad:
            issues.append(f'{year}: aef_year field mismatch')
        cols = numbers(f.native_col)
        rows = numbers(f.native_row)
        invalid_native = ~np.isfinite(cols) | ~np.isfinite(rows) | (cols != np.floor(cols)) | (rows != np.floor(rows))
        if invalid_native.any():
            issues.append(f'{year}: native index fields not finite integers')
        for j, b in enumerate(BANDS):
            good = a[:, j][np.isfinite(a[:, j])]
            feature_stats.append({'year': year, 'band': b, 'finite_count': len(good), 'invalid_count': int(bad[:, j].sum()), 'minimum': float(good.min()) if len(good) else None, 'maximum': float(good.max()) if len(good) else None, 'mean': float(good.mean()) if len(good) else None, 'std': float(good.std(ddof=1)) if len(good) > 1 else None, 'outside_minus1_plus1': int((np.abs(good) > 1).sum())})
        norms = np.linalg.norm(a, axis=1)
        quality.append({'year': year, 'feature_shape': list(a.shape), 'finite_components': int((~bad).sum()), 'invalid_components': int(bad.sum()), 'empty_feature_cells': int((f[BANDS] == '').to_numpy().sum()), 'aef_year_mismatch_rows': year_bad, 'outside_minus1_plus1_components': int((np.abs(a) > 1).sum()), 'zero_vector_rows': int((norms == 0).sum()), 'norm_min': float(norms.min()) if np.isfinite(norms).all() else None, 'norm_max': float(norms.max()) if np.isfinite(norms).all() else None, 'raw_native_index_invalid_rows': int(invalid_native.sum())})
        if not invalid_native.any():
            native[year] = np.column_stack([cols.astype(np.int64), rows.astype(np.int64)])
    csvout('COORDINATE_ALIGNMENT_AUDIT.csv', coords)
    csvout('FEATURE_BAND_STATISTICS.csv', feature_stats)
    csvout('INVALID_FEATURE_RECORDS.csv', anomalies, ['src_id', 'year', 'field', 'raw_value', 'issue'])
    save('ANNUAL_FEATURE_QUALITY.json', quality)
    if issues:
        save('FINAL_FTW_LABEL_BLIND_AUDIT.json', {'status': 'FTW_BASIC_QC_BLOCKED', 'issues': issues, 'splits_generated': False, 'labels_read': False, 'quality': quality})
        return
    zones = np.floor((lon + 180) / 6).astype(int) + 1
    assert set(zones) == {14} and np.all(lat > 0)
    block_crs = 'EPSG:32614'
    crs = CRS.from_user_input(block_crs)
    transformer = Transformer.from_crs('EPSG:4326', block_crs, always_xy=True)
    ux, uy = transformer.transform(lon, lat)
    bx = np.floor(ux / 2000).astype(np.int64)
    by = np.floor(uy / 2000).astype(np.int64)
    blocks = np.array([f'{CITY}_{x}_{y}' for x, y in zip(bx, by)])
    parent = list(range(18000))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a = find(a)
        b = find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    duplicates = []
    members = []
    sets_by_year = {}
    for year in YEARS:
        groups = {}
        for i, (c, r) in enumerate(native[year]):
            groups.setdefault((int(c), int(r)), []).append(i)
        repeated = [(key, ix) for key, ix in groups.items() if len(ix) > 1]
        sets_by_year[year] = {tuple(sorted((ids[i] for i in ix))) for key, ix in repeated}
        for (c, r), ix in repeated:
            for i in ix[1:]:
                union(ix[0], i)
            same = bool(np.all(arrays[year][ix] == arrays[year][ix[0]]))
            md = float(np.abs(arrays[year][ix] - arrays[year][ix[0]]).max())
            diameter = max((math.hypot(ux[a] - ux[b], uy[a] - uy[b]) for a in ix for b in ix))
            gblocks = sorted(set(blocks[ix]))
            group_id = f'{year}:{c}:{r}'
            duplicates.append({'year': year, 'reported_index_group_id': group_id, 'native_col': c, 'native_row': r, 'group_size': len(ix), 'src_ids': [ids[i] for i in ix], 'features_exactly_equal': same, 'max_feature_abs_difference': md, 'projected_point_diameter_m': diameter, 'block_ids': gblocks, 'cross_2km_block': len(gblocks) > 1, 'grid_provenance_verified': False})
            for i in ix:
                members.append({'year': year, 'reported_index_group_id': group_id, 'src_id': ids[i], 'group_size': len(ix), 'native_col': c, 'native_row': r, 'block_id': blocks[i], 'features_exactly_equal': same})
        native_stats.append({'year': year, 'unique_reported_index_pairs': len(groups), 'duplicate_index_groups': len(repeated), 'samples_in_duplicate_groups': sum((len(ix) for key, ix in repeated)), 'excess_rows_over_unique_indices': 18000 - len(groups), 'groups_with_identical_64d_features': sum((d['features_exactly_equal'] for d in duplicates if d['year'] == year)), 'cross_2km_block_groups': sum((d['cross_2km_block'] for d in duplicates if d['year'] == year)), 'provenance_status': 'REPORTED_INDEX_ONLY_CRS_AFFINE_TILE_ID_NOT_AVAILABLE'})
    root_to_members = {}
    for i in range(18000):
        root_to_members.setdefault(find(i), []).append(i)
    union_groups = list(root_to_members.values())
    gids = [''] * 18000
    sizes = np.empty(18000, np.int64)
    for ix in union_groups:
        gid = 'FTW_REPORTED_GROUP_' + hashlib.sha256('\n'.join(sorted((ids[i] for i in ix))).encode()).hexdigest()[:20]
        for i in ix:
            gids[i] = gid
            sizes[i] = len(ix)
    offsets = []
    for year in [2022, 2024]:
        pairs, counts = np.unique(native[year] - native[2020], axis=0, return_counts=True)
        offsets.append({'comparison': f'{year}-2020', 'offsets': [{'col_difference': int(p[0]), 'row_difference': int(p[1]), 'samples': int(n)} for p, n in zip(pairs, counts)], 'duplicate_membership_same_as_2020': sets_by_year[year] == sets_by_year[2020], 'offset_applied': False})
    save('REPORTED_NATIVE_INDEX_DUPLICATE_GROUPS.json', duplicates)
    csvout('REPORTED_NATIVE_INDEX_DUPLICATE_MEMBERS.csv', members)
    save('NATIVE_INDEX_AND_COORDINATE_AUDIT.json', {'annual': native_stats, 'cross_year_offsets': offsets, 'unique_original_coordinate_pairs': 18000 - numeric_coord_duplicates, 'reported_union_group_count': len(union_groups), 'reported_union_duplicate_groups': sum((len(ix) > 1 for ix in union_groups)), 'CRS_affine_tile_model_version': 'NOT_VERIFIED_NOT_PRESENT_IN_FOUR_CSVS', 'label_conflict_check': 'NOT_PERFORMED_LABELS_NOT_READ', 'reported_group_is_not_certified_native_pixel': True})
    master = pd.DataFrame({'src_id': ids, 'sample_id': ids, 'city': CITY, 'orig_lon_text': base.orig_lon.tolist(), 'orig_lat_text': base.orig_lat.tolist(), 'longitude': lon, 'latitude': lat, 'utm_x': ux, 'utm_y': uy, 'block_x': bx, 'block_y': by, 'block_id': blocks, 'reported_native_union_group_id': gids, 'reported_native_union_group_size': sizes})
    feature_fields = {f'{b}_{year}': arrays[year][:, j] for year in YEARS for j, b in enumerate(BANDS)}
    master = pd.concat([master, pd.DataFrame(feature_fields)], axis=1)
    for year in YEARS:
        master[f'native_col_{year}'] = native[year][:, 0]
        master[f'native_row_{year}'] = native[year][:, 1]
    assert len(master) == 18000 and master.src_id.equals(master.sample_id) and (set(FEATURES) <= set(master.columns))
    assert not FORBIDDEN.intersection(master.columns)
    matrix = master[FEATURES].to_numpy(np.float32)
    assert matrix.shape == (18000, 192) and np.isfinite(matrix).all()
    cast_error = float(np.abs(matrix.astype(np.float64) - master[FEATURES].to_numpy(np.float64)).max())
    master.to_parquet(OUT / 'FortWorth_AEF192_WITH_METADATA_LABEL_BLIND.parquet', index=False, compression='zstd')
    master[['sample_id', 'city', 'block_id'] + FEATURES].to_parquet(OUT / 'FortWorth_AEF192_PHASE_A_COLUMNS.parquet', index=False, compression='zstd')
    np.save(OUT / 'FortWorth_AEF192_MODEL_INPUT_FLOAT32.npy', matrix, allow_pickle=False)
    save('MODEL_FEATURE_ORDER_192.json', FEATURES)
    save('MODEL_INPUT_ROW_ORDER.json', ids)
    align_rows = pd.DataFrame({'src_id': ids, 'merged_row': np.arange(18000)})
    for tag, f in frames.items():
        original_row_map = dict(zip(f.src_id, range(len(f))))
        align_rows[f'original_csv_row_{tag}'] = [original_row_map[sid] for sid in ids]
    align_rows.to_csv(OUT / 'FOUR_FILE_ROW_ALIGNMENT.csv', index=False, encoding='utf-8-sig')
    splitter, ast_hash = split_function()
    block_records = []
    sample_records = []
    split_counts = []
    group_risks = []
    test_indices = {}
    for seed in SEEDS:
        mapping = splitter(CITY, blocks.tolist(), seed)
        assert set(mapping) == set(blocks)
        sets = {s: {b for b, v in mapping.items() if v == s} for s in ['train', 'validation', 'test']}
        assert not (sets['train'] & sets['validation'] or sets['train'] & sets['test'] or sets['validation'] & sets['test'])
        assigned = np.array([mapping[b] for b in blocks])
        test_indices[str(seed)] = np.flatnonzero(assigned == 'test').tolist()
        assert sum((int((assigned == s).sum()) for s in sets)) == 18000
        block_records.extend(({'city': CITY, 'seed': seed, 'block_id': b, 'split': mapping[b]} for b in sorted(mapping)))
        sample_records.extend(({'src_id': sid, 'sample_id': sid, 'seed': seed, 'block_id': b, 'split': sub, 'reported_native_union_group_id': g} for sid, b, sub, g in zip(ids, blocks, assigned, gids)))
        for subset in ['train', 'validation', 'test']:
            split_counts.append({'seed': seed, 'split': subset, 'blocks': len(sets[subset]), 'samples': int((assigned == subset).sum()), 'class_coverage': 'NOT_CHECKED_LABEL_BLIND', 'block_overlap': False})
        for ix in union_groups:
            if len(ix) <= 1:
                continue
            subsets = sorted(set(assigned[ix]))
            gb = sorted(set(blocks[ix]))
            group_risks.append({'seed': seed, 'reported_native_union_group_id': gids[ix[0]], 'group_size': len(ix), 'src_ids': [ids[i] for i in ix], 'block_ids': gb, 'subsets': subsets, 'cross_block': len(gb) > 1, 'cross_subset': len(subsets) > 1, 'train_test': 'train' in subsets and 'test' in subsets, 'validation_test': 'validation' in subsets and 'test' in subsets, 'train_validation': 'train' in subsets and 'validation' in subsets, 'actual_native_grid_provenance_verified': False})
    csvout('FortWorth_BLOCK_SPLITS_LABEL_BLIND.csv', block_records)
    pd.DataFrame(sample_records).to_parquet(OUT / 'FortWorth_SAMPLE_SPLITS_LABEL_BLIND.parquet', index=False, compression='zstd')
    csvout('FortWorth_SPLIT_COUNTS_LABEL_BLIND.csv', split_counts)
    save('NATIVE_REPORTED_GROUP_SPLIT_RISK.json', group_risks)
    cross_subset = sum((g['cross_subset'] for g in group_risks))
    warnings.append('Actual Fort Worth GEE extraction source, native CRS/affine/tile IDs/model-version metadata absent from these four CSVs; cannot verify actual mosaic/sampleRegions projection semantics.')
    warnings.append('2022 native-row offsets are retained as exported; not silently translated to 2020/2024 indexing.')
    warnings.append('Per-class quotas, within-subset class coverage and duplicate label conflicts not checked: no Fort Worth labels loaded.')
    if any((r['duplicate_index_groups'] for r in native_stats)):
        warnings.append('Unique label-point IDs/coordinates do not imply unique AEF pixels. No deletion/resampling or automatic adoption of JH Scheme B.')
    if cross_subset:
        warnings.append('Reported native-index union groups cross original block subsets; potential native-pixel leakage requires resolution, not automatic reassignment.')
    ready = False
    status = 'FTW_LOCAL_INTEGRATION_COMPLETE_PHASE_A_PROVENANCE_PENDING' if not cross_subset else 'FTW_LOCAL_INTEGRATION_COMPLETE_PHASE_A_GROUP_RISK_AND_PROVENANCE_PENDING'
    config = {'status': status, 'city': CITY, 'display_city': 'Fort Worth', 'seeds': SEEDS, 'model_features': FEATURES, 'class_order': [0, 1, 2], 'labels_present': False, 'label_files_read': 0, 'input_files': {str(i['path']): i['sha256'] for i in inventory}, 'canonical_row_order': '2020 CSV order, following original local Stage09A implementation; src_id exact string join, one-to-one', 'sample_id_alias': 'sample_id is exactly src_id, including all leading zeros; no renumbering', 'matrix_path': str(OUT / 'FortWorth_AEF192_MODEL_INPUT_FLOAT32.npy'), 'master_path': str(OUT / 'FortWorth_AEF192_WITH_METADATA_LABEL_BLIND.parquet'), 'block_crs': block_crs, 'block_crs_name': crs.name, 'block_size_m': 2000, 'block_origin': [0, 0], 'block_id_format': 'FortWorth_floor(utm_x/2000)_floor(utm_y/2000)', 'block_crs_is_not_AEF_native_projection': True, 'split_function_ast_sha256': ast_hash, 'split_algorithm': 'Original Stage09B AST with new-city allowlist, SHA256(seed|block_id), digest+block tie-break, round(70%)/round(15%)/remaining test', 'native_group_policy': 'Reported index diagnostic only; no inferred affine or automatic offset correction; no equal weights/adoption B authorized', 'phase_a_fully_verified': ready, 'inference_enabled': False, 'model_predictions': 0, 'label_based_metrics_or_risk_residuals': 0, 'test_indices_by_seed': test_indices}
    save('FORT_WORTH_PHASE_A_INPUT_CONFIG_LABEL_BLIND.json', config)
    changes = [p for p, h in protected.items() if not Path(p).is_file() or sha(p).lower() != h.lower()]
    assert not changes
    for i in inventory:
        assert sha(i['path']) == i['sha256']
    summary = {'status': status, 'finished_at': now(), 'data_inputs': 4, 'all_input_rows': {i['tag']: i['rows'] for i in inventory}, 'all_full_id_sets_identical': True, 'src_id_strings_preserved': True, 'leading_zero_ids': 18000, 'unique_original_sample_ids': 18000, 'unique_original_coordinate_pairs': 18000, 'AEF_shape': [18000, 192], 'feature_components': int(matrix.size), 'nonfinite_components': 0, 'float32_cast_max_absolute_error': cast_error, 'coordinate_alignment': coords, 'native_index_summary': native_stats, 'native_index_offsets': offsets, 'reported_union_groups': len(union_groups), 'reported_union_duplicate_groups': sum((len(ix) > 1 for ix in union_groups)), 'unique_2km_blocks': len(set(blocks)), 'cross_subset_reported_group_seed_keys': cross_subset, 'block_splits_generated_after_basic_qc': True, 'all_seed_block_partitions_mutually_exclusive': True, 'phase_a_fully_verified': ready, 'native_projection_provenance_verified': False, 'label_values_read': 0, 'model_inferences': 0, 'outcome_metrics_calculated': 0, 'R4_calibration_or_residuals': 0, 'historical_files_rechecked': len(protected), 'historical_files_changed': 0, 'warnings': warnings, 'reference_code_sha256': {str(p): sha(p) for p in REFERENCES}, 'environment': {'python': platform.python_version(), 'packages': {x: importlib.metadata.version(x) for x in ['numpy', 'pandas', 'pyarrow', 'pyproj']}}}
    save('FINAL_FTW_LABEL_BLIND_AUDIT.json', summary)
    rows = '\n'.join((f"| {r['year']} | {r['unique_reported_index_pairs']} | {r['duplicate_index_groups']} | {r['samples_in_duplicate_groups']} | {r['excess_rows_over_unique_indices']} | {r['cross_2km_block_groups']} |" for r in native_stats))
    counts = '\n'.join((f"| {r['seed']} | {r['split']} | {r['blocks']} | {r['samples']} |" for r in split_counts))
    report = f'Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{status}\n{cast_error:.12g}\n{rows}\n{len(union_groups)}\n{sum((len(ix) > 1 for ix in union_groups))}\n{crs.name}\n{cross_subset}\n{counts}\n{len(protected)}\n'
    with (DOC / 'FORT_WORTH_STAGE09A2_QC_REPORT_ZH.md').open('x', encoding='utf-8') as f:
        f.write(report)
    files = [p for folder in [OUT, DOC] for p in folder.rglob('*') if p.is_file()]
    save('OUTPUT_SHA256.json', {str(p): sha(p) for p in files})
    print(json.dumps(summary, ensure_ascii=True, indent=2))
if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (OUT / 'EXECUTION_ERROR.txt').open('x', encoding='utf-8') as f:
            f.write(traceback.format_exc())
        raise
