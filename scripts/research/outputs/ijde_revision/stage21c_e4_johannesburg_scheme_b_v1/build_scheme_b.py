# Project research code; see LICENSE and provenance/source_map.csv.
"""Scheme B amendment, official splits, data and load-only model preparation.

Never fit/predict, import an old runner, contact EE, or overwrite prior files.
Use CONFIGURED_LOCAL_PATH (the R2/R3 pinned environment).
"""
import os
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import ast
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from xgboost import XGBClassifier
import xgboost
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
PREV = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_native_pixel_method_review'
ANN = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_annual_validation'
R3 = ROOT / 'outputs/ijde_revision/stage21c_e4_r3'
SEEDS = list(range(20261008, 20261013))
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
YEARS = [2020, 2022, 2024]
FEATURES = [f'A{i:02d}_{year}' for year in YEARS for i in range(64)]
RUN = 'JH20261123_175256_13bb235a'
ASSET = 'projects/YOUR_PROJECT/assets/YOUR_PRIVATE_ASSET' + RUN
DATASET = 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p, v):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def text(p, s):
    with Path(p).open('x', encoding='utf-8', newline='\n') as f:
        f.write(s)

def csv_rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))

def csv_save(p, rows):
    with Path(p).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def affine(wkt):
    q = {k: float(v) for k, v in re.findall('PARAMETER\\["([^"]+)",\\s*([^\\]]+)\\]', wkt)}
    assert q['num_row'] == q['num_col'] == 3
    t = [q.get('elt_0_0', 1), q.get('elt_0_1', 0), q.get('elt_0_2', 0), q.get('elt_1_0', 0), q.get('elt_1_1', 1), q.get('elt_1_2', 0)]
    assert t[1] == t[3] == 0 and t[0] == t[4] == 10
    return t

def main():
    assert not (OUT / 'INPUT_READY_AUDIT.json').exists(), 'Use a new version, do not overwrite'
    DOC.mkdir(parents=True, exist_ok=True)
    previous = load(PREV / 'METHOD_REVIEW_SUMMARY.json')
    annual = load(ANN / 'ANNUAL_AEF_AUDIT.json')
    groups = load(PREV / 'DUPLICATE_GROUP_REVIEW_121.json')
    la_path = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_label_csv_validation/LABEL_CSV_AUDIT.json'
    la = load(la_path)
    label_path = Path(la['preserved_copy'])
    assert sha(label_path) == la['source_sha256']
    assert annual['all_192_features_finite_for_18000_ids']
    assert previous['cross_block_groups'] == previous['diagnostic_cross_subset_risk_groups'] == 0
    assert previous['all_groups_exact_features_all_years'] and len(groups) == 121
    r3_manifest_path = R3 / 'R3_MODEL_ENVIRONMENT_MANIFEST.json'
    r3_protocol_path = R3 / 'R3_FROZEN_PROTOCOL.json'
    models = load(r3_manifest_path)['model_index']
    r3_protocol = load(r3_protocol_path)
    assert r3_protocol['features'] == FEATURES and r3_protocol['matrix_dtype'] == 'float32'
    assert r3_protocol['preprocessing'] == 'No scaler/L2; original source row order'
    expected_env = r3_protocol['environment']
    env = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {p: importlib.metadata.version(p) for p in expected_env['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert all((env[k] == expected_env[k] for k in env)), 'Pinned environment changed'
    inventory = load(ANN / 'ARCHIVE_FILE_INVENTORY.json')
    raw_paths = [Path(r['path']) for r in inventory]
    assert all((sha(Path(r['path'])) == r['sha256'] for r in inventory))
    option_doc = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_native_pixel_method_review/A_B_PREREGISTRATION_OPTIONS_ZH.md'
    method_doc = option_doc.with_name('METHOD_REVIEW_REPORT_ZH.md')
    r4_docs = list((ROOT / 'docs/ijde_revision/stage21c_e4_r4').glob('*.md'))
    split_path = ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py'
    historic_split_path = ROOT / 'outputs/tables/stage09b_external_block_splits.csv'
    risk_path = ROOT / 'outputs/tables/stage09b_frozen_risk_calibrators.csv'
    tracked = raw_paths + [label_path, la_path, ANN / 'ANNUAL_AEF_AUDIT.json', PREV / 'METHOD_REVIEW_SUMMARY.json', PREV / 'DUPLICATE_GROUP_REVIEW_121.json', method_doc, option_doc, split_path, historic_split_path, risk_path, r3_manifest_path, r3_protocol_path] + r4_docs
    input_hashes = {str(p): sha(p) for p in tracked}
    save(OUT / 'INPUT_SOURCES_SHA256.json', input_hashes)
    approval = {'scheme': 'B', 'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'authority': 'Author explicitly selected Scheme B in current conversation', 'author_decision_text': '我决定采用方案B：保留原始18000个固定标签点，公开报告17879个不同原生AEF像元和121组重复，不补采、不重抽、不改变原始采样规则。', 'scope': 'Post-review Johannesburg supplementary experiment method amendment, not original R4 pass', 'inference_or_training_authorized_this_stage': False}
    save(OUT / 'AUTHOR_SCHEME_B_DECISION.json', approval)
    labels = csv_rows(label_path)
    ids = [r['sample_id'] for r in labels]
    assert len(ids) == len(set(ids)) == 18000
    id_to_row = {sid: i for i, sid in enumerate(ids)}
    base_columns = list(labels[0])
    table_columns = {k: pa.array([r[k] for r in labels], type=pa.string()) for k in base_columns}
    matrix = np.empty((18000, 192), dtype=np.float64)
    tiles = {}
    for yi, year in enumerate(YEARS):
        tile = annual['annual_results'][str(year)]['tiles'][0]
        assert tile['native_crs'] == 'EPSG:32735'
        tiles[year] = tile
        path = next((p for p in raw_paths if p.name.endswith(f'_AEF_{year}.csv')))
        seen = set()
        metadata = {}
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            meta_names = [c for c in reader.fieldnames if c not in FEATURES]
            metadata = {c: [None] * 18000 for c in meta_names}
            for r in reader:
                sid = r['sample_id']
                assert sid in id_to_row and sid not in seen
                seen.add(sid)
                idx = id_to_row[sid]
                assert r['class'] == labels[idx]['class'] and r['run_id'] == RUN
                for c in meta_names:
                    metadata[c][idx] = r[c]
                matrix[idx, yi * 64:(yi + 1) * 64] = [float(r[f'A{i:02d}_{year}']) for i in range(64)]
        assert len(seen) == 18000
        for name, values in metadata.items():
            table_columns[f'annual_{year}__{name}'] = pa.array(values, type=pa.string())
        del metadata
    assert np.isfinite(matrix).all()
    for i, feature in enumerate(FEATURES):
        table_columns[feature] = pa.array(matrix[:, i], type=pa.float64())
    transform = Transformer.from_crs('EPSG:4326', 'EPSG:32735', always_xy=True)
    x, y = transform.transform(np.array([float(r['longitude']) for r in labels]), np.array([float(r['latitude']) for r in labels]))
    bx, by = (np.floor(x / 2000).astype(np.int64), np.floor(y / 2000).astype(np.int64))
    blocks = [f'Johannesburg_{a}_{b}' for a, b in zip(bx, by)]
    native_keys = []
    native_cells = {}
    for idx, sid in enumerate(ids):
        keys = []
        for year in YEARS:
            t = affine(tiles[year]['native_transform'])
            cell = (math.floor((x[idx] - t[2]) / t[0]), math.floor((y[idx] - t[5]) / t[4]))
            keys.append((year, tiles[year]['system_id'], tiles[year]['native_crs'], tuple(t), cell))
        native_keys.append(tuple(keys))
        native_cells[sid] = keys
    parent = list(range(18000))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = (find(a), find(b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    seen_cell = {}
    for idx, keys in enumerate(native_keys):
        for key in keys:
            if key in seen_cell:
                union(idx, seen_cell[key])
            else:
                seen_cell[key] = idx
    members = defaultdict(list)
    for idx in range(18000):
        members[find(idx)].append(idx)
    group_ids, group_sizes, weights = ([None] * 18000, np.empty(18000, np.int64), np.empty(18000, np.float64))
    for rows in members.values():
        assert len({labels[i]['class'] for i in rows}) == 1
        assert len({blocks[i] for i in rows}) == 1, 'Native group crosses blocks: stop, do not reassign'
        assert all((np.array_equal(matrix[rows[0]], matrix[i]) for i in rows))
        identity = sorted(set((k for i in rows for k in native_keys[i])))
        gid = 'JH_NATIVE_' + hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()[:24]
        for i in rows:
            group_ids[i], group_sizes[i], weights[i] = (gid, len(rows), 1 / len(rows))
    assert len(members) == len(set(group_ids)) == 17879
    assert Counter(group_sizes.tolist()) == {1: 17758, 2: 242}
    assert weights.sum() == 17879
    source = split_path.read_text(encoding='utf-8')
    fn = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'label_blind_block_split'))
    namespace = {'hashlib': hashlib, 'TARGETS': ['Chengdu', 'Hangzhou', 'Johannesburg'], 'SEEDS': SEEDS}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'EXACT_ORIGINAL_SPLIT_FUNCTION_ONLY', 'exec'), namespace)
    official, block_rows, sample_split = ({}, [], [])
    counts_rows = []
    diagnostic = csv_rows(PREV / 'DIAGNOSTIC_JH_BLOCK_SPLITS_NOT_FROZEN.csv')
    for seed in SEEDS:
        mapping = namespace['label_blind_block_split']('Johannesburg', blocks, seed)
        assert mapping == {r['block_id']: r['split'] for r in diagnostic if int(r['seed']) == seed}
        official[seed] = mapping
        assert len(mapping) == len(set(blocks)) == 454
        for block in sorted(mapping):
            block_rows.append({'city': 'Johannesburg', 'seed': seed, 'block_id': block, 'split': mapping[block]})
        for split in ['train', 'validation', 'test']:
            indices = [i for i, block in enumerate(blocks) if mapping[block] == split]
            counts = Counter((labels[i]['class'] for i in indices))
            assert all((counts[c] > 0 for c in ['0', '1', '2']))
            counts_rows.append({'seed': seed, 'split': split, 'blocks': sum((s == split for s in mapping.values())), 'samples': len(indices), 'class0': counts['0'], 'class1': counts['1'], 'class2': counts['2'], 'native_group_weight_total': float(weights[indices].sum())})
        for rows in members.values():
            assert len({mapping[blocks[i]] for i in rows}) == 1
        for idx, sid in enumerate(ids):
            sample_split.append({'sample_id': sid, 'row_index': idx, 'seed': seed, 'block_id': blocks[idx], 'split': mapping[blocks[idx]], 'native_group_id': group_ids[idx]})
    for name, values in {'utm_x': x, 'utm_y': y, 'block_x': bx, 'block_y': by, 'native_group_size': group_sizes, 'native_equal_weight': weights}.items():
        table_columns[name] = pa.array(values)
    table_columns['block_id'] = pa.array(blocks)
    table_columns['native_group_id'] = pa.array(group_ids)
    table_columns['native_index_evidence'] = pa.array(['LOCAL_INFERRED_GEE_NEAR9_PENDING'] * 18000)
    master = pa.table(table_columns)
    parquet_path = OUT / 'Johannesburg_AEF192_WITH_METADATA.parquet'
    pq.write_table(master, parquet_path, compression='zstd')
    npy_path = OUT / 'Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy'
    np.save(npy_path, matrix.astype(np.float32), allow_pickle=False)
    save(OUT / 'MODEL_FEATURE_ORDER_192.json', FEATURES)
    save(OUT / 'MODEL_INPUT_ROW_ORDER.json', ids)
    csv_save(OUT / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv', block_rows)
    csv_save(OUT / 'Johannesburg_SPLIT_COUNTS.csv', counts_rows)
    pq.write_table(pa.Table.from_pylist(sample_split), OUT / 'Johannesburg_SAMPLE_SPLITS_FROZEN.parquet', compression='zstd')
    reopened = pq.read_table(parquet_path, columns=['sample_id'] + FEATURES)
    assert reopened['sample_id'].to_pylist() == ids
    for i, col in enumerate(FEATURES):
        assert np.array_equal(reopened[col].to_numpy(), matrix[:, i])
    check_npy = np.load(npy_path, mmap_mode='r', allow_pickle=False)
    assert check_npy.dtype == np.float32 and check_npy.shape == (18000, 192)
    assert np.array_equal(check_npy, matrix.astype(np.float32))
    del reopened, master, table_columns, check_npy
    gc.collect()
    model_checks = []
    assert {(m['source_city'], m['seed']) for m in models} == {(c, s) for c in SOURCES for s in SEEDS}
    for record in models:
        path = ROOT / record['model_path']
        assert sha(path) == record['model_sha256'] and record['reload_pass'] and (record['status'] == 'PASS')
        model = XGBClassifier()
        model.load_model(path)
        booster = model.get_booster()
        config = json.loads(booster.save_config())
        assert model.n_features_in_ == 192 and model.classes_.tolist() == [0, 1, 2]
        assert int(model.best_iteration) == record['best_iteration']
        assert booster.num_boosted_rounds() == record['num_boosted_rounds']
        assert booster.feature_names is None or booster.feature_names == FEATURES
        assert config['learner']['objective']['name'] == 'multi:softprob'
        model_checks.append({'source_city': record['source_city'], 'seed': record['seed'], 'model_path': str(path), 'sha256': record['model_sha256'], 'load_only_check': 'PASS', 'n_features': 192, 'feature_names_in_weights': booster.feature_names, 'feature_order_authority': 'Hash-bound R3 feature contract (training used positional float32 arrays)', 'best_iteration': int(model.best_iteration), 'future_iteration_range': [0, int(model.best_iteration) + 1], 'historical_equivalence': record['status'], 'new_city_inference_performed': False})
        del model, booster, config
        gc.collect()
    save(OUT / 'SOURCE_25_MODEL_COMPATIBILITY.json', {'status': 'ALL_25_LOAD_ONLY_SCHEMA_COMPATIBILITY_PASS', 'preprocessing': 'none; no scaler or L2 normalization', 'matrix_dtype': 'float32', 'environment': env, 'future_prediction_api': 'XGBClassifier.predict_proba with restored best_iteration; or explicit iteration_range=(0,best_iteration+1). Never use all booster trees by default.', 'models': model_checks, 'model_fits': 0, 'model_prediction_calls': 0, 'limit': 'Structural/load compatibility only; no claim of new-input prediction equivalence to lost original model bytes or target accuracy'})
    near = [g for g in groups if g['near_native_edge_1cm_diagnostic']]
    assert len(near) == 9
    expect = {}
    for g in near:
        for sid in g['sample_ids']:
            expect[sid] = {'group_id': g['group_id'], 'native_x': g['recorded_native_cell'][0], 'native_y': g['recorded_native_cell'][1]}
    gee = (OUT / 'native_index_template.txt').read_text(encoding='utf-8')
    gee = gee.replace('Template consumed by local builder. Use only the rendered 01_...TXT.', 'Complete author-manual read-only script: 9 groups / 18 points / three years.')
    plans = [{'year': year, 'image_id': tiles[year]['system_id'], 'native_crs': tiles[year]['native_crs'], 'native_transform': tiles[year]['native_transform'], 'model_version': tiles[year]['model_version'], 'dataset_version': tiles[year]['dataset_version']} for year in YEARS]
    gee = gee.replace('__EXPECTED_JSON__', json.dumps(expect, separators=(',', ':')))
    gee = gee.replace('__YEAR_PLAN_JSON__', json.dumps(plans, separators=(',', ':')))
    gee_path = OUT / '01_Johannesburg_NEAR9_NATIVE_INDEX_READ_ONLY.txt'
    text(gee_path, gee)
    syntax = subprocess.run(['node', '--check'], input=gee, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr
    assert not re.search('\\bExport\\b|\\.getInfo\\(|stratifiedSample\\(|\\.unmask\\(|\\.start\\(', gee)
    executable_gee = re.sub('/\\*.*?\\*/|//[^\\n]*', '', gee, flags=re.S)
    assert '.transform().join(' not in executable_gee and 'crsTransform:' not in executable_gee
    fixture = {'expected': expect, 'plans': plans}
    save(OUT / 'OFFLINE_GEE_VALIDATION_FIXTURE.json', fixture)
    tests = subprocess.run(['node', str(OUT / 'check_native_index_offline.cjs')], capture_output=True, text=True)
    assert tests.returncode == 0, tests.stderr
    save(OUT / 'GEE_OFFLINE_CHECKS.json', json.loads(tests.stdout))
    artifact_names = ['Johannesburg_AEF192_WITH_METADATA.parquet', 'Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy', 'MODEL_FEATURE_ORDER_192.json', 'MODEL_INPUT_ROW_ORDER.json', 'Johannesburg_BLOCK_SPLITS_FROZEN.csv', 'Johannesburg_SAMPLE_SPLITS_FROZEN.parquet', 'Johannesburg_SPLIT_COUNTS.csv', 'SOURCE_25_MODEL_COMPATIBILITY.json']
    artifact_hashes = {name: sha(OUT / name) for name in artifact_names}
    test_config = {'schema': 'JH_SCHEME_B_V1', 'scheme': 'B', 'status': 'METHOD_AND_INPUT_FROZEN_NATIVE_INDEX_PENDING', 'method_amendment_not_original_R4_pass': True, 'city': 'Johannesburg', 'sampling_run_id': RUN, 'seeds': SEEDS, 'sources': SOURCES, 'planned_source_seed_keys': 25, 'matrix_path': str(npy_path), 'master_path': str(parquet_path), 'model_feature_columns': FEATURES, 'feature_dtype': 'float32', 'preprocessing': 'NONE', 'strict_feature_whitelist': True, 'forbidden_model_inputs': 'ALL columns other than the exact ordered 192 AEF feature whitelist; includes labels, coordinates, blocks, source metadata and sensitivity weights', 'row_order_path': str(OUT / 'MODEL_INPUT_ROW_ORDER.json'), 'test_indices_by_seed': {str(seed): [i for i, block in enumerate(blocks) if official[seed][block] == 'test'] for seed in SEEDS}, 'evaluation': {'class_order': [0, 1, 2], 'confusion_matrix_rows': 'true_class', 'columns': 'predicted_class', 'primary_metrics': ['Macro-F1', 'Expansion-F1(class2)'], 'zero_division': 0, 'primary_sample_weight': 1, 'sensitivity_sample_weight': '1/native_group_size on the same held-out samples and predictions', 'f1_formula': 'F1_k=2*TP_k/(2*TP_k+FP_k+FN_k); zero denominator->0; Macro-F1=mean over fixed classes 0,1,2', 'secondary_diagnostics': ['accuracy', 'balanced_accuracy', 'per_class_F1', '3x3 confusion matrix'], 'source_comparisons': 'Same target, same seed, identical held-out blocks and IDs; retain all source/seed results', 'seed_summary': 'Report each seed, then descriptive mean/std(ddof=1); overlapping test samples/seeds are not independent cities', 'uncertainty_scope': 'No IID point CI. Any future interval protocol must respect spatial blocks/groups and be fixed before evaluation.', 'target_normalized_gap': 'NOT_AVAILABLE_WITHOUT_SEPARATELY_AUTHORIZED_TARGET_REFERENCE'}, 'risk_models': 'No refit/reselection; native-weighted entropy must not silently replace original point-weighted risk input', 'inference_enabled': False, 'target_reference_training_enabled': False, 'required_next_gates': ['Author-run native-index results for 9 groups/18 points/3 years pass immutable expectations', 'Separate explicit inference authorization'], 'gee_script': str(gee_path), 'gee_script_sha256': sha(gee_path), 'artifact_sha256': artifact_hashes, 'input_sources_sha256_path': str(OUT / 'INPUT_SOURCES_SHA256.json')}
    save(OUT / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json', test_config)
    table = '\n'.join((f'| {seed} | ' + ' / '.join((str(next((r['samples'] for r in counts_rows if r['seed'] == seed and r['split'] == s))) for s in ['train', 'validation', 'test'])) + ' | 0 | PASS |' for seed in SEEDS))
    amendment = f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{approval['recorded_at_utc']}\n"
    text(DOC / 'SCHEME_B_METHOD_AMENDMENT_FROZEN.md', amendment)
    guide = f'Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{gee_path}\n{sha(gee_path)}\n{ASSET}\n'
    text(DOC / 'NEAR9_GEE_MANUAL_GUIDE.md', guide)
    assert all((sha(Path(p)) == expected for p, expected in input_hashes.items()))
    assert all((sha(ROOT / m['model_path']) == m['model_sha256'] for m in models))
    ready = {'status': 'SCHEME_B_METHOD_AND_INPUT_FROZEN_GEE_NEAR9_PENDING', 'author_scheme_B_approved': True, 'rows': 18000, 'aef_dimensions': 192, 'master_columns': 24 + 90 + 192 + 9, 'model_input_shape': [18000, 192], 'model_input_dtype': 'float32', 'original_and_all_annual_metadata_preserved': True, 'unique_native_groups_local': len(members), 'formal_blocks': 454, 'formal_block_seed_rows': len(block_rows), 'formal_sample_seed_rows': len(sample_split), 'all_seed_samples_assigned_once': True, 'all_subsets_three_classes': True, 'all_native_groups_within_one_block_and_subset': True, 'split_matches_prior_diagnostic': True, 'source_models_load_only_passed': len(model_checks), 'model_fits': 0, 'prediction_calls': 0, 'gee_online_execution': 'NOT_VERIFIED', 'gee_script_sha256': sha(gee_path), 'inference_enabled': False, 'target_reference_training_enabled': False, 'original_input_or_model_hash_changes': 0, 'r4_history_change': 0, 'manuscript_change': 0, 'frozen_artifact_sha256': artifact_hashes}
    ready['master_columns'] = len(pq.read_schema(parquet_path))
    save(OUT / 'INPUT_READY_AUDIT.json', ready)
    report = f'Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{table}\n{OUT}\n'
    text(DOC / 'EXECUTION_READINESS_REPORT_ZH.md', report)
    save(OUT / 'FREEZE_SHA256.json', {str(p): sha(p) for p in sorted(list(OUT.iterdir()) + list(DOC.iterdir())) if p.is_file()})
    print(json.dumps({'status': ready['status'], 'rows': 18000, 'dimensions': 192, 'metadata_master_columns': ready['master_columns'], 'models_load_checked': len(model_checks), 'formal_blocks': 454, 'gee_script': str(gee_path), 'gee_sha256': sha(gee_path), 'report': str(DOC / 'EXECUTION_READINESS_REPORT_ZH.md'), 'predictions': 0}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
