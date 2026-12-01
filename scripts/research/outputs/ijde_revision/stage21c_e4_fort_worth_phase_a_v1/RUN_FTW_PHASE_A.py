# Project research code; see LICENSE and provenance/source_map.csv.
"""Historical FTW Stage09B Phase A. NO TARGET LABELS, FITS OR OUTCOMES.

Original exact risk helpers are AST-isolated, not original main (which fits).
Known CHINESE source train class is necessary for predicted-class PCD support;
no Fort Worth class/label column is accessed or inferred from identifiers.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any
import ast, ctypes, gc, hashlib, importlib.metadata, json, math, os, platform, shutil, stat, sys, time, traceback
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost
from xgboost import XGBClassifier
from threadpoolctl import threadpool_info
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1'
FTW = ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_stage09a2_v1'
PROV = ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_stage09a2_provenance_v2'
SOURCE_INDEX = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1/SOURCE_25_MODEL_COMPATIBILITY.json'
POOLED = ROOT / 'outputs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1'
DEV_DATA = ROOT / 'data/processed/FiveCity_AEF_195D.parquet'
DEV_SPLITS = ROOT / 'outputs/tables/stage07_spatial_splits.csv'
DEFINITIONS = ROOT / 'docs/ijde_revision/stage21c_e4_r1/evidence/ALL_25_SOURCE_DEFINITIONS.json'
CALIBRATORS = ROOT / 'outputs/tables/stage09b_frozen_risk_calibrators.csv'
ORIGINAL_A = ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py'
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
SEEDS = list(range(20261008, 20261013))
FEATURES = [f'A{i:02d}_{y}' for y in (2020, 2022, 2024) for i in range(64)]

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def arrsha(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()

def idsha(ids, sort=False):
    return hashlib.sha256('\n'.join(sorted(map(str, ids)) if sort else map(str, ids)).encode()).hexdigest()

def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)) and (not math.isfinite(v)):
        return None
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v

def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)

def event(name, **kw):
    record = {'at': now(), 'event': name, **kw}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(record)) + '\n')
    print(json.dumps(clean(record)), flush=True)

def csvout(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')

def resource():

    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ['total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended']]
    m = M()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    disk = shutil.disk_usage(OUT).free
    return {'at': now(), 'available_RAM_bytes': m.available, 'free_disk_bytes': disk, 'passed': m.available >= 2 * 2 ** 30 and disk >= 5 * 2 ** 30}

def risk_helpers():
    tree = ast.parse(ORIGINAL_A.read_text(encoding='utf-8'))
    names = ['l2_normalize_rows', 'exact_mean_cosine_knn', 'label_free_risk_samples']
    fn = [next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)) for name in names]
    ns = {'np': np, 'math': math, 'Any': Any, 'K': 5}
    exec(compile(ast.Module(body=fn, type_ignores=[]), 'ORIGINAL_09B_EXACT_RISK_FUNCTIONS_ONLY', 'exec'), ns)
    return (ns, {n.name: hashlib.sha256(ast.dump(n).encode()).hexdigest() for n in fn})

def source_city_read(city):
    parts = []
    for batch in pq.ParquetFile(DEV_DATA).iter_batches(batch_size=1024, columns=['sample_id', 'city', 'class', 'block_id'] + FEATURES, use_threads=False):
        frame = batch.to_pandas(use_threads=False)
        mask = frame.city == city
        if mask.any():
            parts.append(frame.loc[mask].copy())
    frame = pd.concat(parts, ignore_index=True)
    assert len(frame) == 18000 and set(frame.city) == {city} and (city in SOURCES)
    return frame

def preflight():
    assert not (OUT / 'PHASE_A_AUTHORIZATION_CONSUMED.json').exists(), 'No automatic rerun of a reserved version'
    DOC.mkdir(parents=True, exist_ok=True)
    target_cfg = load(FTW / 'FORT_WORTH_PHASE_A_INPUT_CONFIG_LABEL_BLIND.json')
    proof = load(PROV / 'FTW_UPDATED_QC_AND_PROVENANCE_STATUS.json')
    assert proof['status'] == 'FTW_LABEL_BLIND_LOCAL_QC_PASS_GEE_PROVENANCE_DOCUMENTED'
    assert target_cfg['model_features'] == FEATURES and target_cfg['seeds'] == SEEDS
    sources = load(SOURCE_INDEX)
    pooled = load(POOLED / 'POOLED5_ALL5_MODEL_INDEX.json')
    assert len(sources['models']) == 25 and pooled['status'] == 'POOLED5_ALL_5_MODELS_HISTORICALLY_EQUIVALENT'
    assert {(m['source_city'], m['seed']) for m in sources['models']} == {(s, k) for s in SOURCES for k in SEEDS}
    assert all((m['historical_equivalence'] == 'PASS' for m in sources['models']))
    assert {m['seed'] for m in pooled['models']} == set(SEEDS) and all((m['validation_status'] == 'PASS' for m in pooled['models']))
    protected = load(FTW / 'HISTORICAL_PROTECTION_BEFORE.json')
    for manifest in [FTW / 'FINAL_PACKAGE_SHA256.json', PROV / 'FINAL_PACKAGE_SHA256.json', POOLED / 'FINAL_PACKAGE_SHA256.json']:
        protected.update(load(manifest))
        protected[str(manifest)] = sha(manifest)
    for m in sources['models']:
        protected[m['model_path']] = m['sha256']
    for m in pooled['models']:
        protected[m['model_path']] = m['model_sha256']
    for p in [SOURCE_INDEX, DEFINITIONS, DEV_DATA, DEV_SPLITS, CALIBRATORS, ORIGINAL_A, ROOT / 'scripts/09b_phaseB_reveal_external_outcomes.py', ROOT / 'config.json', FTW / 'FINAL_PACKAGE_SHA256.json']:
        protected[str(p)] = sha(p)
    original_manifest = load(ROOT / 'outputs/frozen_external/stage09b_phaseA_manifest.txt')
    for name, h in original_manifest['files'].items():
        protected[str(ROOT / name)] = h
    for p, h in protected.items():
        assert sha(p).lower() == h.lower(), p
    save('PROTECTED_INPUTS_BEFORE.json', protected)
    expected_env = sources['environment']
    env = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {k: importlib.metadata.version(k) for k in expected_env['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert env == expected_env
    ns, helper_hashes = risk_helpers()
    ids = load(FTW / 'MODEL_INPUT_ROW_ORDER.json')
    assert len(ids) == len(set(ids)) == 18000 and all((isinstance(i, str) and i.startswith('0') and (len(i) == 20) for i in ids))
    assert load(FTW / 'MODEL_FEATURE_ORDER_192.json') == FEATURES
    x = np.load(target_cfg['matrix_path'], mmap_mode='r', allow_pickle=False)
    assert x.shape == (18000, 192) and x.dtype == np.float32 and np.isfinite(x).all()
    target_columns = ['src_id', 'sample_id', 'city', 'block_id', 'reported_native_union_group_id', 'reported_native_union_group_size']
    meta = pq.read_table(target_cfg['master_path'], columns=target_columns).to_pandas()
    assert meta.src_id.tolist() == meta.sample_id.tolist() == ids and set(meta.city) == {'FortWorth'}
    assert meta.reported_native_union_group_id.nunique() == 17870
    group_size = meta.groupby('reported_native_union_group_id').sample_id.transform('size').to_numpy(np.int64)
    assert np.array_equal(group_size, meta.reported_native_union_group_size.to_numpy())
    weights = 1 / group_size.astype(np.float64)
    source_split = pd.read_csv(DEV_SPLITS, dtype={'block_id': str})
    definition = load(DEFINITIONS)
    assert definition['features'] == FEATURES
    source_arrays = {}
    source_indices = {}
    source_rows = []
    for city in SOURCES:
        frame = source_city_read(city)
        sx = frame[FEATURES].to_numpy(np.float32, copy=False)
        sy = frame['class'].to_numpy(np.int64, copy=False)
        assert sx.shape == (18000, 192) and np.isfinite(sx).all() and (np.bincount(sy, minlength=3).tolist() == [6000] * 3)
        for seed in SEEDS:
            part = source_split.loc[(source_split.city == city) & (source_split.seed == seed)]
            groups = {s: set(part.loc[part.split == s, 'block_id']) for s in ['train', 'validation', 'test']}
            assert all((not groups[a] & groups[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]))
            idx = np.flatnonzero(frame.block_id.astype(str).isin(groups['train']).to_numpy())
            ref = next((r for r in definition['models'] if r['city'] == city and r['seed'] == seed))['partitions']['train']
            assert arrsha(idx) == ref['index_sha256'] and arrsha(sx[idx]) == ref['float32_matrix_sha256']
            assert arrsha(sy[idx]) == ref['int64_label_sha256'] and idsha(frame.iloc[idx].sample_id) == ref['ordered_sample_id_sha256']
            counts = np.bincount(sy[idx], minlength=3)
            assert counts.min() >= 5
            source_indices[city, seed] = idx
            source_rows.append({'source_city': city, 'seed': seed, 'train_samples': len(idx), 'train_blocks': len(groups['train']), 'source_class_support_counts': counts.tolist(), 'train_matrix_sha256': arrsha(sx[idx]), 'KNOWN_CHINESE_source_class_sha256': arrsha(sy[idx]), 'ordered_train_ID_sha256': idsha(frame.iloc[idx].sample_id), 'row_indices_sha256': arrsha(idx), 'target_labels_used': False})
        source_arrays[city] = (sx, sy)
        del frame
        gc.collect()
        pa.default_memory_pool().release_unused()
    blocks = pd.read_csv(FTW / 'FortWorth_BLOCK_SPLITS_LABEL_BLIND.csv', dtype={'block_id': str})
    test_indices = {}
    test_rows = []
    test_checks = []
    for seed in SEEDS:
        mapping = blocks.loc[blocks.seed == seed].set_index('block_id')['split'].to_dict()
        assert len(mapping) == 315 and set(mapping) == set(meta.block_id)
        assigned = meta.block_id.map(mapping)
        assert meta.assign(subset=assigned).groupby('reported_native_union_group_id').subset.nunique().max() == 1
        idx = np.array(target_cfg['test_indices_by_seed'][str(seed)], np.int64)
        assert idx.tolist() == np.flatnonzero((assigned == 'test').to_numpy()).tolist()
        test_indices[seed] = idx
        tid = [ids[i] for i in idx]
        for i in idx:
            test_rows.append({'seed': seed, 'src_id': ids[i], 'sample_id': ids[i], 'input_row_index': int(i), 'block_id': meta.iloc[i].block_id, 'native_group_id': meta.iloc[i].reported_native_union_group_id, 'primary_weight': 1, 'native_equal_weight': float(weights[i])})
        test_checks.append({'seed': seed, 'test_samples': len(idx), 'test_blocks': len(set(meta.iloc[idx].block_id)), 'ordered_test_ID_sha256': idsha(tid), 'sorted_test_ID_sha256': idsha(tid, sort=True).upper(), 'target_float32_bytes_sha256': arrsha(x[idx]), 'native_groups_do_not_cross_subsets': True})
    assert sum((len(i) for i in test_indices.values())) == 12180
    csvout('FTW_FIVE_SEED_TEST_IDS_AND_WEIGHTS.csv', test_rows)
    pd.DataFrame({'src_id': ids, 'sample_id': ids, 'native_group_id': meta.reported_native_union_group_id, 'native_group_size': group_size, 'primary_weight': 1, 'native_equal_weight': weights}).to_parquet(OUT / 'ALL18K_SCHEME_B_FROZEN_WEIGHTS.parquet', index=False, compression='zstd')
    save('CHINESE_SOURCE_TRAIN_REFERENCE_MANIFEST.json', source_rows)
    cal = pd.read_csv(CALIBRATORS, dtype=str, keep_default_na=False)
    assert set(cal.risk_model) == {'R1', 'R4'} and len(cal) == 2
    calibrators = {r['risk_model']: r for r in cal.to_dict('records')}
    assert calibrators['R1']['predictor'] == 'PCD_5NN' and calibrators['R4']['predictor'] == 'mean_entropy'
    for c in calibrators.values():
        assert c['outcome'] == 'actual_macro_gap' and c['external_outcomes_used'] == 'False'
        assert sha(ROOT / c['development_table_path']).upper() == c['development_table_sha256']
    with (OUT / 'ORIGINAL_RISK_CALIBRATORS_FROZEN_COPY.csv').open('xb') as f:
        f.write(CALIBRATORS.read_bytes())
    assert sha(OUT / 'ORIGINAL_RISK_CALIBRATORS_FROZEN_COPY.csv') == sha(CALIBRATORS)
    register = {'single_source_models': sources['models'], 'POOLED5_models': pooled['models'], 'calibrator_path': str(CALIBRATORS), 'calibrator_sha256': sha(CALIBRATORS), 'exact_calibrator_CSV_strings': calibrators, 'CSV_coefficient_precision': 'Original frozen ten-decimal CSV; no refit, no recovery of unstored higher-precision in-memory regression coefficients'}
    save('MODEL_AND_CALIBRATOR_REGISTER.json', register)
    resources = resource()
    assert resources['passed'], resources
    contract = {'locked_at': now(), 'stage': 'FortWorth Stage09B Phase A', 'authorization': 'Author explicitly approved 25 single + 5 pooled predictions, 5 uniform Ensembles, frozen R1/R4; no target outcomes or target training.', 'target_city': 'FortWorth', 'sources_order': SOURCES, 'fixed_seeds': SEEDS, 'class_order': [0, 1, 2], 'model_features': FEATURES, 'model_feature_dtype': 'float32', 'classifier_preprocessing': 'NONE; L2 only within original risk geometry helper', 'single_model_count': 25, 'pooled_model_count': 5, 'ensemble': 'np.mean(five source float32 probability arrays in original source order, axis=0); argmax class order[0,1,2]', 'prediction_iteration_rule': 'Corresponding seed model, iteration_range=(0,best_iteration+1); no use of all physical trees or target-based round selection', 'calibrators': calibrators, 'risk_prediction_rule': 'intercept + coefficient * source-direction five-seed mean predictor; no clipping or refitting', 'coefficient_precision': 'Read canonical frozen CSV strings at 10 decimal places; original Stage09B serialized no higher-precision regression object. This numerical provenance difference is disclosed, not silently refit.', 'R1_definition': 'Original exact float32 L2 cosine-5NN; for each target point use ONLY its predicted class to select matching KNOWN CHINESE source-train class support; mean five nearest distances. No true target class.', 'R4_definition': 'Cast model probabilities float64, clip[1e-15,1], do not renormalize; -sum(p*ln(p))/ln(3)', 'risk_aggregation': 'Point mean within each fixed test seed, then unweighted mean of five seed means; ddof=1 seed std. Calibrate mean PCD and mean entropy for five single-source directions only.', 'other_original_risk_diagnostics': 'Retain Global_5NN and PredExpansion_5NN as original diagnostics; no post-hoc switching among risk candidates', 'high_risk_rule': 'predicted or actual Macro-F1 gap >= 0.05; threshold fixed at 0.05', 'prospective_metrics': {'primary': 'original point weights=1 on fixed test IDs, fixed three classes; Macro-F1 mean three class F1, Expansion-F1=class2 F1, zero_division=0', 'secondary': ['Accuracy', 'Balanced Accuracy', 'Macro Precision/Recall', 'Weighted F1', 'class0/1/2 Precision/Recall/F1', '3x3 CM rows=true columns=predicted'], 'G_macro': 'local-reference Macro-F1 minus source Macro-F1 on exactly the SAME target seed test IDs', 'G_expansion': 'local-reference Expansion-F1 minus source Expansion-F1 on exactly the SAME target seed test IDs', 'five_seed_summary': 'mean and sample std ddof=1; no geographic IID interpretation of source edges or seed runs', 'methods_compared': ['all five singles', 'mean single metrics', 'POOLED5', 'ENSEMBLE5', 'separately authorized target reference'], 'oracle': 'Retrospective best/worst single is descriptive, never a deployable source-selection or fitting rule', 'risk_validation': 'Frozen R1/R4 predict mean Macro gap only; MAE/RMSE and descriptive Pearson/Spearman over five shared-target directions; high-risk >=0.05; AUROC only if both actual classes present; no IID-city p inference', 'missing_class_rule': 'Report absent test classes without resplitting; fixed class set and zero_division rule retained'}, 'scheme_B': {'keep_all_original_points': 18000, 'native_groups': 17870, 'duplicate_groups': 130, 'primary_weight': 1, 'sensitivity_weight': '1/original native group size on exact same held-out points, both source and local reference sides', 'risk_features_and_calibration': 'Original point means and original calibrators remain the primary frozen risk predictions, no reweighting to optimize future risk errors', 'no_resampling_or_training_reweighting': True, 'no_dedup_or_refill': True, 'label_conflicts': 'Not checked now; if later-revealed group labels conflict, preserve evidence and stop for methodological review, no silent majority relabel/drop'}, 'target_labels_or_target_performance_read': False, 'Chinese_source_train_class_read': True, 'why_source_class_is_permitted': 'Needed by original predicted-class PCD support; source file contains only five Chinese development cities', 'target_metadata_columns_read': target_columns, 'target_model_matrix_path': target_cfg['matrix_path'], 'target_metadata_path': target_cfg['master_path'], 'test_checks': test_checks, 'environment': env, 'threadpools': threadpool_info(), 'thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}, 'resources': resources, 'pure_original_risk_helper_AST_sha256': helper_hashes, 'code_sha256': {'runner': sha(Path(__file__)), 'verifier': sha(OUT / 'VERIFY_AND_REPORT_PHASE_A.py'), 'original_phaseA': sha(ORIGINAL_A)}, 'method_and_input_files': {str(p): sha(p) for p in [OUT / 'FTW_FIVE_SEED_TEST_IDS_AND_WEIGHTS.csv', OUT / 'ALL18K_SCHEME_B_FROZEN_WEIGHTS.parquet', OUT / 'CHINESE_SOURCE_TRAIN_REFERENCE_MANIFEST.json', OUT / 'MODEL_AND_CALIBRATOR_REGISTER.json', OUT / 'ORIGINAL_RISK_CALIBRATORS_FROZEN_COPY.csv']}, 'input_sha256': protected, 'extraction_provenance_status': proof['status'], 'extraction_limits': 'FTW uses explicit per-year native projection, no scale argument, sorted mosaic, tileScale8 and geometries true versus original Stage09A2 defaults/scale10/tileScale16/geometries false. Independently documented author GEE grid summary, not CSV metadata or old extraction byte-equivalence.', 'models_provenance': 'Chinese singles and POOLED5 are post-review reconstructions passed historical checked-input output equivalence; not original bytes and not equality proof on arbitrary new inputs.', 'phase_B_not_authorized': True, 'target_reference_training_authorized': False, 'no_Johannesburg_result_based_method_selection': True}
    save('METHOD_EXECUTION_CONTRACT.json', contract)
    for p in [OUT / 'METHOD_EXECUTION_CONTRACT.json'] + [Path(k) for k in contract['method_and_input_files']]:
        p.chmod(stat.S_IREAD)
    event('PREFLIGHT_CONTRACT_FROZEN', single_models=25, pooled_models=5, test_sample_seed_rows=12180, available_RAM_GiB=resources['available_RAM_bytes'] / 2 ** 30)
    return (sources['models'], pooled['models'], calibrators, x, meta, test_indices, source_arrays, source_indices, ns)

def save_predictions(model_name, seed, idx, probability, meta, weights, risk, model_sha, input_sha):
    yhat = probability.argmax(axis=1).astype(np.int8)
    p = probability.astype(np.float64)
    clipped = np.clip(p, 1e-15, 1.0)
    entropy = -(clipped * np.log(clipped)).sum(axis=1) / math.log(3.0)
    n = len(idx)
    frame = {'sample_id': meta.iloc[idx].sample_id.tolist(), 'src_id': meta.iloc[idx].src_id.tolist(), 'target_city': ['FortWorth'] * n, 'seed': [seed] * n, 'source_city_or_model': [model_name] * n, 'prob_class0': p[:, 0], 'prob_class1': p[:, 1], 'prob_class2': p[:, 2], 'predicted_class': yhat, 'PCD_5NN_sample': risk['PCD_5NN_sample'] if risk is not None else np.full(n, np.nan), 'Global_5NN_sample': risk['Global_5NN_sample'] if risk is not None else np.full(n, np.nan), 'entropy': entropy, 'input_row_index': idx, 'block_id': meta.iloc[idx].block_id.tolist(), 'native_group_id': meta.iloc[idx].reported_native_union_group_id.tolist(), 'primary_weight': np.ones(n, np.int8), 'native_equal_weight': weights[idx], 'model_sha256': [model_sha] * n, 'test_input_bytes_sha256': [input_sha] * n, 'input_version': ['FTW_STAGE09A2_LABEL_BLIND_V1_WITH_PROVENANCE_V2'] * n}
    path = OUT / 'runs' / f'{model_name}__seed{seed}.parquet'
    path.parent.mkdir(exist_ok=True)
    assert not path.exists()
    pq.write_table(pa.table(frame), path, compression='zstd')
    if risk is not None:
        assert np.array_equal(entropy, risk['entropy'])
    return path

def check_probability(p, n):
    assert p.dtype == np.float32 and p.shape == (n, 3) and np.isfinite(p).all()
    assert np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(axis=1), 1, atol=1e-06, rtol=0)

def main():
    singles, pools, cal, x, meta, tests, source_arrays, source_idx, helpers = preflight()
    save('PHASE_A_AUTHORIZATION_CONSUMED.json', {'at': now(), 'single_model_calls': 25, 'pooled_model_calls': 5, 'ensemble_computations': 5, 'training_calls_allowed': 0, 'target_label_revelation_allowed': False})
    weights = 1 / meta.reported_native_union_group_size.to_numpy(np.float64)
    receipts = []
    risk_rows = []
    paths = []
    for seed in SEEDS:
        idx = tests[seed]
        target = x[idx]
        input_sha = arrsha(target)
        probability_cache = []
        for city in SOURCES:
            rec = next((m for m in singles if m['source_city'] == city and m['seed'] == seed))
            model = XGBClassifier()
            model.load_model(rec['model_path'])
            assert model.n_features_in_ == 192 and model.classes_.tolist() == [0, 1, 2] and (model.best_iteration == rec['best_iteration'])
            started = now()
            timer = time.perf_counter()
            probability = model.predict_proba(target, iteration_range=(0, int(model.best_iteration) + 1))
            check_probability(probability, len(idx))
            sx, sy = source_arrays[city]
            ix = source_idx[city, seed]
            risk = helpers['label_free_risk_samples'](target, probability, sx[ix], sy[ix])
            assert np.isfinite(risk['PCD_5NN_sample']).all() and np.isfinite(risk['Global_5NN_sample']).all() and np.isfinite(risk['entropy']).all()
            assert np.all((risk['PCD_5NN_sample'] >= 0) & (risk['PCD_5NN_sample'] <= 2))
            path = save_predictions(city, seed, idx, probability, meta, weights, risk, rec['sha256'], input_sha)
            row = {'source_city': city, 'target_city': 'FortWorth', 'seed': seed, 'target_test_samples': len(idx), 'source_reference_samples': len(ix), 'PCD_5NN': risk['PCD_5NN'], 'Global_5NN': risk['Global_5NN'], 'PredExpansion_5NN': risk['PredExpansion_5NN'], 'mean_entropy': risk['mean_entropy'], 'target_label_used_in_risk_features': False}
            for name, predictor in [('R1', 'PCD_5NN'), ('R4', 'mean_entropy')]:
                row[name + '_predicted_macro_gap_seed'] = float(cal[name]['intercept']) + float(cal[name]['coefficient']) * row[predictor]
            risk_rows.append(row)
            paths.append(path)
            probability_cache.append(probability)
            receipts.append({'source_city_or_model': city, 'seed': seed, 'started_at': started, 'finished_at': now(), 'seconds': time.perf_counter() - timer, 'prediction_calls': 1, 'risk_calls': 1, 'fit_calls': 0, 'model_sha256': rec['sha256'], 'best_iteration': int(model.best_iteration), 'iteration_range': [0, int(model.best_iteration) + 1], 'model_output_dtype': 'float32', 'stored_probability_dtype': 'float64_lossless_cast', 'prediction_path': str(path), 'prediction_sha256': sha(path), 'test_samples': len(idx), 'target_input_bytes_sha256': input_sha})
            event('SINGLE_PREDICTION_AND_RISK_SAVED', seed=seed, source=city, samples=len(idx))
            del model
            gc.collect()
        ens = np.mean(probability_cache, axis=0)
        check_probability(ens, len(idx))
        source_hash = hashlib.sha256(''.join((next((m['sha256'] for m in singles if m['source_city'] == c and m['seed'] == seed)) for c in SOURCES)).encode()).hexdigest()
        path = save_predictions('ENSEMBLE5', seed, idx, ens, meta, weights, None, source_hash, input_sha)
        paths.append(path)
        receipts.append({'source_city_or_model': 'ENSEMBLE5', 'seed': seed, 'prediction_calls': 0, 'ensemble_computations': 1, 'fit_calls': 0, 'source_model_combined_sha256': source_hash, 'members': SOURCES, 'each_weight': 0.2, 'prediction_path': str(path), 'prediction_sha256': sha(path), 'test_samples': len(idx)})
        rec = next((m for m in pools if m['seed'] == seed))
        model = XGBClassifier()
        model.load_model(rec['model_path'])
        assert model.n_features_in_ == 192 and model.classes_.tolist() == [0, 1, 2] and (model.best_iteration == rec['model_attributes']['best_iteration'])
        probability = model.predict_proba(target, iteration_range=(0, int(model.best_iteration) + 1))
        check_probability(probability, len(idx))
        path = save_predictions('POOLED5', seed, idx, probability, meta, weights, None, rec['model_sha256'], input_sha)
        paths.append(path)
        receipts.append({'source_city_or_model': 'POOLED5', 'seed': seed, 'prediction_calls': 1, 'fit_calls': 0, 'model_sha256': rec['model_sha256'], 'best_iteration': int(model.best_iteration), 'iteration_range': [0, int(model.best_iteration) + 1], 'prediction_path': str(path), 'prediction_sha256': sha(path), 'test_samples': len(idx), 'model_provenance': 'POST_REVIEW_HISTORICALLY_EQUIVALENT_RECONSTRUCTION'})
        event('SEED_ALL_METHODS_SAVED', seed=seed, methods=7, samples_each=len(idx))
        del model, probability_cache
        gc.collect()
    combined = pa.concat_tables([pq.read_table(path) for path in paths])
    assert combined.num_rows == 85260
    path = OUT / 'FTW_PHASE_A_ALL_SAMPLE_PREDICTIONS.parquet'
    pq.write_table(combined, path, compression='zstd')
    seed_df = pd.DataFrame(risk_rows)
    assert len(seed_df) == 25
    csvout('FTW_PHASE_A_RISK_BY_SOURCE_SEED.csv', risk_rows)
    directions = []
    for source in SOURCES:
        group = seed_df.loc[seed_df.source_city == source]
        assert len(group) == 5
        row = {'source_city': source, 'target_city': 'FortWorth', 'direction': source + ' -> FortWorth', 'seed_count': 5, 'target_labels_used': False}
        for k in ['PCD_5NN', 'Global_5NN', 'PredExpansion_5NN', 'mean_entropy']:
            row[k] = float(group[k].mean())
            row[k + '_seed_std'] = float(group[k].std(ddof=1))
        for name, predictor in [('R1', 'PCD_5NN'), ('R4', 'mean_entropy')]:
            row[name + '_predicted_macro_gap'] = float(cal[name]['intercept']) + float(cal[name]['coefficient']) * row[predictor]
            row[name + '_predicted_high_risk'] = row[name + '_predicted_macro_gap'] >= 0.05
        directions.append(row)
    csvout('FTW_PHASE_A_FROZEN_DIRECTION_RISK.csv', directions)
    save('PREDICTION_AND_RISK_RECEIPTS.json', receipts)
    protected = load(OUT / 'PROTECTED_INPUTS_BEFORE.json')
    assert all((sha(p).lower() == h.lower() for p, h in protected.items()))
    files = paths + [path, OUT / 'FTW_PHASE_A_RISK_BY_SOURCE_SEED.csv', OUT / 'FTW_PHASE_A_FROZEN_DIRECTION_RISK.csv', OUT / 'PREDICTION_AND_RISK_RECEIPTS.json', OUT / 'METHOD_EXECUTION_CONTRACT.json', OUT / 'MODEL_AND_CALIBRATOR_REGISTER.json', OUT / 'CHINESE_SOURCE_TRAIN_REFERENCE_MANIFEST.json', OUT / 'FTW_FIVE_SEED_TEST_IDS_AND_WEIGHTS.csv', OUT / 'ALL18K_SCHEME_B_FROZEN_WEIGHTS.parquet', OUT / 'ORIGINAL_RISK_CALIBRATORS_FROZEN_COPY.csv']
    manifest = {'status': 'FTW_STAGE09B_PHASE_A_FROZEN_LABEL_BLIND', 'frozen_at': now(), 'files': {str(p): sha(p) for p in files}, 'input_files': protected, 'prediction_keys': 35, 'single_source_keys': 25, 'pooled_keys': 5, 'ensemble_keys': 5, 'sample_prediction_rows': 85260, 'direction_risk_rows': 5, 'risk_models': ['R1_PCD_5NN', 'R4_mean_entropy'], 'risk_model_prediction_cells': 10, 'target_labels_read': False, 'target_performance_computed': False, 'actual_gap_computed': False, 'risk_residuals_computed': False, 'target_reference_fit_calls': 0, 'all_fit_calls': 0, 'model_predict_calls': 30, 'risk_recalibration_calls': 0, 'original_CSV_calibrator_precision_preserved': True, 'source_model_weights_changed': False, 'source_extraction_difference_disclosure_preserved': True, 'phase_B_authorization': False}
    save('FTW_PHASE_A_FREEZE_MANIFEST.json', manifest)
    for p in files + [OUT / 'FTW_PHASE_A_FREEZE_MANIFEST.json']:
        p.chmod(stat.S_IREAD)
    event('PHASE_A_FROZEN', sample_rows=85260, risk_directions=5, model_predict_calls=30, target_labels_read=False)
if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (OUT / 'EXECUTION_FAILURE.txt').open('x', encoding='utf-8') as f:
            f.write(traceback.format_exc())
        raise
