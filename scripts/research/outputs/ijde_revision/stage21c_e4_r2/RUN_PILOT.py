# Project research code; see LICENSE and provenance/source_map.csv.
"""Authorized one-fit reconstruction: Shenzhen, seed20261008 ONLY.
Preflight: python -B .../RUN_PILOT.py --preflight-only
Execution: python -B .../RUN_PILOT.py --fit-once
No legacy main, no calibration, no other model fit. Persistent exclusive fit guard.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse, ctypes, gc, hashlib, importlib.metadata, importlib.util, json, math, os, platform, shutil, subprocess, sys, time, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost
from threadpoolctl import threadpool_info
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_r2'
R1 = ROOT / 'docs/ijde_revision/stage21c_e4_r1'
SEED = 20261008
SOURCE = 'Shenzhen'
TARGETS = ['Chengdu', 'Hangzhou']
FEATURES = [f'A{i:02d}_{year}' for year in (2020, 2022, 2024) for i in range(64)]
MODEL = OUT / 'models/Shenzhen__seed20261008__reconstructed.ubj'
MODEL.parent.mkdir(parents=True, exist_ok=True)
DOC.mkdir(parents=True, exist_ok=True)

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def clean(x):
    if isinstance(x, (float, np.floating)) and (not math.isfinite(x)):
        return '__float_nan__' if math.isnan(x) else str(x)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x

def save(p, obj):
    p.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def arrsha(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()

def ordered_id_sha(s):
    return hashlib.sha256('\n'.join(map(str, s)).encode()).hexdigest()

def sorted_id_sha(s):
    return hashlib.sha256('\n'.join(sorted(map(str, s))).encode()).hexdigest()

def resource():

    class Mem(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended')]
    m = Mem()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {'checked_at': now(), 'available_ram_bytes': m.available, 'total_ram_bytes': m.total, 'free_disk_bytes': shutil.disk_usage(ROOT).free, 'ram_gate_bytes': 2 * 2 ** 30, 'disk_gate_bytes': 5 * 2 ** 30, 'passed': m.available >= 2 * 2 ** 30 and shutil.disk_usage(ROOT).free >= 5 * 2 ** 30}

def event(name, **fields):
    record = {'at': now(), 'event': name, **fields}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(record), ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(clean(record), ensure_ascii=True), flush=True)

def protected_files():
    for current, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ('.git', 'node_modules', '__pycache__') and Path(current, d) not in (OUT, DOC)]
        for n in names:
            yield Path(current, n)

def protect():
    path = OUT / 'PROTECTED_INPUTS_BEFORE.json'
    if not path.exists():
        save(path, {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_files()})
    expected = load(path)
    changed = [n for n, h in expected.items() if not (ROOT / n).is_file() or sha(ROOT / n) != h]
    if changed:
        raise RuntimeError('PROTECTED_INPUT_CHANGED: ' + str(changed))
    return len(expected)

def original_helper():
    p = ROOT / 'scripts/02_baseline_experiment.py'
    spec = importlib.util.spec_from_file_location('stage03_original_for_one_r2_pilot', p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def read_selected_rows(path, columns, mask):
    """Bounded batches from the SAME file; retain original row order, then hash.
    No feature transformation, row sorting, sampling or model-parameter change.
    """
    selected = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=1024, columns=columns, use_threads=False):
        frame = batch.to_pandas(use_threads=False)
        keep = mask(frame)
        if keep.any():
            selected.append(frame.loc[keep].copy())
    result = pd.concat(selected, ignore_index=True)
    del selected, parquet
    gc.collect()
    pa.default_memory_pool().release_unused()
    return result

def preflight():
    count = protect()
    design = load(R1 / 'evidence/RECONSTRUCTION_PILOT_DESIGN.json')
    expected_gates = {'probability_max_abs_error': 1e-07, 'probability_mean_abs_error': 1e-08, 'prediction_agreement_fraction': 1.0, 'per_sample_entropy_max_abs_error': 1e-06, 'mean_entropy_abs_error': 1e-07, 'macro_expansion_f1_abs_error_vs_10dp_archive': 5e-10, 'confusion_matrix_count_mismatches': 0, 'reload_probability_bitwise_equal': True}
    assert design['pilot_key'] == {'source_city': SOURCE, 'seed': SEED} and design['gates'] == expected_gates
    old_frozen = load(ROOT / 'outputs/frozen_external/stage09b_phaseA_manifest.txt')
    assert all((sha(ROOT / n) == h.lower() for n, h in old_frozen['files'].items()))
    prior = load(R1 / 'evidence/PROTECTED_FILES_BEFORE.json')
    files = ['config.json', 'scripts/02_baseline_experiment.py', 'scripts/09b_phaseA_freeze_external_predictions.py', 'outputs/tables/stage07_spatial_splits.csv', 'outputs/tables/stage07_same_city_runs.csv', 'outputs/tables/stage09b_external_single_source.csv', 'outputs/tables/stage09b_external_block_splits.csv']
    assert all((sha(ROOT / n) == prior[n] for n in files))
    packages = {k: importlib.metadata.version(k) for k in ('xgboost', 'numpy', 'pandas', 'pyarrow', 'scikit-learn', 'scipy')}
    old_env = load(R1 / 'evidence/CURRENT_ENVIRONMENT.json')
    assert packages == old_env['packages'] and platform.python_version() == old_env['python']
    dll = Path(xgboost.__file__).parent / 'lib/xgboost.dll'
    assert sha(dll) == old_env['xgboost_dll_sha256']
    config = load(ROOT / 'config.json')
    cfg = config['stage_03']
    expected_xgb = {'n_estimators': 400, 'max_depth': 6, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'min_child_weight': 1.0, 'reg_lambda': 1.0, 'early_stopping_rounds': 30, 'tree_method': 'hist', 'n_jobs': 4}
    assert cfg['models']['XGBoost'] == expected_xgb and cfg['random_seeds'] == list(range(20261008, 20261013))
    assert not set(FEATURES) & {'city', 'class', 'sample_id', 'longitude', 'latitude', 'block_id', 'D_20_22', 'D_22_24', 'D_20_24'}
    source = read_selected_rows(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', ['sample_id', 'city', 'class', 'block_id'] + FEATURES, lambda f: f.city == SOURCE)
    x = source[FEATURES].to_numpy(np.float32, copy=False)
    y = source['class'].to_numpy(np.int64, copy=False)
    assert x.shape == (18000, 192) and np.isfinite(x).all() and (np.bincount(y, minlength=3).tolist() == [6000] * 3)
    blocks = pd.read_csv(ROOT / 'outputs/tables/stage07_spatial_splits.csv', dtype={'block_id': str})
    part = blocks.loc[(blocks.city == SOURCE) & (blocks.seed == SEED)]
    groups = {name: np.flatnonzero(source.block_id.astype(str).isin(set(part.loc[part.split == name, 'block_id'])).to_numpy()) for name in ('train', 'validation', 'test')}
    joined = np.concatenate(list(groups.values()))
    assert len(joined) == len(np.unique(joined)) == 18000
    definitions = load(R1 / 'evidence/ALL_25_SOURCE_DEFINITIONS.json')
    reference = next((r for r in definitions['models'] if r['city'] == SOURCE and r['seed'] == SEED))
    for name, idx in groups.items():
        r = reference['partitions'][name]
        assert len(idx) == r['rows'] and source.iloc[idx].block_id.nunique() == r['blocks']
        assert arrsha(idx.astype(np.int64)) == r['index_sha256'] and arrsha(x[idx]) == r['float32_matrix_sha256']
        assert arrsha(y[idx]) == r['int64_label_sha256'] and ordered_id_sha(source.iloc[idx].sample_id) == r['ordered_sample_id_sha256']
        assert sorted_id_sha(source.iloc[idx].sample_id) == r['sorted_sample_id_sha256']
        assert np.bincount(y[idx], minlength=3).tolist() == r['class_counts']
    target_frames = {}
    target_x = {}
    target_refs = load(R1 / 'evidence/PILOT_HISTORICAL_REFERENCE_AUDIT.json')['records']
    external_splits = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_block_splits.csv', dtype={'block_id': str})
    for city in TARGETS:
        test_blocks = set(external_splits.loc[(external_splits.city == city) & (external_splits.seed == SEED) & (external_splits.split == 'test'), 'block_id'])
        df = read_selected_rows(ROOT / f'data/processed/external/{city}_External_AEF_195D.parquet', ['sample_id', 'city', 'block_id'] + FEATURES, lambda f: f.block_id.isin(test_blocks))
        matrix = df[FEATURES].to_numpy(np.float32, copy=False)
        r = next((v for v in target_refs if v['target_city'] == city))
        assert len(df) == r['test_rows'] and len(test_blocks) == r['test_blocks'] and np.isfinite(matrix).all()
        assert arrsha(matrix) == r['target_float32_matrix_sha256'] and ordered_id_sha(df.sample_id) == r['ordered_sample_id_sha256']
        assert sorted_id_sha(df.sample_id) == r['sorted_sample_id_sha256']
        target_frames[city] = df[['sample_id', 'city', 'block_id']].copy()
        target_x[city] = matrix
        del df
        gc.collect()
        pa.default_memory_pool().release_unused()
    gee = load(R1 / 'manual_validation/audit_data/OLD_AEF_NUMERIC_SUMMARY.json')
    assert gee['points'] == 21 and gee['point_years'] == 63 and (gee['components'] == 4032) and (gee['failed_components'] == 0)
    assert gee['tolerance'] == 1e-07 and gee['max_abs_error'] <= 1e-07
    for name, h in load(R1 / 'manual_validation/audit_data/RAW_INPUT_SHA256.json').items():
        assert sha(R1 / 'manual_results' / name) == h
    environment = {'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(), 'packages': packages, 'xgboost_dll_sha256': sha(dll), 'cpu_logical': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}, 'threadpool_info': threadpool_info(), 'historical_stage09b_binary_environment_not_archived': True}
    contract = {'source_city': SOURCE, 'seed': SEED, 'authorization': 'Author explicitly authorized one Shenzhen/20261008 reconstruction; no other source fit.', 'gates': expected_gates, 'expected_stage07_fitted_iterations': 255, 'features': FEATURES, 'feature_dtype': 'float32', 'preprocessing': 'No scaler or L2 normalization', 'configured_xgb': expected_xgb, 'helper_and_runner_hashes': {n: sha(ROOT / n) for n in files[:3]} | {'runner': sha(Path(__file__)), 'reload_checker': sha(OUT / 'RELOAD_CHECK.py')}, 'historical_input_hashes': {n: sha(ROOT / n) for n in files}, 'original_phaseA_hashes': old_frozen['files'], 'fixed_environment': environment, 'source_partitions': reference['partitions'], 'historical_target_references': target_refs, 'gee_audit': {'old_point_status': gee['scope_status'], 'point_years': 63, 'components': 4032, 'max_abs_error': gee['max_abs_error'], 'mean_abs_error': gee['mean_abs_error'], 'cloud_project': 'NOT_RECORDED', 'online_source': 'NOT_FULLY_ARCHIVED', 'ghsl_full_wkt': 'PENDING'}}
    lock = OUT / 'LOCKED_EXECUTION_CONTRACT_V2.json'
    if lock.exists():
        assert load(lock)['contract'] == clean(contract), 'LOCKED_CONTRACT_CHANGED'
    else:
        save(lock, {'locked_at': now(), 'contract': contract})
    source = source[['sample_id', 'city', 'class', 'block_id']].copy()
    gc.collect()
    pa.default_memory_pool().release_unused()
    resources = resource()
    save(OUT / 'PREFLIGHT_AUDIT.json', {'checked_at': now(), 'passed': resources['passed'], 'protected_files': count, 'old_frozen_hashes_match': True, 'source_partition_hashes_match': True, 'target_test_hashes_match': True, 'target_labels_used_for_fitting': False, 'target_outcomes_read_before_fit': False, 'input_counts': {'train': len(groups['train']), 'validation': len(groups['validation']), 'test': len(groups['test'])}, 'historical_target_test_counts': {c: len(target_frames[c]) for c in TARGETS}, 'resources': resources, 'environment': environment, 'contract_sha256': sha(lock), 'fit_calls': 0, 'reader_version': 'v2 bounded 1024-row original-order batches', 'all_source_and_target_arrays_equal_locked_r1_hashes': True})
    if not resources['passed']:
        raise RuntimeError('RESOURCE_PREFLIGHT_FAILED_WITHOUT_TRAINING')
    return (source, x, y, groups, target_frames, target_x, cfg, environment)

def model_attributes(model):
    return {'best_iteration': int(model.best_iteration), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist(), 'num_boosted_rounds': int(model.get_booster().num_boosted_rounds())}

def execute_fit():
    source, x, y, groups, target_frames, target_x, cfg, environment = preflight()
    guard = OUT / 'SINGLE_FIT_AUTHORIZATION_CONSUMED.json'
    if guard.exists():
        raise RuntimeError('ONE_FIT_ALREADY_RESERVED_OR_CONSUMED; REFUSING_TO_FIT_AGAIN')
    helper = original_helper()
    model = helper.make_model('XGBoost', 'land_cover', SEED, cfg)
    before_params = model.get_params(deep=True)
    assert before_params['n_estimators'] == 400 and before_params['early_stopping_rounds'] == 30 and (before_params['random_state'] == SEED)
    resources = resource()
    save(OUT / 'PREFIT_RESOURCE_CHECK.json', resources)
    if not resources['passed']:
        raise RuntimeError('RESOURCE_GATE_FAILED_BEFORE_FIT')
    with guard.open('x', encoding='utf-8') as f:
        json.dump({'reserved_at': now(), 'source': SOURCE, 'seed': SEED, 'maximum_fit_calls': 1}, f, indent=2)
    event('SINGLE_FIT_STARTED', source=SOURCE, seed=SEED, train_rows=len(groups['train']), validation_rows=len(groups['validation']))
    warnings = []
    start = now()
    model, fit_seconds, fitted_iterations = helper.fit_model(model, 'XGBoost', x[groups['train']], y[groups['train']], x[groups['validation']], y[groups['validation']], warnings, 'Stage21C-E4-R2 authorized single source Shenzhen seed20261008')
    ended = now()
    attrs = model_attributes(model)
    model.save_model(MODEL)
    save(OUT / 'BOOSTER_CONFIG_AFTER_FIT.json', json.loads(model.get_booster().save_config()))
    save(OUT / 'VALIDATION_EVALUATION_HISTORY.json', model.evals_result())
    save(OUT / 'FIT_RECEIPT.json', {'source_city': SOURCE, 'seed': SEED, 'fit_calls': 1, 'started_at': start, 'completed_at': ended, 'training_seconds': fit_seconds, 'fitted_iterations': fitted_iterations, 'model_attributes': attrs, 'model_file': MODEL.relative_to(OUT).as_posix(), 'model_sha256': sha(MODEL), 'unfitted_sklearn_parameters': before_params, 'warnings': warnings, 'contract_sha256': sha(OUT / 'LOCKED_EXECUTION_CONTRACT_V2.json'), 'target_outcomes_used_for_training_or_iteration_selection': False})
    event('SINGLE_FIT_SAVED', fit_seconds=fit_seconds, fitted_iterations=fitted_iterations, num_boosted_rounds=attrs['num_boosted_rounds'], model_sha256=sha(MODEL))
    if fitted_iterations != 255:
        save(OUT / 'PILOT_STATUS.json', {'status': 'PILOT_EQUIVALENCE_FAILED', 'reason': 'STAGE07_ITERATION_GATE_FAILED', 'fit_calls': 1, 'observed_fitted_iterations': fitted_iterations, 'expected': 255, 'no_refit_permitted': True})
        return
    historic_path = ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet'
    historic = pd.read_parquet(historic_path, filters=[('source_city_or_model', '==', SOURCE), ('seed', '==', SEED)])
    assert len(historic) == 5748 and (not historic.duplicated(['target_city', 'sample_id']).any())
    refs = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_single_source.csv')
    refs = refs.loc[(refs.source_city == SOURCE) & (refs.seed == SEED)]
    comparisons = []
    metrics = []
    cache = {}
    aggregate = []
    for city in TARGETS:
        frame = target_frames[city]
        matrix = target_x[city]
        old = historic.loc[historic.target_city == city].set_index('sample_id').loc[frame.sample_id]
        old_p = old[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float64)
        probability = model.predict_proba(matrix)
        assert probability.shape == (len(matrix), 3) and np.isfinite(probability).all()
        new_p = probability.astype(np.float64)
        difference = np.abs(new_p - old_p)
        predicted = np.argmax(new_p, axis=1).astype(np.int64)
        old_class = old.predicted_class.to_numpy(np.int64)
        clip = np.clip(new_p, 1e-15, 1.0)
        entropy = -(clip * np.log(clip)).sum(axis=1) / math.log(3.0)
        old_entropy = old.entropy.to_numpy(float)
        entropy_diff = np.abs(entropy - old_entropy)
        label_frame = pd.read_parquet(ROOT / f'data/processed/external/{city}_External_AEF_195D.parquet', columns=['sample_id', 'class']).set_index('sample_id')
        labels = label_frame.loc[frame.sample_id, 'class'].to_numpy(np.int64)
        current = helper.land_cover_metrics(labels, predicted)
        old_metrics = helper.land_cover_metrics(labels, old_class)
        ref = refs.loc[refs.target_city == city].iloc[0]
        cm_equal = all((current[f'cm_{i}{j}'] == old_metrics[f'cm_{i}{j}'] == int(ref[f'cm_{i}{j}']) for i in range(3) for j in range(3)))
        macro_error = abs(current['macro_f1'] - float(ref.macro_f1))
        exp_error = abs(current['expansion_f1'] - float(ref.expansion_f1))
        gates = {'probability_max': float(difference.max()) <= 1e-07, 'probability_mean': float(difference.mean()) <= 1e-08, 'class_agreement': bool(np.array_equal(predicted, old_class)), 'entropy_max': float(entropy_diff.max()) <= 1e-06, 'mean_entropy': abs(float(entropy.mean() - old_entropy.mean())) <= 1e-07, 'confusion_matrix': cm_equal, 'macro_f1': macro_error <= 5e-10, 'expansion_f1': exp_error <= 5e-10}
        metrics.append({'target_city': city, 'samples': len(frame), 'current': current, 'historical_probability_metrics': old_metrics, 'historical_csv_macro_f1': float(ref.macro_f1), 'historical_csv_expansion_f1': float(ref.expansion_f1), 'macro_f1_archive_rounding_error': macro_error, 'expansion_f1_archive_rounding_error': exp_error, 'probability_max_abs_error': float(difference.max()), 'probability_mean_abs_error': float(difference.mean()), 'probability_identical_components': int((difference == 0).sum()), 'probability_total_components': difference.size, 'predicted_class_agreement': float(np.mean(predicted == old_class)), 'entropy_max_abs_error': float(entropy_diff.max()), 'entropy_mean_abs_error': float(entropy_diff.mean()), 'mean_entropy_abs_error': abs(float(entropy.mean() - old_entropy.mean())), 'gates': gates, 'all_gates_pass': all(gates.values())})
        comp = pd.DataFrame({'source_city': SOURCE, 'seed': SEED, 'target_city': city, 'sample_id': frame.sample_id.to_numpy(), 'true_class': labels, 'historical_class': old_class, 'reconstructed_class': predicted, 'class_equal': predicted == old_class, 'historical_entropy': old_entropy, 'reconstructed_entropy': entropy, 'entropy_abs_error': entropy_diff, 'probability_max_abs_error': difference.max(axis=1), 'probability_mean_abs_error': difference.mean(axis=1)})
        for i in range(3):
            comp[f'historical_prob_class{i}'] = old_p[:, i]
            comp[f'reconstructed_prob_class{i}'] = new_p[:, i]
            comp[f'prob_abs_error_class{i}'] = difference[:, i]
        comp['probability_max_gate_pass'] = comp.probability_max_abs_error <= 1e-07
        comp['entropy_max_gate_pass'] = comp.entropy_abs_error <= 1e-06
        comparisons.append(comp)
        aggregate.append(difference)
        cache[city + '_x'] = matrix
        cache[city + '_probability'] = probability
    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(OUT / 'HISTORICAL_PROBABILITY_COMPARISON.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    inconsistent = comparison.loc[(comparison.probability_max_abs_error > 0) | ~comparison.class_equal | (comparison.entropy_abs_error > 0)].copy()
    inconsistent.to_csv(OUT / 'ALL_NONZERO_DIFFERENCES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    failed = comparison.loc[~comparison.probability_max_gate_pass | ~comparison.class_equal | ~comparison.entropy_max_gate_pass]
    failed.to_csv(OUT / 'FAILED_SAMPLE_GATES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    source_probability = model.predict_proba(x[groups['test']])
    source_pred = np.argmax(source_probability, axis=1)
    source_metrics = helper.land_cover_metrics(y[groups['test']], source_pred)
    same = pd.read_csv(ROOT / 'outputs/tables/stage07_same_city_runs.csv')
    same = same.loc[(same.source_city == SOURCE) & (same.seed == SEED) & (same.model == 'XGBoost') & (same.feature_set == 'AEF-192')].iloc[0]
    source_gate = all((source_metrics[f'cm_{i}{j}'] == int(same[f'cm_{i}{j}']) for i in range(3) for j in range(3))) and max((abs(source_metrics[m] - float(same[m])) for m in ('macro_f1', 'expansion_f1'))) <= 5e-10
    save(OUT / 'SOURCE_HELDOUT_AUDIT.json', {'current': source_metrics, 'historical_macro_f1': float(same.macro_f1), 'historical_expansion_f1': float(same.expansion_f1), 'passed': source_gate, 'samples': len(groups['test'])})
    cache['Shenzhen_test_x'] = x[groups['test']]
    cache['Shenzhen_test_probability'] = source_probability
    np.savez_compressed(OUT / 'RELOAD_INFERENCE_CACHE.npz', **cache)
    save(OUT / 'RELOAD_CONTRACT.json', {'model_file': MODEL.relative_to(OUT).as_posix(), 'model_sha256': sha(MODEL), 'cache_file': 'RELOAD_INFERENCE_CACHE.npz', 'cache_sha256': sha(OUT / 'RELOAD_INFERENCE_CACHE.npz'), 'model_attributes': attrs, 'input_matrix_sha256': {k[:-2]: arrsha(v) for k, v in cache.items() if k.endswith('_x')}})
    all_difference = np.concatenate(aggregate, axis=0)
    save(OUT / 'HISTORICAL_COMPARISON_AUDIT.json', {'targets': metrics, 'total_samples': len(comparison), 'total_probability_components': all_difference.size, 'probability_max_abs_error': float(all_difference.max()), 'probability_mean_abs_error': float(all_difference.mean()), 'nonzero_difference_rows': len(inconsistent), 'failed_sample_rows': len(failed), 'source_heldout_gate_pass': source_gate, 'all_external_gates_pass': all((r['all_gates_pass'] for r in metrics)), 'targets_read_only_after_model_saved': True, 'model_sha256_before_evaluation': sha(MODEL)})
    run = subprocess.run([sys.executable, '-B', str(OUT / 'RELOAD_CHECK.py')], capture_output=True, text=True)
    (OUT / 'RELOAD_PROCESS_STDOUT.txt').write_text(run.stdout, encoding='utf-8')
    (OUT / 'RELOAD_PROCESS_STDERR.txt').write_text(run.stderr, encoding='utf-8')
    reload = load(OUT / 'MODEL_RELOAD_RESULT.json') if (OUT / 'MODEL_RELOAD_RESULT.json').is_file() else {'status': 'FAIL', 'reason': 'NO_RELOAD_RESULT'}
    passed = all((r['all_gates_pass'] for r in metrics)) and source_gate and (run.returncode == 0) and (reload['status'] == 'PASS')
    final = 'PILOT_EQUIVALENCE_PASSED' if passed else 'PILOT_EQUIVALENCE_FAILED'
    save(OUT / 'PILOT_STATUS.json', {'status': final, 'source_city': SOURCE, 'seed': SEED, 'fit_calls': 1, 'other_source_fit_calls': 0, 'historical_external_samples': 5748, 'fitted_iterations': fitted_iterations, 'reload_returncode': run.returncode, 'old_model_bytes_recovered': False, 'checked_input_equivalence_only': True, 'no_automatic_25_model_reconstruction': True})
    event('PILOT_FINISHED', status=final, samples=len(comparison), probability_max_abs_error=float(all_difference.max()), probability_mean_abs_error=float(all_difference.mean()), reload_status=reload['status'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--preflight-only', action='store_true')
    choice.add_argument('--fit-once', action='store_true')
    args = parser.parse_args()
    try:
        if args.preflight_only:
            preflight()
            event('PREFLIGHT_PASSED', fit_calls=0)
        else:
            execute_fit()
    except Exception as e:
        event('EXECUTION_FAILURE', error=str(e))
        (OUT / 'EXECUTION_FAILURE.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save(OUT / 'PILOT_STATUS.json', {'status': 'PILOT_EQUIVALENCE_FAILED', 'reason': str(e), 'fit_reserved': (OUT / 'SINGLE_FIT_AUTHORIZATION_CONSUMED.json').exists(), 'no_automatic_refit': True})
        raise
