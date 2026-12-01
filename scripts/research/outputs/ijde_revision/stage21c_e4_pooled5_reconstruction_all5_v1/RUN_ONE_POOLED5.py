# Project research code; see LICENSE and provenance/source_map.csv.
"""One fit per authorized remaining seed; based on passed pilot; no legacy main.

Only this file's guarded original fit_model call can fit. No JH prediction,
calibration, alternative seed, parameter search, or automatic retry exists.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ctypes, gc, hashlib, importlib.metadata, importlib.util, json, math
import os, platform, shutil, subprocess, sys, traceback
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost
from threadpoolctl import threadpool_info
ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, required=True, choices=[20261009, 20261010, 20261011, 20261012])
SEED = parser.parse_args().seed
OUT = BASE / 'runs' / f'seed{SEED}'
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1'
OUT.mkdir(parents=True, exist_ok=True)
PLAN = ROOT / 'outputs/ijde_revision/stage21c_e4_pooled5_recovery_review_v1/POOLED5_RECONSTRUCTION_NO_FIT_CONTRACT.json'
MODEL = OUT / 'models' / f'POOLED5__seed{SEED}__post_review_reconstructed.ubj'
CITIES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
TARGETS = ['Chengdu', 'Hangzhou']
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

def idsha(a):
    return hashlib.sha256(json.dumps(list(map(str, a)), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def lineidsha(a):
    return hashlib.sha256('\n'.join(map(str, a)).encode()).hexdigest()

def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and (not math.isfinite(obj)):
        return str(obj)
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj

def save(name, obj):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=2, allow_nan=False)

def event(name, **kw):
    record = {'at': now(), 'event': name, **kw}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(record), ensure_ascii=False) + '\n')
    print(json.dumps(clean(record), ensure_ascii=True), flush=True)

def resource():

    class Mem(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended')]
    m = Mem()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    disk = shutil.disk_usage(ROOT).free
    return {'at': now(), 'available_ram_bytes': m.available, 'free_disk_bytes': disk, 'minimum_ram_bytes': 2 * 2 ** 30, 'minimum_disk_bytes': 5 * 2 ** 30, 'passed': m.available >= 2 * 2 ** 30 and disk >= 5 * 2 ** 30}

def original_helper():
    spec = importlib.util.spec_from_file_location('original_stage03_for_authorized_pooled5_pilot', ROOT / 'scripts/02_baseline_experiment.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def bounded_read(path, columns, keep):
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns, use_threads=False):
        df = batch.to_pandas(use_threads=False)
        mask = keep(df)
        if mask.any():
            parts.append(df.loc[mask].copy())
    result = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    pa.default_memory_pool().release_unused()
    return result

def attributes(model):
    booster = model.get_booster()
    return {'best_iteration': int(model.best_iteration), 'prediction_iteration_end': int(model.best_iteration) + 1, 'physical_boosted_rounds': int(booster.num_boosted_rounds()), 'physical_tree_count': len(booster.get_dump()), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist()}

def preflight(helper):
    plan = load(PLAN)
    assert SEED in [20261009, 20261010, 20261011, 20261012] and SEED in plan['seeds'] and (plan['source_order'] == CITIES) and (plan['features'] == FEATURES)
    gates = {'max_probability_absolute_error': 1e-07, 'mean_probability_absolute_error': 1e-08, 'predicted_class_match': 1.0, 'max_normalized_entropy_error': 1e-06, 'mean_normalized_entropy_error': 1e-07, 'confusion_matrix': 'all nine cells exact per target', 'F1_vs_10_decimal_archive_error': 5e-10, 'serialization_reload_probabilities': 'bitwise identical'}
    assert plan['proposed_equivalence_gates'] == gates
    old_env = load(ROOT / 'outputs/ijde_revision/stage21c_e4_r2/MODEL_AND_ENVIRONMENT_MANIFEST.json')['execution_environment']
    env = {'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(), 'packages': {k: importlib.metadata.version(k) for k in old_env['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll'), 'cpu_logical': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in old_env['thread_environment']}, 'threadpool_info': threadpool_info(), 'historical_binary_environment_not_fully_archived': True}
    assert env['python'] == old_env['python'] and env['packages'] == old_env['packages']
    assert env['xgboost_dll_sha256'] == old_env['xgboost_dll_sha256']
    protected = {str(ROOT / k): v for k, v in plan['input_hashes'].items()}
    protected[str(PLAN)] = sha(PLAN)
    protected.update(load(BASE / 'ORIGINAL_PILOT_PACKAGE_HASHES.json'))
    for done in (BASE / 'runs').glob('seed*/FIT_RECEIPT.json'):
        if done.parent != OUT:
            receipt = load(done)
            protected[str(done.parent / receipt['model_file'])] = receipt['model_sha256']
    for rel in ['outputs/tables/stage09b_external_multisource.csv', 'outputs/frozen_external/stage09b_phaseA_manifest.txt', 'docs/ijde_revision/stage21c_e4_r1/evidence/ALL_25_SOURCE_DEFINITIONS.json']:
        protected[str(ROOT / rel)] = sha(ROOT / rel)
    previous = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_multisource_v1'
    for name in ['INPUT_SHA256.json', 'DELIVERABLE_SHA256.json']:
        protected.update(load(previous / name))
    compat = load(ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1/SOURCE_25_MODEL_COMPATIBILITY.json')
    protected.update({r['model_path']: r['sha256'] for r in compat['models']})
    jh = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1'
    for p in list((jh / 'models').rglob('*')) + list((jh / 'risk').glob('*')):
        if p.is_file():
            protected[str(p)] = sha(p)
    for folder in ['submission/ijde/stage20g_r1_final', 'submission/ijde/stage21c_revision_draft']:
        for p in (ROOT / folder).glob('*'):
            if p.is_file() and p.suffix.lower() in {'.tex', '.pdf', '.bib', '.zip'}:
                protected[str(p)] = sha(p)
    for path, h in protected.items():
        assert sha(path).lower() == h.lower(), f'Protected hash changed: {path}'
    save('PROTECTED_FILES_BEFORE.json', protected)
    cfg = load(ROOT / 'config.json')['stage_03']
    assert cfg['models']['XGBoost'] == plan['model_parameters'] and cfg['random_seeds'] == plan['seeds']
    definition = load(ROOT / 'docs/ijde_revision/stage21c_e4_r1/evidence/ALL_25_SOURCE_DEFINITIONS.json')
    assert definition['features'] == FEATURES
    key = next((k for k in plan['keys'] if k['seed'] == SEED))
    blocks = pd.read_csv(ROOT / 'outputs/tables/stage07_spatial_splits.csv', dtype={'block_id': str})
    matrices = {'train': [], 'validation': []}
    labels = {'train': [], 'validation': []}
    ids = {'train': [], 'validation': []}
    rows = []
    checks = []
    for city in CITIES:
        df = bounded_read(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', ['sample_id', 'city', 'class', 'block_id'] + FEATURES, lambda f: f.city == city)
        x = df[FEATURES].to_numpy(np.float32, copy=False)
        y = df['class'].to_numpy(np.int64, copy=False)
        assert x.shape == (18000, 192) and np.isfinite(x).all() and (np.bincount(y, minlength=3).tolist() == [6000] * 3)
        part = blocks.loc[(blocks.city == city) & (blocks.seed == SEED)]
        group = {s: set(part.loc[part.split == s, 'block_id']) for s in ['train', 'validation', 'test']}
        assert all((not group[a] & group[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]))
        all_idx = []
        original = next((r for r in definition['models'] if r['city'] == city and r['seed'] == SEED))
        for subset in ['train', 'validation', 'test']:
            idx = np.flatnonzero(df.block_id.astype(str).isin(group[subset]).to_numpy())
            all_idx.extend(idx.tolist())
            ref = original['partitions'][subset]
            sx = x[idx]
            sy = y[idx]
            sample_ids = df.iloc[idx].sample_id.astype(str).tolist()
            assert len(idx) == ref['rows'] and len(group[subset]) == ref['blocks']
            assert arrsha(idx) == ref['index_sha256'] and arrsha(sx) == ref['float32_matrix_sha256'] and (arrsha(sy) == ref['int64_label_sha256'])
            assert lineidsha(sample_ids) == ref['ordered_sample_id_sha256']
            if subset in matrices:
                current = next((c for c in key['source_partitions'] if c['city'] == city and c['split'] == subset))
                assert idsha(sample_ids) == current['ordered_ids_sha256_json_utf8']
                matrices[subset].append(sx)
                labels[subset].append(sy)
                ids[subset].extend(sample_ids)
                for i, sid in zip(idx, sample_ids):
                    rows.append({'source_city': city, 'seed': SEED, 'split': subset, 'city_original_row': int(i), 'sample_id': sid, 'block_id': str(df.iloc[i].block_id), 'class': int(y[i])})
            checks.append({'city': city, 'split': subset, 'rows': len(idx), 'blocks': len(group[subset]), 'all_r1_partition_hashes_match': True})
        assert sorted(all_idx) == list(range(18000))
        del df, x, y, sx, sy
        gc.collect()
        pa.default_memory_pool().release_unused()
    train_x = np.concatenate(matrices['train'])
    val_x = np.concatenate(matrices['validation'])
    train_y = np.concatenate(labels['train'])
    val_y = np.concatenate(labels['validation'])
    del matrices, labels
    assert train_x.shape == (key['training_samples'], 192) and val_x.shape == (key['validation_samples'], 192)
    assert not set(ids['train']) & set(ids['validation'])
    for subset in ['train', 'validation']:
        assert idsha(ids[subset]) == key[f'ordered_pool_{subset}_ids_sha256_json_utf8']
    pd.DataFrame(rows).to_csv(OUT / 'TRAINING_VALIDATION_SAMPLE_INDEX.csv', index=False, encoding='utf-8-sig')
    del rows
    gc.collect()
    pa.default_memory_pool().release_unused()
    params = helper.make_model('XGBoost', 'land_cover', SEED, cfg).get_params(deep=True)
    contract = {'locked_at': now(), 'authorization': 'Author approved exactly one fit for each remaining fixed seed20261009..20261012; JH prediction not authorized.', 'seed': SEED, 'sources': CITIES, 'features': FEATURES, 'gates': gates, 'stage09b_plan_sha256': sha(PLAN), 'source_partitions': checks, 'training_samples': len(train_x), 'validation_samples': len(val_x), 'training_matrix_sha256': arrsha(train_x), 'validation_matrix_sha256': arrsha(val_x), 'training_labels_sha256': arrsha(train_y), 'validation_labels_sha256': arrsha(val_y), 'training_sample_index_sha256': sha(OUT / 'TRAINING_VALIDATION_SAMPLE_INDEX.csv'), 'xgboost_config': cfg['models']['XGBoost'], 'full_unfitted_parameters': params, 'environment': env, 'runner_sha256': sha(Path(__file__)), 'reload_code_sha256': sha(OUT / 'RELOAD_POOLED5.py'), 'original_helper_sha256': sha(ROOT / 'scripts/02_baseline_experiment.py'), 'external_features_or_labels_loaded_for_fitting': False, 'historical_reference_probabilities_read_before_fit': False, 'metrics_reference_path_clarification': 'PhaseB pooled_* metrics from stage09b_external_multisource.csv; original ensemble.csv holds only ENSEMBLE5; no scientific rule change.'}
    save('LOCKED_EXECUTION_CONTRACT.json', contract)
    gc.collect()
    pa.default_memory_pool().release_unused()
    resources = resource()
    save('PREFLIGHT_AUDIT.json', {'at': now(), 'input_and_config_gates_pass': True, 'source_partitions': checks, 'original_stage09b_input_hashes_match': True, 'target_data_in_fit_or_validation': False, 'resources': resources, 'all_preflight_gates_pass': resources['passed'], 'protected_files': len(protected), 'fit_calls_so_far': 0, 'contract_sha256': sha(OUT / 'LOCKED_EXECUTION_CONTRACT.json')})
    event('PREFLIGHT_FINISHED', passed=resources['passed'], train_rows=len(train_x), validation_rows=len(val_x), available_ram_gib=resources['available_ram_bytes'] / 2 ** 30)
    if not resources['passed']:
        raise RuntimeError('RESOURCE_GATE_FAILED_BEFORE_FIT')
    return (cfg, train_x, train_y, val_x, val_y, env)

def compare_history(model, helper):
    historical = pd.read_parquet(ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet', filters=[('source_city_or_model', '==', 'POOLED5'), ('seed', '==', SEED)])
    expected_key = next((k for k in load(PLAN)['keys'] if k['seed'] == SEED))
    assert len(historical) == sum((t['samples'] for t in expected_key['historical_equivalence_targets'])) and (not historical.duplicated(['target_city', 'sample_id']).any())
    refs = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_multisource.csv')
    split = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_block_splits.csv', dtype={'block_id': str})
    expected = next((k for k in load(PLAN)['keys'] if k['seed'] == SEED))
    comparisons = []
    audits = []
    cache = {}
    all_errors = []
    for city in TARGETS:
        selected_blocks = set(split.loc[(split.city == city) & (split.seed == SEED) & (split.split == 'test'), 'block_id'])
        df = bounded_read(ROOT / f'data/processed/external/{city}_External_AEF_195D.parquet', ['sample_id', 'city', 'block_id', 'class'] + FEATURES, lambda f: f.block_id.astype(str).isin(selected_blocks))
        ids = df.sample_id.astype(str).tolist()
        exp = next((v for v in expected['historical_equivalence_targets'] if v['target'] == city))
        assert len(ids) == exp['samples'] and idsha(ids) == exp['ordered_test_ids_sha256_json_utf8']
        old = historical.loc[historical.target_city == city].set_index('sample_id')
        assert set(ids) == set(old.index) and len(ids) == len(old)
        old = old.loc[ids]
        x = df[FEATURES].to_numpy(np.float32, copy=False)
        y = df['class'].to_numpy(np.int64, copy=False)
        assert np.isfinite(x).all() and x.shape[1] == 192
        old_p = old[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float64)
        probability = model.predict_proba(x)
        assert probability.dtype == np.float32 and probability.shape == (len(ids), 3) and np.isfinite(probability).all()
        new_p = probability.astype(np.float64)
        error = np.abs(new_p - old_p)
        predicted = np.argmax(probability, axis=1).astype(np.int64)
        old_class = old.predicted_class.to_numpy(np.int64)
        assert np.array_equal(old_class, np.argmax(old_p, axis=1))
        cp = np.clip(new_p, 1e-15, 1.0)
        entropy = -(cp * np.log(cp)).sum(axis=1) / math.log(3.0)
        old_entropy = old.entropy.to_numpy(np.float64)
        entropy_error = np.abs(entropy - old_entropy)
        current = helper.land_cover_metrics(y, predicted)
        previous = helper.land_cover_metrics(y, old_class)
        ref = refs.loc[(refs.target_city == city) & (refs.seed == SEED)]
        assert len(ref) == 1
        ref = ref.iloc[0]
        cm_equal = all((current[f'cm_{i}{j}'] == previous[f'cm_{i}{j}'] for i in range(3) for j in range(3)))
        f1_errors = {m: abs(current[m] - float(ref[f'pooled_{m}'])) for m in ['macro_f1', 'expansion_f1']}
        archive_previous_errors = {m: abs(previous[m] - float(ref[f'pooled_{m}'])) for m in ['macro_f1', 'expansion_f1']}
        gates = {'probability_max': float(error.max()) <= 1e-07, 'probability_mean': float(error.mean()) <= 1e-08, 'predicted_class_100_percent': bool(np.array_equal(predicted, old_class)), 'entropy_per_sample_max': float(entropy_error.max()) <= 1e-06, 'mean_entropy': abs(float(entropy.mean() - old_entropy.mean())) <= 1e-07, 'confusion_matrix': cm_equal, 'macro_f1': f1_errors['macro_f1'] <= 5e-10, 'expansion_f1': f1_errors['expansion_f1'] <= 5e-10, 'historical_archive_self_consistent': all((e <= 5e-10 for e in archive_previous_errors.values()))}
        audits.append({'target_city': city, 'seed': SEED, 'samples': len(ids), 'probability_components': error.size, 'probability_max_abs_error': float(error.max()), 'probability_mean_abs_error': float(error.mean()), 'exact_probability_components': int((error == 0).sum()), 'class_agreement': float((predicted == old_class).mean()), 'entropy_max_abs_error': float(entropy_error.max()), 'entropy_mean_abs_error': float(entropy_error.mean()), 'mean_entropy_abs_error': abs(float(entropy.mean() - old_entropy.mean())), 'reconstructed_metrics': current, 'historical_probability_metrics': previous, 'historical_csv_macro_f1': float(ref.pooled_macro_f1), 'historical_csv_expansion_f1': float(ref.pooled_expansion_f1), 'f1_archive_errors': f1_errors, 'gates': gates, 'all_gates_pass': all(gates.values()), 'test_ids_sha256_json_utf8': idsha(ids), 'test_float32_matrix_sha256': arrsha(x)})
        comp = pd.DataFrame({'method': 'POOLED5_POST_REVIEW_RECONSTRUCTED', 'seed': SEED, 'target_city': city, 'sample_id': ids, 'true_class': y, 'historical_class': old_class, 'reconstructed_class': predicted, 'class_equal': predicted == old_class, 'historical_entropy': old_entropy, 'reconstructed_entropy': entropy, 'entropy_abs_error': entropy_error, 'probability_max_abs_error': error.max(axis=1), 'probability_mean_abs_error': error.mean(axis=1)})
        for c in range(3):
            comp[f'historical_prob_class{c}'] = old_p[:, c]
            comp[f'reconstructed_prob_class{c}'] = new_p[:, c]
            comp[f'prob_abs_error_class{c}'] = error[:, c]
        comp['sample_gates_pass'] = (comp.probability_max_abs_error <= 1e-07) & comp.class_equal & (comp.entropy_abs_error <= 1e-06)
        comparisons.append(comp)
        all_errors.append(error)
        cache[f'{city}_x'] = x
        cache[f'{city}_probability'] = probability
    full = pd.concat(comparisons, ignore_index=True)
    full.to_csv(OUT / 'HISTORICAL_PROBABILITY_COMPARISON.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    nonzero = full.loc[(full.probability_max_abs_error > 0) | ~full.class_equal | (full.entropy_abs_error > 0)]
    nonzero.to_csv(OUT / 'ALL_NONZERO_DIFFERENCES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    failed = full.loc[~full.sample_gates_pass]
    failed.to_csv(OUT / 'FAILED_SAMPLE_GATES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    errors = np.concatenate(all_errors)
    result = {'targets': audits, 'total_samples': len(full), 'probability_components': errors.size, 'probability_max_abs_error': float(errors.max()), 'probability_mean_abs_error': float(errors.mean()), 'identical_probability_components': int((errors == 0).sum()), 'all_nonzero_difference_rows': len(nonzero), 'failed_sample_gate_rows': len(failed), 'aggregate_max_gate': float(errors.max()) <= 1e-07, 'aggregate_mean_gate': float(errors.mean()) <= 1e-08, 'all_history_gates_pass': all((a['all_gates_pass'] for a in audits)) and float(errors.max()) <= 1e-07 and (float(errors.mean()) <= 1e-08), 'historic_outputs_read_only_after_fit_saved': True, 'model_sha256': sha(MODEL)}
    save('HISTORICAL_EQUIVALENCE_AUDIT.json', result)
    np.savez_compressed(OUT / 'RELOAD_INPUTS_AND_EXPECTED.npz', **cache)
    save('RELOAD_CONTRACT.json', {'model_file': MODEL.relative_to(OUT).as_posix(), 'model_sha256': sha(MODEL), 'cache_file': 'RELOAD_INPUTS_AND_EXPECTED.npz', 'cache_sha256': sha(OUT / 'RELOAD_INPUTS_AND_EXPECTED.npz'), 'model_attributes': attributes(model), 'targets': TARGETS, 'input_sha256': {city: arrsha(cache[f'{city}_x']) for city in TARGETS}})
    return result

def main():
    DOC.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'SINGLE_FIT_AUTHORIZATION_CONSUMED.json').exists(), 'Already reserved; no automatic refit'
    helper = original_helper()
    cfg, x, y, vx, vy, env = preflight(helper)
    model = helper.make_model('XGBoost', 'land_cover', SEED, cfg)
    params = model.get_params(deep=True)
    assert params['random_state'] == SEED and params['n_jobs'] == 4 and (params['n_estimators'] == 400)
    immediately = resource()
    save('RESOURCE_IMMEDIATELY_BEFORE_FIT.json', immediately)
    if not immediately['passed']:
        raise RuntimeError('RESOURCE_GATE_FAILED_IMMEDIATELY_BEFORE_FIT')
    save('SINGLE_FIT_AUTHORIZATION_CONSUMED.json', {'reserved_at': now(), 'seed': SEED, 'method': 'POOLED5', 'maximum_fit_calls': 1, 'no_automatic_retry': True})
    event('SINGLE_FIT_STARTED', seed=SEED, train_rows=len(x), validation_rows=len(vx), n_jobs=4)
    warnings = []
    started = now()
    model, seconds, iterations = helper.fit_model(model, 'XGBoost', x, y, vx, vy, warnings, f'Post-review POOLED5 reconstruction seed{SEED}')
    ended = now()
    attrs = attributes(model)
    assert attrs['n_features_in'] == 192 and attrs['classes'] == [0, 1, 2]
    model.save_model(MODEL)
    save('BOOSTER_CONFIG_AFTER_FIT.json', json.loads(model.get_booster().save_config()))
    save('VALIDATION_EVALUATION_HISTORY.json', model.evals_result())
    save('FIT_RECEIPT.json', {'method': 'POOLED5_POST_REVIEW_RECONSTRUCTED', 'seed': SEED, 'fit_calls': 1, 'started_at': started, 'completed_at': ended, 'fit_seconds': seconds, 'fitted_iterations': iterations, 'model_attributes': attrs, 'full_unfitted_parameters': params, 'model_file': MODEL.relative_to(OUT).as_posix(), 'model_sha256': sha(MODEL), 'warnings': warnings, 'contract_sha256': sha(OUT / 'LOCKED_EXECUTION_CONTRACT.json'), 'fit_inputs': 'Five Chinese frozen train arrays only; validation arrays only for early stopping', 'CD_HZ_JH_data_used_in_fit_or_early_stopping': False, 'original_weight_bytes_recovered': False})
    event('MODEL_SAVED', fit_seconds=seconds, best_iteration=attrs['best_iteration'], physical_rounds=attrs['physical_boosted_rounds'], model_sha256=sha(MODEL))
    del x, y, vx, vy
    gc.collect()
    pa.default_memory_pool().release_unused()
    history = compare_history(model, helper)
    run = subprocess.run([sys.executable, '-B', str(OUT / 'RELOAD_POOLED5.py')], capture_output=True, text=True, encoding='utf-8')
    (OUT / 'RELOAD_STDOUT.txt').write_text(run.stdout, encoding='utf-8')
    (OUT / 'RELOAD_STDERR.txt').write_text(run.stderr, encoding='utf-8')
    reload = load(OUT / 'MODEL_RELOAD_AUDIT.json') if (OUT / 'MODEL_RELOAD_AUDIT.json').exists() else {'status': 'FAIL', 'reason': 'NO_RELOAD_RESULT'}
    before = load(OUT / 'PROTECTED_FILES_BEFORE.json')
    changed = [path for path, h in before.items() if not Path(path).is_file() or sha(path).lower() != h.lower()]
    save('HISTORICAL_PROTECTION_AUDIT.json', {'checked_at': now(), 'files_checked': len(before), 'changed_files': changed, 'passed': not changed, 'new_Johannesburg_predictions': 0, 'R4_recalibration': 0, 'other_seed_fits': 0, 'manuscript_change': 0})
    passed = history['all_history_gates_pass'] and reload['status'] == 'PASS' and (run.returncode == 0) and (not changed)
    status = 'POOLED5_SEED_EQUIVALENCE_PASSED' if passed else 'POOLED5_SEED_EQUIVALENCE_FAILED'
    save('PILOT_STATUS.json', {'status': status, 'seed': SEED, 'model_fit_calls': 1, 'remaining_seed_fits': 0, 'Johannesburg_predictions': 0, 'history_samples': history['total_samples'], 'history_probability_components': history['probability_components'], 'history_gates_pass': history['all_history_gates_pass'], 'reload_pass': reload['status'] == 'PASS', 'protected_files_changed': len(changed), 'no_automatic_refit': True, 'original_weight_bytes_recovered': False, 'equivalence_scope': 'evaluated CD/HZ historical inputs only', 'finished_at': now()})
    event('PILOT_FINISHED', status=status, probability_max_abs_error=history['probability_max_abs_error'], probability_mean_abs_error=history['probability_mean_abs_error'], reload_status=reload['status'])
if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        event('EXECUTION_FAILURE', error=str(e))
        (OUT / 'EXECUTION_FAILURE.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if not (OUT / 'PILOT_STATUS.json').exists():
            save('PILOT_STATUS.json', {'status': 'POOLED5_SEED_EXECUTION_BLOCKED', 'reason': str(e), 'fit_authorization_reserved': (OUT / 'SINGLE_FIT_AUTHORIZATION_CONSUMED.json').exists(), 'no_automatic_retry': True})
        raise
