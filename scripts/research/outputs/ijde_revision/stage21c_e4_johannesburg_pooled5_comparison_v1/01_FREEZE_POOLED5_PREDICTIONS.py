# Project research code; see LICENSE and provenance/source_map.csv.
"""Five frozen POOLED5 models -> same-seed JH tests. NO FIT, LABELS OR METRICS.

All probabilities/argmax classes and provenance are saved/frozen before the
separate evaluation process. This is post-review reconstruction, not original
weight-byte recovery or the original full blind external-validation timeline.
"""
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import gc, hashlib, importlib.metadata, json, platform, stat, sys, time, traceback
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost
from xgboost import XGBClassifier
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
MODELS = ROOT / 'outputs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1'
OLD = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_multisource_v1'
SINGLE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1'
LOCAL = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1'
SEEDS = list(range(20261008, 20261013))
FEATURES = [f'A{i:02d}_{y}' for y in [2020, 2022, 2024] for i in range(64)]

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda: f.read(2 ** 20), b''):
            h.update(c)
    return h.hexdigest()

def save(name, obj):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def idsha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()

def event(name, **kw):
    row = {'at': now(), 'event': name, **kw}
    with (OUT / 'PREDICTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row), flush=True)

def main():
    assert not (OUT / 'PREDICTIONS_FROZEN_MANIFEST.json').exists(), 'Completed prediction version preserved'
    assert not (OUT / 'PREDICTION_AUTHORIZATION_CONSUMED.json').exists(), 'No automatic repeat or overwrite'
    index = load(MODELS / 'POOLED5_ALL5_MODEL_INDEX.json')
    assert index['status'] == 'POOLED5_ALL_5_MODELS_HISTORICALLY_EQUIVALENT' and index['fixed_seeds'] == SEEDS
    models = index['models']
    assert len(models) == 5 and {m['seed'] for m in models} == set(SEEDS)
    assert all((m['validation_status'] == 'PASS' for m in models))
    cfg = load(DATA / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    assert cfg['seeds'] == SEEDS and cfg['model_feature_columns'] == FEATURES
    assert cfg['preprocessing'] == 'NONE' and cfg['feature_dtype'] == 'float32' and (cfg['evaluation']['class_order'] == [0, 1, 2])
    assert load(DATA / 'MODEL_FEATURE_ORDER_192.json') == FEATURES
    expected_env = load(DATA / 'SOURCE_25_MODEL_COMPATIBILITY.json')['environment']
    env = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {k: importlib.metadata.version(k) for k in expected_env['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert env == expected_env
    for model in models:
        assert model['environment']['python'] == env['python'] and model['environment']['packages'] == env['packages']
        assert model['environment']['xgboost_dll_sha256'] == env['xgboost_dll_sha256']
    protected = {}
    for manifest in [DATA / 'FREEZE_SHA256.json', OLD / 'INPUT_SHA256.json', OLD / 'DELIVERABLE_SHA256.json', MODELS / 'FINAL_PACKAGE_SHA256.json', MODELS / 'POOLED5_ALL5_FROZEN_MODEL_SHA256.json', LOCAL / 'risk/R4_FROZEN_SHA256.json']:
        protected.update(load(manifest))
        protected[str(manifest)] = sha(manifest)
    protected.update({str(DATA / k): h for k, h in cfg['artifact_sha256'].items()})
    for m in models:
        protected[m['model_path']] = m['model_sha256']
    for rel in ['outputs/tables/stage09b_frozen_risk_calibrators.csv', 'outputs/frozen_external/stage09b_external_sample_predictions.parquet']:
        protected[str(ROOT / rel)] = sha(ROOT / rel)
    protected.update(load(MODELS / 'runs/seed20261012/PROTECTED_FILES_BEFORE.json'))
    for p, h in protected.items():
        assert sha(p).lower() == h.lower(), p
    save('PROTECTED_INPUTS_BEFORE.json', protected)
    ids = load(DATA / 'MODEL_INPUT_ROW_ORDER.json')
    assert len(ids) == len(set(ids)) == 18000
    x = np.load(cfg['matrix_path'], mmap_mode='r', allow_pickle=False)
    assert x.shape == (18000, 192) and x.dtype == np.float32 and np.isfinite(x).all()
    meta = pq.read_table(cfg['master_path'], columns=['sample_id', 'block_id', 'native_group_id', 'native_group_size', 'native_equal_weight']).to_pandas()
    assert meta.sample_id.tolist() == ids and np.array_equal(meta.native_equal_weight.to_numpy(), 1 / meta.native_group_size.to_numpy())
    split = pd.read_csv(DATA / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv', dtype={'block_id': str})
    previous_ids = {'ensemble': pq.read_table(OLD / 'ENSEMBLE5_ALL_TEST_PREDICTIONS.parquet', columns=['seed', 'sample_id']).to_pandas(), 'local': pq.read_table(LOCAL / 'ALL_LOCAL_TEST_PREDICTIONS.parquet', columns=['seed', 'sample_id']).to_pandas(), 'single': pq.read_table(SINGLE / 'ALL_SAMPLE_PREDICTIONS.parquet', columns=['source_city', 'seed', 'sample_id']).to_pandas()}
    tests = {}
    test_checks = []
    for seed in SEEDS:
        mapping = split.loc[split.seed == seed].set_index('block_id')['split'].to_dict()
        assert len(mapping) == 454 and set(mapping) == set(meta.block_id)
        assigned = meta.block_id.map(mapping)
        assert assigned.notna().all() and meta.assign(subset=assigned).groupby('native_group_id').subset.nunique().max() == 1
        idx = np.array(cfg['test_indices_by_seed'][str(seed)], dtype=np.int64)
        assert idx.tolist() == np.flatnonzero((assigned == 'test').to_numpy()).tolist()
        selected_ids = [ids[i] for i in idx]
        for name, frame in previous_ids.items():
            part = frame.loc[frame.seed == seed]
            if name == 'single':
                for source in cfg['sources']:
                    assert part.loc[part.source_city == source].sample_id.tolist() == selected_ids
            else:
                assert part.sample_id.tolist() == selected_ids
        tests[seed] = idx
        test_checks.append({'seed': seed, 'test_samples': len(idx), 'ordered_test_id_sha256': idsha(selected_ids), 'input_float32_bytes_sha256': hashlib.sha256(x[idx].tobytes()).hexdigest(), 'same_test_ids_as_all_previous_methods': True, 'native_groups_do_not_cross_subsets': True})
    contract = {'locked_at': now(), 'authorization': 'Author approved five frozen reconstructed POOLED5 models on JH same-seed frozen tests; no fit/R4/manuscript change.', 'model_provenance': 'POST_REVIEW_STAGE09B_RECONSTRUCTION_HISTORICAL_OUTPUT_EQUIVALENCE_VERIFIED_NOT_ORIGINAL_WEIGHTS', 'old_index_and_config_authorization_flags_preserved': True, 'seeds': SEEDS, 'model_index_sha256': sha(MODELS / 'POOLED5_ALL5_MODEL_INDEX.json'), 'models': [{'seed': m['seed'], 'path': m['model_path'], 'sha256': m['model_sha256'], 'attributes': m['model_attributes']} for m in models], 'feature_order': FEATURES, 'dtype': 'float32', 'class_order': [0, 1, 2], 'preprocessing': 'NONE', 'prediction_rule': 'Corresponding seed model only; iteration_range=(0,best_iteration+1), no probability renormalization', 'test_checks': test_checks, 'environment': env, 'input_hashes': protected, 'predict_script_sha256': sha(Path(__file__)), 'evaluation_script_sha256': sha(OUT / '02_EVALUATE_AND_REPORT.py'), 'prediction_stage_reads_target_labels': False, 'metrics_only_after_all_prediction_files_frozen': True, 'not_original_complete_blind_timeline': True}
    save('INPUT_AND_MODEL_CONTRACT.json', contract)
    save('PREDICTION_AUTHORIZATION_CONSUMED.json', {'at': now(), 'seeds': SEEDS, 'maximum_prediction_calls': 5, 'fit_calls': 0, 'R4_calls': 0})
    event('PREFLIGHT_PASS', model_count=5, test_samples=sum((len(v) for v in tests.values())))
    tables = []
    receipts = []
    for seed in SEEDS:
        m = next((m for m in models if m['seed'] == seed))
        idx = tests[seed]
        model = XGBClassifier()
        model.load_model(m['model_path'])
        assert model.classes_.tolist() == [0, 1, 2] and model.n_features_in_ == 192
        assert model.best_iteration == m['model_attributes']['best_iteration']
        assert model.get_booster().num_boosted_rounds() == m['model_attributes']['physical_boosted_rounds']
        started = now()
        timer = time.perf_counter()
        target = x[idx]
        probability = model.predict_proba(target, iteration_range=(0, int(model.best_iteration) + 1))
        assert probability.shape == (len(idx), 3) and probability.dtype == np.float32 and np.isfinite(probability).all()
        assert np.all((probability >= 0) & (probability <= 1)) and np.allclose(probability.sum(axis=1), 1, atol=1e-06, rtol=0)
        check = next((t for t in test_checks if t['seed'] == seed))
        out = {'sample_id': [ids[i] for i in idx], 'seed': [seed] * len(idx), 'target_city': ['Johannesburg'] * len(idx), 'method': ['POOLED5_POST_REVIEW_RECONSTRUCTED'] * len(idx), 'input_row_index': idx, 'predicted_class': probability.argmax(axis=1).astype(np.int64), 'block_id': meta.iloc[idx].block_id.tolist(), 'native_group_id': meta.iloc[idx].native_group_id.tolist(), 'native_equal_weight': meta.iloc[idx].native_equal_weight.to_numpy(), 'model_sha256': [m['model_sha256']] * len(idx), 'input_version': [cfg['schema']] * len(idx), 'matrix_file_sha256': [cfg['artifact_sha256']['Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy']] * len(idx), 'test_input_bytes_sha256': [check['input_float32_bytes_sha256']] * len(idx), 'test_id_order_sha256': [check['ordered_test_id_sha256']] * len(idx)}
        out.update({f'prob_class{k}': probability[:, k] for k in range(3)})
        table = pa.table(out)
        path = OUT / f'POOLED5_seed{seed}_PREDICTIONS.parquet'
        assert not path.exists()
        pq.write_table(table, path, compression='zstd')
        receipt = {'seed': seed, 'started_at': started, 'saved_at': now(), 'elapsed_seconds': time.perf_counter() - timer, 'model_path': m['model_path'], 'model_sha256': m['model_sha256'], 'best_iteration': int(model.best_iteration), 'iteration_range': [0, int(model.best_iteration) + 1], 'loaded_wrapper_n_jobs': model.get_params().get('n_jobs'), 'samples': len(idx), 'probability_dtype': 'float32', 'prediction_path': str(path), 'prediction_file_sha256': sha(path), 'input_float32_bytes_sha256': check['input_float32_bytes_sha256'], 'test_id_order_sha256': check['ordered_test_id_sha256'], 'probability_bytes_sha256': hashlib.sha256(probability.tobytes()).hexdigest(), 'prediction_calls': 1, 'fit_calls': 0}
        receipts.append(receipt)
        tables.append(table)
        event('SEED_PREDICTIONS_SAVED', seed=seed, samples=len(idx))
        del model
        gc.collect()
    combined = pa.concat_tables(tables)
    assert combined.num_rows == 13216
    path = OUT / 'ALL_POOLED5_TEST_PREDICTIONS_FROZEN.parquet'
    assert not path.exists()
    pq.write_table(combined, path, compression='zstd')
    save('PREDICTION_RECEIPTS.json', receipts)
    files = [p for p in OUT.glob('*PREDICTIONS*.parquet')] + [OUT / 'PREDICTION_RECEIPTS.json', OUT / 'INPUT_AND_MODEL_CONTRACT.json']
    frozen = {str(p): sha(p) for p in files}
    save('PREDICTIONS_FROZEN_MANIFEST.json', {'status': 'ALL_FIVE_POOLED5_PREDICTIONS_SAVED_BEFORE_EVALUATION', 'frozen_at': now(), 'files': frozen, 'prediction_calls': 5, 'fit_calls': 0, 'metrics_computed': False, 'target_labels_loaded': False, 'all_samples': 13216, 'model_provenance': contract['model_provenance']})
    for p in files + [OUT / 'PREDICTIONS_FROZEN_MANIFEST.json']:
        p.chmod(stat.S_IREAD)
    for p, h in protected.items():
        assert sha(p).lower() == h.lower(), p
    event('ALL_PREDICTIONS_FROZEN', samples=13216, metric_calculations=0)
if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        with (OUT / 'PREDICTION_FAILURE.txt').open('x', encoding='utf-8') as f:
            f.write(traceback.format_exc())
        raise
