# Project research code; see LICENSE and provenance/source_map.csv.
"""PHASE 2: one seed, one fit; train and validation only select the model."""
import os
from common import *
import subprocess

def main(seed):
    assert seed in SEEDS
    frozen_risk = verify_risk()
    env = environment()
    folder = OUT / 'models' / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'MODEL_AND_RELOAD_COMPLETE.json').exists():
        status = load(folder / 'MODEL_AND_RELOAD_COMPLETE.json')
        assert all((sha(Path(p)) == h for p, h in status['artifact_sha256'].items()))
        event('REFERENCE_ALREADY_COMPLETE_NO_FIT', seed=seed)
        return
    cfg, meta, ids, x, y, w, ix, task = data(seed)
    model_path = folder / 'model.ubj'
    receipt_path = folder / 'FIT_RECEIPT.json'
    guard = folder / 'FIT_AUTHORIZATION_CONSUMED.json'
    if guard.exists():
        assert model_path.exists() and receipt_path.exists(), 'Consumed fit without complete weight/receipt. No second fit.'
        receipt = load(receipt_path)
        assert sha(model_path) == receipt['model_sha256']
        model = XGBClassifier()
        model.load_model(model_path)
    else:
        assert not model_path.exists() and (not receipt_path.exists())
        resource = resources()
        save(folder / 'PREFIT_RESOURCES.json', resource)
        assert resource['pass'], 'RESOURCE_GATE_FAILED_NO_FIT'
        make, fit = original_helpers()
        stage_cfg = load(ROOT / 'config.json')['stage_03']
        model = make('XGBoost', 'land_cover', seed, stage_cfg)
        before = model.get_params(deep=True)
        assert all((before[k] == v for k, v in task['parameters'].items()))
        save(folder / 'UNFITTED_PARAMETERS.json', before)
        save(folder / 'ENVIRONMENT.json', env)
        save(folder / 'FIT_AUTHORIZATION_CONSUMED.json', {'at_utc': now(), 'seed': seed, 'maximum_fit_calls': 1, 'historical_execution_scope': True})
        event('REFERENCE_FIT_STARTED', seed=seed, train_samples=len(ix['train']), validation_samples=len(ix['validation']))
        warnings = []
        started = now()
        model, seconds, rounds = fit(model, 'XGBoost', x[ix['train']], y[ix['train']], x[ix['validation']], y[ix['validation']], warnings, f'Johannesburg reference seed={seed}')
        model.save_model(model_path)
        config = json.loads(model.get_booster().save_config())
        history = model.evals_result()
        assert set(history) == {'validation_0'} and set(history['validation_0']) == {'mlogloss'}
        assert model.classes_.tolist() == [0, 1, 2] and model.n_features_in_ == 192
        assert rounds == int(model.best_iteration) + 1
        assert int(model.best_iteration) == int(np.argmin(history['validation_0']['mlogloss']))
        save(folder / 'BOOSTER_CONFIG.json', config)
        save(folder / 'VALIDATION_HISTORY.json', history)
        csv_save(folder / 'VALIDATION_LOG.csv', [{'iteration_zero_based': i, 'validation_mlogloss': v} for i, v in enumerate(history['validation_0']['mlogloss'])])
        receipt = {'seed': seed, 'fit_calls': 1, 'started_at_utc': started, 'finished_at_utc': now(), 'fit_seconds': seconds, 'model_sha256': sha(model_path), 'model_path': str(model_path), 'best_iteration': int(model.best_iteration), 'best_rounds': rounds, 'num_boosted_rounds': int(model.get_booster().num_boosted_rounds()), 'num_trees': int(config['learner']['gradient_booster']['gbtree_model_param']['num_trees']), 'validation_only_early_stop': True, 'test_used_to_select_parameters_or_rounds': False, 'sample_weights_used_for_training': False, 'train_plus_validation_refit': False, 'warnings': warnings, 'frozen_r4_manifest_sha256': sha(OUT / 'risk/R4_FREEZE_MANIFEST.json'), 'partitions': {s: {'rows': len(a), 'ordered_id_sha256': idsha([ids[i] for i in a]), 'x_float32_bytes_sha256': hashlib.sha256(x[a].tobytes()).hexdigest(), 'y_int64_bytes_sha256': hashlib.sha256(y[a].tobytes()).hexdigest()} for s, a in ix.items()}}
        save(receipt_path, receipt)
        event('REFERENCE_WEIGHT_SAVED_BEFORE_TEST_EVALUATION', seed=seed, best_iteration=receipt['best_iteration'], model_sha256=receipt['model_sha256'])
    test = ix['test']
    pred_path = folder / 'TEST_PREDICTIONS.parquet'
    if not pred_path.exists():
        probability = model.predict_proba(x[test], iteration_range=(0, int(model.best_iteration) + 1))
        assert probability.shape == (len(test), 3) and probability.dtype == np.float32 and np.isfinite(probability).all()
        assert np.all((probability >= 0) & (probability <= 1)) and np.allclose(probability.sum(axis=1), 1, atol=1e-06, rtol=0)
        result = {'sample_id': [ids[i] for i in test], 'seed': [seed] * len(test), 'true_class': y[test], 'predicted_class': probability.argmax(axis=1).astype(np.int64), 'input_row_index': test, 'native_group_id': [meta['native_group_id'][i] for i in test], 'native_equal_weight': w[test], 'block_id': [meta['block_id'][i] for i in test], 'input_version': ['JH_SCHEME_B_V1'] * len(test)}
        result.update({f'prob_class{k}': probability[:, k] for k in range(3)})
        pq.write_table(pa.table(result), pred_path, compression='zstd')
    del model
    gc.collect()
    call = subprocess.run([sys.executable, str(OUT / 'reload_reference.py'), str(seed)], capture_output=True, text=True)
    text(folder / 'INDEPENDENT_RELOAD_STDOUT.txt', call.stdout + call.stderr)
    assert call.returncode == 0, call.stderr
    assert load(folder / 'RELOAD_AUDIT.json')['status'] == 'PASS'
    save(folder / 'MODEL_AND_RELOAD_COMPLETE.json', {'status': 'PASS', 'seed': seed, 'fit_calls': 1, 'artifact_sha256': {str(p): sha(p) for p in folder.iterdir() if p.is_file()}})
    event('REFERENCE_COMPLETE', seed=seed, best_iteration=load(receipt_path)['best_iteration'])
if __name__ == '__main__':
    seed = int(sys.argv[1])
    try:
        main(seed)
    except Exception as e:
        folder = OUT / 'models' / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / f'FAILURE_{int(time.time())}.json', {'status': 'FAILED_NO_AUTOMATIC_REFIT', 'error': str(e), 'traceback': traceback.format_exc()})
        raise
