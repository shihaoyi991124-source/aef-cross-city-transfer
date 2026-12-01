# Project research code; see LICENSE and provenance/source_map.csv.
"""Exactly one fit for each fixed target seed, serialized before test inference."""
import os
from common import *
import subprocess

def main():
    assert load(OUT / 'LABEL_GATE_RESULT.json')['status'] == 'PASS'
    assert not (OUT / 'REFERENCE_TRAINING_COMPLETE.json').exists()
    contract = lock_contract()
    make, fit = helpers()
    cfg, ids, x, y, meta, ix, blocks = data()
    stage = load(ROOT / 'config.json')['stage_03']
    predictions = []
    receipts = []
    for seed in SEEDS:
        verify_originals()
        folder = OUT / 'models' / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        assert not (folder / 'FIT_AUTHORIZATION_CONSUMED.json').exists(), 'No automatic refit'
        resource = resources()
        save(folder / 'PREFIT_RESOURCES.json', resource)
        assert resource['PASS'], 'RESOURCE_GATE_FAILED_BEFORE_FIT'
        model = make('XGBoost', 'land_cover', seed, stage)
        params = model.get_params(deep=True)
        assert all((params[k] == v for k, v in contract['exact_xgboost_parameters'].items())) and params['random_state'] == seed
        save(folder / 'UNFITTED_PARAMETERS.json', params)
        save(folder / 'ENVIRONMENT.json', environment())
        save(folder / 'FIT_AUTHORIZATION_CONSUMED.json', {'at': now(), 'seed': seed, 'maximum_fit_calls': 1})
        event('LOCAL_REFERENCE_FIT_STARTED', seed=seed)
        warnings = []
        start = now()
        part = ix[seed]
        model, seconds, iterations = fit(model, 'XGBoost', x[part['train']], y[part['train']], x[part['validation']], y[part['validation']], warnings, f'FTW original Stage09B local reference seed={seed}')
        model_path = folder / 'model.ubj'
        model.save_model(model_path)
        config = json.loads(model.get_booster().save_config())
        history = model.evals_result()
        assert set(history) == {'validation_0'} and set(history['validation_0']) == {'mlogloss'}
        assert model.classes_.tolist() == [0, 1, 2] and model.n_features_in_ == 192
        assert iterations == int(model.best_iteration) + 1 and int(np.argmin(history['validation_0']['mlogloss'])) == int(model.best_iteration)
        save(folder / 'BOOSTER_CONFIG.json', config)
        save(folder / 'VALIDATION_HISTORY.json', history)
        pd.DataFrame({'iteration_zero_based': range(len(history['validation_0']['mlogloss'])), 'validation_mlogloss': history['validation_0']['mlogloss']}).to_csv(folder / 'VALIDATION_LOG.csv', index=False)
        receipt = {'seed': seed, 'fit_calls': 1, 'started_at': start, 'saved_at': now(), 'fit_seconds': seconds, 'model_path': str(model_path), 'model_sha256': sha(model_path), 'best_iteration': int(model.best_iteration), 'prediction_iteration_end': int(model.best_iteration) + 1, 'physical_rounds': int(model.get_booster().num_boosted_rounds()), 'physical_trees': int(config['learner']['gradient_booster']['gbtree_model_param']['num_trees']), 'partitions': next((t['partitions'] for t in contract['tasks'] if t['seed'] == seed)), 'validation_only_early_stopping': True, 'test_used_for_parameter_or_round_selection': False, 'sample_weights_or_dedup_used_for_training': False, 'warnings': warnings, 'contract_sha256': sha(OUT / 'PHASE_B_EXECUTION_CONTRACT.json')}
        save(folder / 'FIT_RECEIPT.json', receipt)
        event('LOCAL_WEIGHT_SAVED_BEFORE_TEST', seed=seed, best_iteration=receipt['best_iteration'])
        test = part['test']
        p = model.predict_proba(x[test], iteration_range=(0, int(model.best_iteration) + 1))
        assert p.dtype == np.float32 and p.shape == (len(test), 3) and np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-06, rtol=0)
        result = {'sample_id': [ids[i] for i in test], 'src_id': [ids[i] for i in test], 'seed': [seed] * len(test), 'target_city': ['FortWorth'] * len(test), 'source_city_or_model': ['LOCAL_REFERENCE'] * len(test), 'true_class': y[test], 'predicted_class': p.argmax(axis=1).astype(np.int64), 'input_row_index': test, 'native_group_id': meta.iloc[test].native_group_id.tolist(), 'primary_weight': np.ones(len(test), np.int8), 'native_equal_weight': meta.iloc[test].native_equal_weight.to_numpy(), 'model_sha256': [receipt['model_sha256']] * len(test)}
        result.update({f'prob_class{k}': p[:, k] for k in range(3)})
        pp = folder / 'TEST_PREDICTIONS.parquet'
        pq.write_table(pa.table(result), pp, compression='zstd')
        call = subprocess.run([sys.executable, '-B', str(OUT / '03_RELOAD_LOCAL_REFERENCE.py'), str(seed)], capture_output=True, text=True, encoding='utf-8')
        with (folder / 'RELOAD_STDOUT.txt').open('x', encoding='utf-8') as f:
            f.write(call.stdout)
        with (folder / 'RELOAD_STDERR.txt').open('x', encoding='utf-8') as f:
            f.write(call.stderr)
        assert call.returncode == 0 and load(folder / 'RELOAD_AUDIT.json')['status'] == 'PASS', call.stderr
        predictions.append(pq.read_table(pp))
        receipts.append(receipt)
        model_path.chmod(stat.S_IREAD)
        event('LOCAL_REFERENCE_COMPLETE', seed=seed)
        del model
        gc.collect()
    allp = pa.concat_tables(predictions)
    assert allp.num_rows == 12180
    pq.write_table(allp, OUT / 'ALL_LOCAL_REFERENCE_TEST_PREDICTIONS.parquet', compression='zstd')
    save(OUT / 'REFERENCE_TRAINING_COMPLETE.json', {'status': 'PASS', 'fit_calls': 5, 'seeds': SEEDS, 'all_reload_checks_pass': True, 'receipts': receipts, 'local_test_prediction_sha256': sha(OUT / 'ALL_LOCAL_REFERENCE_TEST_PREDICTIONS.parquet'), 'originals_verified': verify_originals()})
if __name__ == '__main__':
    try:
        main()
    except Exception:
        save(OUT / f'TRAINING_FAILURE_{int(time.time())}.json', {'at': now(), 'traceback': traceback.format_exc(), 'automatic_refit': False})
        raise
