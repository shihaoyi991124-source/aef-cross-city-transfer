# Project research code; see LICENSE and provenance/source_map.csv.
"""One source-model process; no other key fit, immutable native weight, auditable resume."""
import os
from R3_SHARED import *
import argparse, subprocess, traceback

def main(city, seed):
    assert (city, seed) in KEYS and (city, seed) != REUSED
    protocol = verify_protocol()
    assert load(OUT / 'R3_ALL_KEY_PREFLIGHT_AUDIT.json')['all_24_keys_passed']
    folder = OUT / 'runs' / keyname(city, seed)
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'RESULT.json'
    if result_path.exists():
        old = load(result_path)
        assert old['status'] == 'PASS', 'EQUIVALENCE_FAILURE_ALREADY_RECORDED_NO_RETRY'
        assert sha(Path(old['model_path'])) == old['model_sha256']
        for n, h in old['artifact_sha256'].items():
            assert sha(folder / n) == h
        print(json.dumps({'city': city, 'seed': seed, 'status': 'ALREADY_VALIDATED_NO_WRITE'}))
        return 0
    env = environment()
    cfg = check_environment(env)
    helper_module = helper()
    frame, x, y = source_data(city)
    groups, definition = source_split(city, seed, frame, x, y)
    pre = next((r for r in protocol['source_records'] if (r['city'], r['seed']) == (city, seed)))
    assert pre['partitions'] == definition['partitions']
    targets = {}
    target_x = {}
    for target in TARGETS:
        meta, matrix, info = target_data(target, seed)
        expected = next((r for r in protocol['target_records'] if r['target_city'] == target and r['seed'] == seed))
        assert all((info[n] == expected[n] for n in info))
        targets[target] = meta
        target_x[target] = matrix
    snapshot = resources()
    resource_file = folder / ('RESOURCE_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
    save(resource_file, snapshot)
    if not snapshot['passed']:
        save(folder / 'RESOURCE_BLOCK.json', {'at': now(), 'resources': snapshot, 'training_started': False})
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'WORKER_RESOURCE_BLOCK', city=city, seed=seed, ram_gib=snapshot['available_ram_bytes'] / 2 ** 30)
        return 10
    native = folder / 'model.ubj'
    receipt_path = folder / 'FIT_RECEIPT.json'
    guard = folder / 'FIT_AUTHORIZATION_CONSUMED.json'
    if guard.exists():
        if not native.is_file() or not receipt_path.is_file():
            save(folder / 'EXECUTION_BLOCK.json', {'at': now(), 'reason': 'CONSUMED_FIT_WITHOUT_COMPLETE_MODEL_RECEIPT', 'refit_allowed': False})
            return 12
        receipt = load(receipt_path)
        assert sha(native) == receipt['model_sha256']
        model = xgboost.XGBClassifier()
        model.load_model(native)
        assert attributes(model) == receipt['model_attributes']
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'RESUME_AUDIT_ONLY_NO_FIT', city=city, seed=seed)
    else:
        assert not native.exists() and (not receipt_path.exists()), 'REFUSING_MODEL_OVERWRITE'
        controller = load(OUT / 'R3_CONTROLLER_ACTIVE.json')
        assert controller['pid'] == os.getppid(), 'FIT_REQUIRES_SERIAL_CONTROLLER'
        with guard.open('x', encoding='utf-8') as f:
            json.dump({'at': now(), 'city': city, 'seed': seed, 'maximum_fit_calls': 1}, f, indent=2)
        model = helper_module.make_model('XGBoost', 'land_cover', seed, cfg)
        params = model.get_params(deep=True)
        assert params['n_estimators'] == 400 and params['n_jobs'] == 4 and (params['random_state'] == seed)
        save(folder / 'PREFIT_RESOURCE_CHECK.json', snapshot)
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'FIT_STARTED', city=city, seed=seed)
        warnings = []
        started = now()
        model, seconds, fitted_iterations = helper_module.fit_model(model, 'XGBoost', x[groups['train']], y[groups['train']], x[groups['validation']], y[groups['validation']], warnings, f'Stage21C-E4-R3 source={city} seed={seed}')
        model.save_model(native)
        attrs = attributes(model)
        save(folder / 'BOOSTER_CONFIG.json', json.loads(model.get_booster().save_config()))
        save(folder / 'VALIDATION_HISTORY.json', model.evals_result())
        receipt = {'source_city': city, 'seed': seed, 'fit_calls': 1, 'started_at': started, 'completed_at': now(), 'fit_seconds': seconds, 'fitted_iterations': fitted_iterations, 'expected_stage07_best_rounds': definition['stage07_fitted_iterations'], 'model_attributes': attrs, 'model_sha256': sha(native), 'model_bytes': native.stat().st_size, 'original_sklearn_parameters': params, 'warnings': warnings, 'environment': env, 'input_partition_hashes': definition['partitions'], 'protocol_sha256': sha(OUT / 'R3_FROZEN_PROTOCOL.json'), 'target_labels_or_test_results_used_for_fit_or_iteration_selection': False}
        save(receipt_path, receipt)
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'FIT_SAVED', city=city, seed=seed, fit_seconds=seconds, best_rounds=attrs['best_rounds'], num_trees=attrs['num_trees'], model_sha256=sha(native))
    checks = folder / 'checks'
    checks.mkdir(exist_ok=True)
    attempt = checks / f"attempt_{len(list(checks.glob('attempt_*'))) + 1:03d}"
    attempt.mkdir()
    historical = pd.read_parquet(ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet', filters=[('source_city_or_model', '==', city), ('seed', '==', seed)])
    assert not historical.duplicated(['target_city', 'sample_id']).any()
    canonical = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_single_source.csv')
    comparisons = []
    target_results = []
    cache = {}
    diffs = []
    for target in TARGETS:
        meta = targets[target]
        matrix = target_x[target]
        old = historical.loc[historical.target_city == target].set_index('sample_id')
        assert set(old.index) == set(meta.sample_id)
        old = old.loc[meta.sample_id]
        p_old = old[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(float)
        p = model.predict_proba(matrix)
        p_new = p.astype(float)
        difference = np.abs(p_new - p_old)
        assert p_new.shape == (len(meta), 3) and np.isfinite(p_new).all()
        predicted = np.argmax(p_new, axis=1).astype(np.int64)
        old_class = old.predicted_class.to_numpy(np.int64)
        clip = np.clip(p_new, 1e-15, 1.0)
        entropy = -(clip * np.log(clip)).sum(axis=1) / math.log(3.0)
        old_entropy = old.entropy.to_numpy(float)
        entropy_difference = np.abs(entropy - old_entropy)
        label_frame = pd.read_parquet(ROOT / f'data/processed/external/{target}_External_AEF_195D.parquet', columns=['sample_id', 'class']).set_index('sample_id')
        labels = label_frame.loc[meta.sample_id, 'class'].to_numpy(np.int64)
        metrics = helper_module.land_cover_metrics(labels, predicted)
        old_metrics = helper_module.land_cover_metrics(labels, old_class)
        ref = canonical.loc[(canonical.source_city == city) & (canonical.seed == seed) & (canonical.target_city == target)].iloc[0]
        cm_mismatches = sum((metrics[f'cm_{i}{j}'] != int(ref[f'cm_{i}{j}']) or metrics[f'cm_{i}{j}'] != old_metrics[f'cm_{i}{j}'] for i in range(3) for j in range(3)))
        macro_error = abs(metrics['macro_f1'] - float(ref.macro_f1))
        exp_error = abs(metrics['expansion_f1'] - float(ref.expansion_f1))
        gates = {'probability_max': float(difference.max()) <= GATES['probability_max_abs_error'], 'probability_mean': float(difference.mean()) <= GATES['probability_mean_abs_error'], 'class_agreement': bool(np.array_equal(predicted, old_class)), 'entropy_max': float(entropy_difference.max()) <= GATES['per_sample_entropy_max_abs_error'], 'mean_entropy': abs(float(entropy.mean() - old_entropy.mean())) <= GATES['mean_entropy_abs_error'], 'confusion_matrix': cm_mismatches == 0, 'macro_f1': macro_error <= GATES['macro_expansion_f1_abs_error_vs_10dp_archive'], 'expansion_f1': exp_error <= GATES['macro_expansion_f1_abs_error_vs_10dp_archive']}
        target_results.append({'target_city': target, 'samples': len(meta), 'probability_components': difference.size, 'probability_max_abs_error': float(difference.max()), 'probability_mean_abs_error': float(difference.mean()), 'class_agreement': float(np.mean(predicted == old_class)), 'entropy_max_abs_error': float(entropy_difference.max()), 'entropy_mean_abs_error': float(entropy_difference.mean()), 'mean_entropy_abs_error': abs(float(entropy.mean() - old_entropy.mean())), 'cm_mismatches': cm_mismatches, 'macro_f1_archive_error': macro_error, 'expansion_f1_archive_error': exp_error, 'metrics': metrics, 'historical_probability_metrics': old_metrics, 'gates': gates, 'passed': all(gates.values())})
        row = pd.DataFrame({'source_city': city, 'seed': seed, 'target_city': target, 'sample_id': meta.sample_id.to_numpy(), 'true_class': labels, 'historical_class': old_class, 'reconstructed_class': predicted, 'class_equal': predicted == old_class, 'historical_entropy': old_entropy, 'reconstructed_entropy': entropy, 'entropy_abs_error': entropy_difference, 'probability_max_abs_error': difference.max(axis=1), 'probability_mean_abs_error': difference.mean(axis=1)})
        for i in range(3):
            row[f'historical_prob_class{i}'] = p_old[:, i]
            row[f'reconstructed_prob_class{i}'] = p_new[:, i]
            row[f'prob_abs_error_class{i}'] = difference[:, i]
        comparisons.append(row)
        diffs.append(difference)
        cache[target + '_x'] = matrix
        cache[target + '_p'] = p
    joined = pd.concat(comparisons, ignore_index=True)
    joined.to_csv(attempt / 'HISTORICAL_PROBABILITY_COMPARISON.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    nonzero = joined.loc[(joined.probability_max_abs_error > 0) | (joined.entropy_abs_error > 0) | ~joined.class_equal]
    failed = joined.loc[(joined.probability_max_abs_error > 1e-07) | (joined.entropy_abs_error > 1e-06) | ~joined.class_equal]
    nonzero.to_csv(attempt / 'ALL_NONZERO_DIFFERENCES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    failed.to_csv(attempt / 'FAILED_SAMPLE_GATES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    source_p = model.predict_proba(x[groups['test']])
    source_metrics = helper_module.land_cover_metrics(y[groups['test']], np.argmax(source_p, axis=1))
    same = pd.read_csv(ROOT / 'outputs/tables/stage07_same_city_runs.csv')
    same = same.loc[(same.source_city == city) & (same.seed == seed) & (same.model == 'XGBoost') & (same.feature_set == 'AEF-192')].iloc[0]
    source_cm_pass = all((source_metrics[f'cm_{i}{j}'] == int(same[f'cm_{i}{j}']) for i in range(3) for j in range(3)))
    source_f1_error = max((abs(source_metrics[k] - float(same[k])) for k in ('macro_f1', 'expansion_f1')))
    source_gate = source_cm_pass and source_f1_error <= 5e-10
    cache['source_test_x'] = x[groups['test']]
    cache['source_test_p'] = source_p
    np.savez_compressed(attempt / 'reload_cache.npz', **cache)
    save(attempt / 'RELOAD_CONTRACT.json', {'city': city, 'seed': seed, 'model_path': str(native.resolve()), 'model_sha256': sha(native), 'cache_sha256': sha(attempt / 'reload_cache.npz'), 'model_attributes': attributes(model), 'matrix_hashes': {k[:-2]: arrsha(a) for k, a in cache.items() if k.endswith('_x')}})
    completed = subprocess.run([sys.executable, '-B', str(OUT / 'R3_RELOAD.py'), str(attempt / 'RELOAD_CONTRACT.json')], capture_output=True, text=True)
    (attempt / 'reload_stdout.txt').write_text(completed.stdout, encoding='utf-8')
    (attempt / 'reload_stderr.txt').write_text(completed.stderr, encoding='utf-8')
    reload = load(attempt / 'reload_result.json') if (attempt / 'reload_result.json').is_file() else {'status': 'FAIL', 'reason': 'NO_RELOAD_RESULT'}
    all_differences = np.concatenate(diffs, axis=0)
    iteration_gate = receipt['fitted_iterations'] == definition['stage07_fitted_iterations']
    passed = iteration_gate and source_gate and all((t['passed'] for t in target_results)) and (completed.returncode == 0) and (reload['status'] == 'PASS')
    result = {'status': 'PASS' if passed else 'FAIL', 'source_city': city, 'seed': seed, 'key': keyname(city, seed), 'completed_at': now(), 'model_path': str(native.resolve()), 'model_sha256': sha(native), 'model_bytes': native.stat().st_size, 'model_attributes': attributes(model), 'fit_calls': 1, 'fit_seconds': receipt['fit_seconds'], 'expected_stage07_best_rounds': definition['stage07_fitted_iterations'], 'iteration_gate': iteration_gate, 'source_test_metrics': source_metrics, 'source_test_gate': source_gate, 'source_f1_archive_error': source_f1_error, 'target_results': target_results, 'total_samples': len(joined), 'probability_components': all_differences.size, 'probability_max_abs_error': float(all_differences.max()), 'probability_mean_abs_error': float(all_differences.mean()), 'class_agreement': float(joined.class_equal.mean()), 'entropy_max_abs_error': float(joined.entropy_abs_error.max()), 'nonzero_rows': len(nonzero), 'failed_sample_rows': len(failed), 'reload': reload, 'reload_pass': reload['status'] == 'PASS', 'attempt_path': attempt.relative_to(folder).as_posix(), 'comparison_path': (attempt / 'HISTORICAL_PROBABILITY_COMPARISON.csv').relative_to(ROOT).as_posix(), 'source_definition': pre, 'target_input_definitions': [r for r in protocol['target_records'] if r['seed'] == seed], 'environment': env, 'protocol_sha256': sha(OUT / 'R3_FROZEN_PROTOCOL.json'), 'target_results_not_used_for_training_or_iteration_selection': True, 'original_model_bytes_recovered': False}
    result['artifact_sha256'] = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file() and p.name != 'RESULT.json'}
    save(result_path, result)
    event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'MODEL_AUDIT_FINISHED', city=city, seed=seed, status=result['status'], samples=len(joined), probability_max=result['probability_max_abs_error'], probability_mean=result['probability_mean_abs_error'], reload=result['reload_pass'])
    return 0 if passed else 2
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--city', required=True, choices=CITIES)
    p.add_argument('--seed', required=True, type=int, choices=SEEDS)
    a = p.parse_args()
    try:
        sys.exit(main(a.city, a.seed))
    except Exception as e:
        folder = OUT / 'runs' / keyname(a.city, a.seed)
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / ('EXECUTION_ERROR_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.json'), {'at': now(), 'error': str(e), 'traceback': traceback.format_exc(), 'refit_not_permitted_after_guard': True})
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'WORKER_EXECUTION_ERROR', city=a.city, seed=a.seed, error=str(e))
        raise
