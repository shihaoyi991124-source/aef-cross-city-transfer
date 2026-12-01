# Project research code; see LICENSE and provenance/source_map.csv.
"""ALL 24-key no-fit input preflight; no model construction or prediction."""
import os
from R3_SHARED import *
import csv

def main():
    DOC.mkdir(parents=True, exist_ok=True)
    before = OUT / 'R3_PROTECTED_INPUTS_BEFORE.json'
    if not before.exists():
        paths = []
        for folder, dirs, names in os.walk(ROOT):
            dirs[:] = [n for n in dirs if n not in ('.git', 'node_modules', '__pycache__') and Path(folder, n) not in (OUT, DOC)]
            paths.extend((Path(folder, n) for n in names))
        save(before, {p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
    protected = load(before)
    bad = [n for n, h in protected.items() if not (ROOT / n).is_file() or sha(ROOT / n) != h]
    assert not bad, bad
    env = environment()
    check_environment(env)
    r2 = load(R2 / 'MODEL_AND_ENVIRONMENT_MANIFEST.json')
    assert r2['status'] == 'PILOT_EQUIVALENCE_PASSED' and r2['input_contract']['contract']['gates'] == GATES
    assert load(R1 / 'evidence/RECONSTRUCTION_PILOT_DESIGN.json')['gates'] == GATES
    frozen = load(ROOT / 'outputs/frozen_external/stage09b_phaseA_manifest.txt')
    assert all((sha(ROOT / n) == h.lower() for n, h in frozen['files'].items()))
    assert sha(R2 / 'models/Shenzhen__seed20261008__reconstructed.ubj') == r2['model']['model_sha256']
    assert load(R2 / 'MODEL_RELOAD_RESULT.json')['status'] == 'PASS'
    existing = pd.read_csv(R2 / 'HISTORICAL_PROBABILITY_COMPARISON.csv', float_precision='round_trip')
    assert len(existing) == 5748 and existing.probability_max_abs_error.max() == 0 and (existing.entropy_abs_error.max() == 0)
    assert existing.class_equal.all()
    del existing
    source_records = []
    for city in CITIES:
        frame, x, y = source_data(city)
        for seed in SEEDS:
            groups, definition = source_split(city, seed, frame, x, y)
            if (city, seed) == REUSED:
                continue
            key = keyname(city, seed)
            rows = []
            for n, idx in groups.items():
                rows.extend(({'city': city, 'seed': seed, 'partition': n, 'original_city_row_index': int(i), 'sample_id': str(frame.iloc[i].sample_id), 'block_id': str(frame.iloc[i].block_id)} for i in idx))
            ids = OUT / 'preflight' / f'{key}_source_partitions.csv.gz'
            ids.parent.mkdir(parents=True, exist_ok=True)
            if not ids.exists():
                with gzip.open(ids, 'wt', encoding='utf-8', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            source_records.append({'city': city, 'seed': seed, 'key': key, 'partitions': definition['partitions'], 'expected_stage07_best_rounds': definition['stage07_fitted_iterations'], 'sample_partition_file': ids.relative_to(OUT).as_posix(), 'sample_partition_file_sha256': sha(ids), 'all_split_and_matrix_hashes_match': True})
        del frame, x, y
        gc.collect()
        pa.default_memory_pool().release_unused()
        event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'PREFLIGHT_SOURCE_DONE', city=city, keys_checked=5)
    historical = pd.read_parquet(ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet', columns=['sample_id', 'target_city', 'seed', 'source_city_or_model'])
    historical = historical.loc[historical.source_city_or_model.isin(CITIES)]
    assert not historical.duplicated(['source_city_or_model', 'seed', 'target_city', 'sample_id']).any()
    canonical = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_single_source.csv')
    target_records = []
    for seed in SEEDS:
        for target in TARGETS:
            meta, matrix, info = target_data(target, seed)
            for source in CITIES:
                h = historical.loc[(historical.source_city_or_model == source) & (historical.seed == seed) & (historical.target_city == target)]
                c = canonical.loc[(canonical.source_city == source) & (canonical.seed == seed) & (canonical.target_city == target)]
                assert len(c) == 1 and len(h) == len(meta) == int(c.iloc[0].target_test_samples)
                assert set(h.sample_id) == set(meta.sample_id)
                assert info['sorted_sample_id_sha256'] == c.iloc[0].target_test_sample_id_sha256.lower()
            ids = OUT / 'preflight' / f'{target}__{seed}_test_ids.csv'
            if not ids.exists():
                meta[['sample_id', 'city', 'block_id']].to_csv(ids, index=False, encoding='utf-8-sig')
            info |= {'test_id_file': ids.relative_to(OUT).as_posix(), 'test_id_file_sha256': sha(ids)}
            target_records.append(info)
            del meta, matrix
            gc.collect()
            pa.default_memory_pool().release_unused()
    assert len(source_records) == 24 and len(target_records) == 10
    gee = load(R1 / 'manual_validation/audit_data/OLD_AEF_NUMERIC_SUMMARY.json')
    assert gee['point_years'] == 63 and gee['components'] == 4032 and (gee['failed_components'] == 0) and (gee['tolerance'] == 1e-07)
    current = {'frozen_at': now(), 'stage': 'STAGE21C-E4-R3', 'new_keys': [[c, s] for c, s in KEYS], 'reused_key': list(REUSED), 'r2_model_path': 'outputs/ijde_revision/stage21c_e4_r2/models/Shenzhen__seed20261008__reconstructed.ubj', 'r2_model_sha256': r2['model']['model_sha256'], 'gates': GATES, 'xgb_explicit_config': XGB, 'features': FEATURES, 'matrix_dtype': 'float32', 'label_dtype': 'int64', 'preprocessing': 'No scaler/L2; original source row order', 'critical_input_hashes': {n: sha(ROOT / n) for n in CRITICAL}, 'execution_code_hashes': {n: sha(OUT / n) for n in ['R3_SHARED.py', 'R3_PREFLIGHT.py', 'R3_WORKER.py', 'R3_RELOAD.py', 'R3_CONTROLLER.py']}, 'r2_runner_sha256': sha(R2 / 'RUN_PILOT.py'), 'exact_r2_reader_ast_sha256': READER_AST_SHA256, 'source_records': source_records, 'target_records': target_records, 'environment': env, 'historical_source_prediction_records_all25': len(historical), 'new_target_total_records_expected': sum((t['samples'] for t in target_records)) * 5 - 5748, 'authorization': 'Only remaining 24 source models; reuse R2 unchanged; no new-city inference, calibration or export.'}
    lock = OUT / 'R3_FROZEN_PROTOCOL.json'
    if lock.exists():
        prior = load(lock)
        for n in current:
            if n not in ('frozen_at', 'environment'):
                assert current[n] == prior[n], n
    else:
        save(lock, current)
    res = resources()
    result = {'checked_at': now(), 'input_preflight_passed': True, 'all_24_keys_passed': True, 'resources': res, 'training_ready': res['passed'], 'protected_files': len(protected), 'protected_mismatches': bad, 'source_records': source_records, 'target_records': target_records, 'fit_calls': 0, 'r2_model_untouched': True, 'protocol_sha256': sha(lock), 'environment': env}
    attempts = OUT / 'preflight_attempts'
    attempts.mkdir(exist_ok=True)
    save(attempts / (datetime.now().strftime('%Y%m%d_%H%M%S') + '.json'), result)
    save(OUT / 'R3_ALL_KEY_PREFLIGHT_AUDIT.json', result)
    event(OUT / 'R3_EXECUTION_EVENTS.jsonl', 'ALL_KEY_PREFLIGHT_FINISHED', input_keys=24, training_ready=res['passed'], historical_records_all25=len(historical), new_expected_records=current['new_target_total_records_expected'], available_ram_gib=res['available_ram_bytes'] / 2 ** 30)
    return 0 if res['passed'] else 10
if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        save(OUT / 'R3_PREFLIGHT_FAILURE.json', {'at': now(), 'error': str(e), 'traceback': traceback.format_exc(), 'fit_calls': 0})
        raise
