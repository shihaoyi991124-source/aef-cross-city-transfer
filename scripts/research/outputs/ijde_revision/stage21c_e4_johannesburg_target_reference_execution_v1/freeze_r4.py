# Project research code; see LICENSE and provenance/source_map.csv.
"""PHASE 1: no target-label/reference loading. Entropy from saved source probabilities only."""
from common import *
import os, stat

def main():
    risk = OUT / 'risk'
    risk.mkdir(exist_ok=True)
    if (risk / 'R4_FROZEN_SHA256.json').exists():
        verify_risk()
        event('R4_ALREADY_FROZEN_NO_RECALCULATION')
        return
    started = now()
    environment()
    source = INFER / 'ALL_SAMPLE_PREDICTIONS.parquet'
    cal = ROOT / 'outputs/tables/stage09b_frozen_risk_calibrators.csv'
    plan = PLAN / 'FIVE_TARGET_REFERENCE_TRAINING_TASKS.json'
    r = next((r for r in csv_read(cal) if r['risk_model'] == 'R4'))
    assert r['predictor'] == 'mean_entropy' and r['outcome'] == 'actual_macro_gap'
    predictions = pq.read_table(source, columns=['sample_id', 'source_city', 'seed', 'prob_class0', 'prob_class1', 'prob_class2']).to_pydict()
    assert len(predictions['sample_id']) == 66080
    seeds = []
    directions = []
    for city in SOURCES:
        values = []
        for seed in SEEDS:
            chosen = [i for i, (c, s) in enumerate(zip(predictions['source_city'], predictions['seed'])) if c == city and s == seed]
            task = next((t for t in load(plan)['tasks'] if t['seed'] == seed))
            ids = [predictions['sample_id'][i] for i in chosen]
            assert idsha(ids) == task['partitions']['test']['ordered_id_sha256']
            p = np.column_stack([np.array(predictions[f'prob_class{k}'], dtype=np.float64)[chosen] for k in range(3)])
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            q = np.clip(p, 1e-15, 1.0)
            entropy = -(q * np.log(q)).sum(axis=1) / math.log(3.0)
            value = float(entropy.mean())
            values.append(value)
            seeds.append({'source_city': city, 'seed': seed, 'test_samples': len(ids), 'test_ordered_id_sha256': idsha(ids), 'mean_entropy': value, 'entropy_float64_bytes_sha256': hashlib.sha256(entropy.tobytes()).hexdigest()})
        mean = float(np.mean(values))
        pred = float(r['intercept']) + float(r['coefficient']) * mean
        directions.append({'source_city': city, 'target_city': 'Johannesburg', 'n_seeds': 5, 'mean_entropy': mean, 'mean_entropy_seed_std': float(np.std(values, ddof=1)), 'R4_predicted_macro_gap': pred, 'R4_predicted_high_risk_gap_ge_0_05': pred >= 0.05})
    csv_save(risk / 'R4_SEED_ENTROPY_FROZEN.csv', seeds)
    csv_save(risk / 'R4_DIRECTION_PREDICTIONS_FROZEN.csv', directions)
    manifest = {'status': 'R4_PREDICTIONS_FROZEN_BEFORE_TARGET_REFERENCE_FIT', 'started_at_utc': started, 'frozen_at_utc': now(), 'input_sha256': {str(p): sha(p) for p in [source, cal, plan, BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json']}, 'execution_code_sha256': {str(OUT / n): sha(OUT / n) for n in SCRIPTS}, 'calibrator_row_exact_csv_strings': r, 'coefficient_precision': 'Canonical CSV 10 decimal places, no refit or reconstruction', 'formula': 'clip float64 p [1e-15,1], no renormalization; H=-sum(p ln p)/ln(3); test-point mean per seed, then unweighted mean of five seeds; original intercept+slope*mean_entropy; no gap clipping', 'target_label_columns_read': [], 'local_reference_results_read': False, 'R1_PCD_computed': False, 'chronology_limit': 'Source test outcomes had already been observed; only the new R4 predictions are frozen before local-reference fits/actual gap revelation. Not original CD/HZ fully blind chronology.'}
    save(risk / 'R4_FREEZE_MANIFEST.json', manifest)
    files = [risk / 'R4_SEED_ENTROPY_FROZEN.csv', risk / 'R4_DIRECTION_PREDICTIONS_FROZEN.csv', risk / 'R4_FREEZE_MANIFEST.json']
    save(risk / 'R4_FROZEN_SHA256.json', {str(p): sha(p) for p in files})
    for p in files + [risk / 'R4_FROZEN_SHA256.json']:
        os.chmod(p, stat.S_IREAD)
    event('R4_FREEZE_COMPLETED', directions=5, seed_entropy_records=25, manifest_sha256=sha(risk / 'R4_FREEZE_MANIFEST.json'))
if __name__ == '__main__':
    main()
