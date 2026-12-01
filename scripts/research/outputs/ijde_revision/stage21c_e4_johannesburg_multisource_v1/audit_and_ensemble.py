# Project research code; see LICENSE and provenance/source_map.csv.
"""Multisource reuse audit + original uniform-probability ensemble, no fitting.

POOLED5 is not substituted with POOLED4 or ENSEMBLE5 when weights are absent.
Only project-local file/archive metadata are searched. No unsafe pickle load.
"""
import os
from pathlib import Path
from collections import defaultdict
import ast, csv, hashlib, json, re, subprocess, zipfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn.metrics as skm
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_multisource_v1'
BASE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
SINGLE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1'
LOCAL = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1'
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
SEEDS = list(range(20261008, 20261013))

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

def text(p, v):
    with Path(p).open('x', encoding='utf-8') as f:
        f.write(v)

def readcsv(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))

def writecsv(p, rows):
    with Path(p).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def idsha(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()

def metrics_helper():
    code = (SINGLE / 'run_frozen_inference.py').read_text(encoding='utf-8')
    fn = next((n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == 'metrics'))
    ns = {'np': np, 'skm': skm}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'SAME_PREVIOUS_METRICS_ONLY', 'exec'), ns)
    return ns['metrics']

def model_inventory():
    compat = load(BASE / 'SOURCE_25_MODEL_COMPATIBILITY.json')
    known = {str(Path(r['model_path']).resolve()): ('SOURCE_SINGLE', r['sha256']) for r in compat['models']}
    for seed in SEEDS:
        path = LOCAL / 'models' / f'seed{seed}' / 'model.ubj'
        known[str(path.resolve())] = ('JOHANNESBURG_REFERENCE', load(path.parent / 'FIT_RECEIPT.json')['model_sha256'])
    files = subprocess.run(['rg', '--files', '--hidden', '--no-ignore', '-g', '!**/.git/**', '-g', '!**/node_modules/**', '-g', '!**/__pycache__/**', str(ROOT)], capture_output=True, text=True, encoding='utf-8', check=True).stdout.splitlines()
    suffixes = {'.ubj', '.pkl', '.pickle', '.joblib', '.model', '.bin', '.xgb', '.sav', '.onnx'}
    native = []
    archives = []
    model_json = []
    bibtex_count = 0
    for name in files:
        p = Path(name)
        if p.suffix.lower() in suffixes:
            category, expected = known.get(str(p.resolve()), ('UNIDENTIFIED_MODEL_LIKE_FILE', None))
            actual = sha(p)
            if expected:
                assert actual == expected
            native.append({'path': str(p), 'category': category, 'sha256': actual})
        elif p.suffix.lower() == '.bst':
            if 'ENTRY' in p.read_text(encoding='utf-8', errors='replace')[:16000]:
                bibtex_count += 1
        elif p.suffix.lower() == '.json':
            value = p.read_text(encoding='utf-8-sig', errors='replace')
            if re.search('"trees"\\s*:\\s*\\[', value) and '"learner"' in value:
                model_json.append({'path': str(p), 'sha256': sha(p)})
        elif p.suffix.lower() == '.zip':
            with zipfile.ZipFile(p) as z:
                candidates = []
                for member in z.infolist():
                    q = Path(member.filename)
                    if q.suffix.lower() in suffixes:
                        candidates.append(member.filename)
                    elif q.suffix.lower() == '.json' and member.file_size <= 20 * 2 ** 20:
                        value = z.read(member).decode('utf-8', errors='replace')
                        if re.search('"trees"\\s*:\\s*\\[', value) and '"learner"' in value:
                            candidates.append(member.filename)
                archives.append({'archive_path': str(p), 'model_like_members': candidates})
    unknown = [r for r in native if r['category'] == 'UNIDENTIFIED_MODEL_LIKE_FILE']
    assert not unknown and (not model_json) and (not any((r['model_like_members'] for r in archives))), 'Unidentified candidate: audit provenance before use'
    assert len(native) == 30
    source08 = ROOT / 'scripts/08_label_free_transfer_risk.py'
    source09 = ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py'
    assert 'save_model(' not in source08.read_text(encoding='utf-8') and 'save_model(' not in source09.read_text(encoding='utf-8')
    return {'status': 'POOLED5_WEIGHTS_NOT_LOCATED_IN_INSPECTED_PROJECT', 'scope': str(ROOT), 'native_files': native, 'full_booster_json_candidates': model_json, 'archive_inventory': archives, 'excluded_bibtex_bst_count': bibtex_count, 'outside_project_searched': False, 'source08_serializes_pooled_model': False, 'source09_serializes_pooled_model': False, 'pooling_definition': 'Stage08 pooled 4 sources excluding development target; Stage09B POOLED5 concatenates all five Chinese training subsets and validation subsets in fixed city order per seed', 'pooled5_reuse': 'BLOCKED_MISSING_WEIGHTS', 'pooled_reconstruction_or_fit': 0, 'historical_pooled_predictions': 'CD/HZ probabilities exist; not a loadable classifier for new inputs', 'required_to_unblock': 'Five provenance-verified saved POOLED5 weights; if absent, separate authorization for reconstruction with historical CD/HZ output-equivalence gates. Not authorized/executed here.'}

def validate_original_ensemble():
    path = ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet'
    cols = ['sample_id', 'target_city', 'seed', 'source_city_or_model', 'predicted_class', 'prob_class0', 'prob_class1', 'prob_class2']
    frame = pq.read_table(path, columns=cols, filters=[('source_city_or_model', 'in', SOURCES + ['ENSEMBLE5'])]).to_pandas()
    checks = []
    for city in ['Chengdu', 'Hangzhou']:
        for seed in SEEDS:
            ensemble = frame.loc[(frame.target_city == city) & (frame.seed == seed) & (frame.source_city_or_model == 'ENSEMBLE5')]
            ids = ensemble.sample_id.tolist()
            arrays = []
            for source in SOURCES:
                rows = frame.loc[(frame.target_city == city) & (frame.seed == seed) & (frame.source_city_or_model == source)].set_index('sample_id')
                assert len(rows) == len(ids) and set(rows.index) == set(ids)
                arrays.append(rows.loc[ids, ['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float32))
            calculated = np.mean(arrays, axis=0)
            old = ensemble[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float32)
            exact = calculated.tobytes() == old.tobytes()
            assert exact and np.array_equal(calculated.argmax(axis=1), ensemble.predicted_class.to_numpy())
            checks.append({'target_city': city, 'seed': seed, 'samples': len(ids), 'probability_bitwise_equal': exact, 'max_absolute_probability_difference': float(np.abs(calculated - old).max()), 'predicted_classes_identical': True})
    return checks

def main():
    assert not (OUT / 'FINAL_MULTISOURCE_AUDIT.json').exists(), 'Completed version preserved'
    DOC.mkdir(parents=True, exist_ok=True)
    inventory = model_inventory()
    save(OUT / 'POOLED5_MODEL_REUSE_AUDIT.json', inventory)
    historic = validate_original_ensemble()
    save(OUT / 'HISTORICAL_ENSEMBLE_PROTOCOL_REPLAY.json', historic)
    cfg = load(BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    for name in ['MODEL_INPUT_ROW_ORDER.json', 'Johannesburg_BLOCK_SPLITS_FROZEN.csv', 'Johannesburg_AEF192_WITH_METADATA.parquet']:
        assert sha(BASE / name) == cfg['artifact_sha256'][name]
    pred_path = SINGLE / 'ALL_SAMPLE_PREDICTIONS.parquet'
    local_pred = LOCAL / 'ALL_LOCAL_TEST_PREDICTIONS.parquet'
    paths = [pred_path, local_pred, SINGLE / 'ALL_SOURCE_SEED_METRICS.csv', LOCAL / 'LOCAL_REFERENCE_METRICS.csv', BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json', BASE / 'MODEL_INPUT_ROW_ORDER.json', BASE / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv', BASE / 'Johannesburg_AEF192_WITH_METADATA.parquet', ROOT / 'scripts/08_label_free_transfer_risk.py', ROOT / 'scripts/09b_phaseA_freeze_external_predictions.py', ROOT / 'scripts/09b_phaseB_reveal_external_outcomes.py', ROOT / 'outputs/frozen_external/stage09b_external_sample_predictions.parquet', ROOT / 'docs/ijde_revision/stage21c_e4_r4/R4_LABEL_PROTOCOL_AUDIT.md']
    paths += list((LOCAL / 'risk').iterdir())
    input_hashes = {str(p): sha(p) for p in paths if p.is_file()}
    assert all((sha(Path(p)) == h for p, h in load(LOCAL / 'risk/R4_FROZEN_SHA256.json').items()))
    save(OUT / 'INPUT_SHA256.json', input_hashes)
    source = pq.read_table(pred_path).to_pandas()
    local = pq.read_table(local_pred).to_pandas()
    meta = pq.read_table(cfg['master_path'], columns=['sample_id', 'class', 'native_group_id', 'native_equal_weight', 'block_id']).to_pandas()
    assert meta.sample_id.tolist() == load(BASE / 'MODEL_INPUT_ROW_ORDER.json')
    old_source = readcsv(SINGLE / 'ALL_SOURCE_SEED_METRICS.csv')
    old_local = readcsv(LOCAL / 'LOCAL_REFERENCE_METRICS.csv')
    metrics = metrics_helper()
    all_rows = []
    ensemble_rows = []
    comparisons = []
    predictions = []
    sensitivity = []
    metric_names = None
    for seed in SEEDS:
        test = cfg['test_indices_by_seed'][str(seed)]
        target = meta.iloc[test]
        ids = target.sample_id.tolist()
        y = target['class'].to_numpy(np.int64)
        weights = target.native_equal_weight.to_numpy(np.float64)
        arrays = []
        for city in SOURCES:
            rows = source.loc[(source.source_city == city) & (source.seed == seed)]
            assert rows.sample_id.tolist() == ids and np.array_equal(rows.true_class.to_numpy(), y)
            arrays.append(rows[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float32))
        probability = np.mean(arrays, axis=0)
        prediction = probability.argmax(axis=1)
        assert probability.dtype == np.float32 and np.isfinite(probability).all()
        assert np.allclose(probability.sum(axis=1), 1, atol=1e-06, rtol=0)
        local_rows = local.loc[local.seed == seed]
        assert local_rows.sample_id.tolist() == ids and np.array_equal(local_rows.true_class.to_numpy(), y)
        for weighting, weight in [('point_weight', None), ('native_equal_weight', weights)]:
            ensemble = metrics(y, prediction, weight)
            if metric_names is None:
                metric_names = [k for k in ensemble if not k.startswith('cm_')]
            ensemble_rows.append({'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **ensemble})
            all_rows.append({'method': 'ENSEMBLE5', 'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **{k: ensemble[k] for k in metric_names}})
            singles = []
            for ci, city in enumerate(SOURCES):
                values = metrics(y, arrays[ci].argmax(axis=1), weight)
                archived = next((r for r in old_source if r['source_city'] == city and int(r['seed']) == seed and (r['weighting'] == weighting)))
                assert all((abs(values[k] - float(archived[k])) < 1e-12 for k in values))
                singles.append(values)
                all_rows.append({'method': 'SINGLE_' + city, 'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **{k: values[k] for k in metric_names}})
            reference = metrics(y, local_rows.predicted_class.to_numpy(), weight)
            archived = next((r for r in old_local if int(r['seed']) == seed and r['weighting'] == weighting))
            assert all((abs(reference[k] - float(archived[k])) < 1e-12 for k in reference))
            mean = {k: float(np.mean([s[k] for s in singles])) for k in metric_names}
            all_rows.append({'method': 'MEAN_SINGLE_METRICS', 'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **mean})
            all_rows.append({'method': 'LOCAL_REFERENCE', 'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **{k: reference[k] for k in metric_names}})
            comparison = {'seed': seed, 'weighting': weighting, 'test_samples': len(ids), 'ensemble_macro_f1': ensemble['macro_f1'], 'ensemble_expansion_f1': ensemble['expansion_f1'], 'mean_single_macro_f1': mean['macro_f1'], 'mean_single_expansion_f1': mean['expansion_f1'], 'local_reference_macro_f1': reference['macro_f1'], 'local_reference_expansion_f1': reference['expansion_f1'], 'ensemble_minus_mean_single_macro_f1': ensemble['macro_f1'] - mean['macro_f1'], 'ensemble_minus_mean_single_expansion_f1': ensemble['expansion_f1'] - mean['expansion_f1'], 'local_minus_ensemble_macro_f1': reference['macro_f1'] - ensemble['macro_f1'], 'local_minus_ensemble_expansion_f1': reference['expansion_f1'] - ensemble['expansion_f1'], 'best_single_macro_retrospective': max((s['macro_f1'] for s in singles)), 'best_single_expansion_retrospective': max((s['expansion_f1'] for s in singles)), 'ensemble_minus_best_single_macro': ensemble['macro_f1'] - max((s['macro_f1'] for s in singles)), 'ensemble_minus_best_single_expansion': ensemble['expansion_f1'] - max((s['expansion_f1'] for s in singles)), 'single_source_macro_range': max((s['macro_f1'] for s in singles)) - min((s['macro_f1'] for s in singles)), 'single_source_expansion_range': max((s['expansion_f1'] for s in singles)) - min((s['expansion_f1'] for s in singles)), 'POOLED5_status': 'BLOCKED_MISSING_WEIGHTS'}
            comparisons.append(comparison)
        out = {'sample_id': ids, 'seed': [seed] * len(ids), 'method': ['ENSEMBLE5'] * len(ids), 'true_class': y, 'predicted_class': prediction, 'native_group_id': target.native_group_id.tolist(), 'native_equal_weight': weights, 'block_id': target.block_id.tolist(), 'input_version': ['JH_SCHEME_B_V1'] * len(ids)}
        out.update({f'prob_class{k}': probability[:, k] for k in range(3)})
        predictions.append(pa.table(out))
    for seed in SEEDS:
        a = next((r for r in ensemble_rows if r['seed'] == seed and r['weighting'] == 'point_weight'))
        b = next((r for r in ensemble_rows if r['seed'] == seed and r['weighting'] == 'native_equal_weight'))
        row = {'seed': seed}
        for m in metric_names:
            row[m + '_signed_change'] = b[m] - a[m]
            row[m + '_absolute_change'] = abs(b[m] - a[m])
        sensitivity.append(row)
    summaries = []
    for weighting in ['point_weight', 'native_equal_weight']:
        for method in sorted({r['method'] for r in all_rows}):
            subset = [r for r in all_rows if r['method'] == method and r['weighting'] == weighting]
            assert len(subset) == 5
            row = {'method': method, 'weighting': weighting, 'n_seeds': 5}
            for m in metric_names:
                values = np.array([r[m] for r in subset])
                row[m + '_mean'] = float(values.mean())
                row[m + '_std'] = float(values.std(ddof=1))
            summaries.append(row)
    writecsv(OUT / 'ENSEMBLE5_METRICS.csv', ensemble_rows)
    writecsv(OUT / 'ALL_METHOD_SAME_TEST_COMPARISON.csv', all_rows)
    writecsv(OUT / 'METHOD_FIVE_SEED_SUMMARY.csv', summaries)
    writecsv(OUT / 'ENSEMBLE5_PAIRED_COMPARISONS.csv', comparisons)
    writecsv(OUT / 'ENSEMBLE5_NATIVE_EQUAL_SENSITIVITY.csv', sensitivity)
    combined = pa.concat_tables(predictions)
    assert combined.num_rows == 13216
    pq.write_table(combined, OUT / 'ENSEMBLE5_ALL_TEST_PREDICTIONS.parquet', compression='zstd')
    saved = pq.read_table(OUT / 'ENSEMBLE5_ALL_TEST_PREDICTIONS.parquet').to_pandas()
    for seed in SEEDS:
        part = saved.loc[saved.seed == seed]
        assert np.array_equal(part[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy().argmax(axis=1), part.predicted_class.to_numpy())
        for weighting, w in [('point_weight', None), ('native_equal_weight', part.native_equal_weight.to_numpy())]:
            values = metrics(part.true_class.to_numpy(), part.predicted_class.to_numpy(), w)
            old = next((r for r in ensemble_rows if r['seed'] == seed and r['weighting'] == weighting))
            assert all((abs(values[k] - old[k]) < 1e-12 for k in values))
    assert all((sha(Path(p)) == h for p, h in input_hashes.items()))
    assert all((sha(Path(r['path'])) == r['sha256'] for r in inventory['native_files']))
    point = [r for r in comparisons if r['weighting'] == 'point_weight']
    summary_point = [r for r in summaries if r['weighting'] == 'point_weight']
    audit = {'status': 'ENSEMBLE5_COMPLETE_POOLED5_BLOCKED_MISSING_WEIGHTS', 'ensemble_test_predictions': 13216, 'ensemble_source_probabilities_used': 66080, 'ensemble_seed_keys': 5, 'native_equal_seed_keys': 5, 'historical_CDHZ_replay_cases': 10, 'historical_ensemble_probability_replay': 'BITWISE_IDENTICAL', 'source_or_local_predictions_changed': 0, 'source_or_local_metric_mismatches': 0, 'model_fits': 0, 'pooled_model_reconstruction': 0, 'model_predict_calls': 0, 'R4_recalculation_or_calibration': 0, 'protected_hash_changes': 0, 'GEE_queries': 0, 'new_city_model_inference': 0, 'manuscript_change': 0, 'macro_gain_positive_seeds': sum((r['ensemble_minus_mean_single_macro_f1'] > 0 for r in point)), 'expansion_gain_positive_seeds': sum((r['ensemble_minus_mean_single_expansion_f1'] > 0 for r in point)), 'macro_gain_mean': float(np.mean([r['ensemble_minus_mean_single_macro_f1'] for r in point])), 'expansion_gain_mean': float(np.mean([r['ensemble_minus_mean_single_expansion_f1'] for r in point]))}
    save(OUT / 'FINAL_MULTISOURCE_AUDIT.json', audit)
    table = '\n'.join(('| ' + r['method'] + ' | ' + ' | '.join((f"{r[m + '_mean']:.6f} ± {r[m + '_std']:.6f}" for m in ['macro_f1', 'expansion_f1', 'accuracy'])) + ' |' for r in summary_point))
    per_seed = '\n'.join((f"| {r['seed']} | {r['ensemble_macro_f1']:.6f} | {r['ensemble_expansion_f1']:.6f} | {r['ensemble_minus_mean_single_macro_f1']:+.6f} | {r['ensemble_minus_mean_single_expansion_f1']:+.6f} | {r['ensemble_minus_best_single_macro']:+.6f} |" for r in point))
    change_macro = max((r['macro_f1_absolute_change'] for r in sensitivity))
    change_exp = max((r['expansion_f1_absolute_change'] for r in sensitivity))
    report = f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{len(inventory['archive_inventory'])}\n{table}\n{per_seed}\n{audit['macro_gain_mean']:+.6f}\n{audit['macro_gain_positive_seeds']}\n{audit['expansion_gain_mean']:+.6f}\n{audit['expansion_gain_positive_seeds']}\n{change_macro:.9f}\n{change_exp:.9f}\n"
    text(DOC / 'MULTISOURCE_COMPARISON_REPORT_ZH.md', report)
    save(OUT / 'DELIVERABLE_SHA256.json', {str(p): sha(p) for p in sorted(list(OUT.rglob('*')) + list(DOC.iterdir())) if p.is_file()})
    print(json.dumps({'audit': audit, 'summary': summary_point, 'sensitivity_max': {'macro': change_macro, 'expansion': change_exp}, 'report': str(DOC / 'MULTISOURCE_COMPARISON_REPORT_ZH.md')}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
