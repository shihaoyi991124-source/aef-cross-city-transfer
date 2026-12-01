# Project research code; see LICENSE and provenance/source_map.csv.
"""Evaluate already saved/frozen POOLED5 predictions; NO model imports or fits."""
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast, hashlib, json, stat
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn.metrics as skm
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_pooled5_comparison_v1'
DATA = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
OLD = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_multisource_v1'
SINGLE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1'
LOCAL = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1'
SEEDS = list(range(20261008, 20261013))
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']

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

def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')

def metrics_helper():
    code = (SINGLE / 'run_frozen_inference.py').read_text(encoding='utf-8')
    fn = next((n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == 'metrics'))
    ns = {'np': np, 'skm': skm}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'FROZEN_JH_METRICS_HELPER', 'exec'), ns)
    return ns['metrics']

def main():
    assert not (OUT / 'FINAL_POOLED5_COMPARISON_AUDIT.json').exists(), 'Completed version preserved'
    frozen = load(OUT / 'PREDICTIONS_FROZEN_MANIFEST.json')
    assert frozen['status'] == 'ALL_FIVE_POOLED5_PREDICTIONS_SAVED_BEFORE_EVALUATION'
    assert frozen['metrics_computed'] is False and frozen['target_labels_loaded'] is False
    assert all((sha(p) == h for p, h in frozen['files'].items()))
    contract = load(OUT / 'INPUT_AND_MODEL_CONTRACT.json')
    fix = load(OUT / 'EVALUATION_TECHNICAL_FIX.json')
    assert sha(OUT / '02_EVALUATE_AND_REPORT.py') == contract['evaluation_script_sha256'] == fix['original_script_sha256']
    assert sha(Path(__file__)) == fix['corrected_script_sha256']
    started = now()
    cfg = load(DATA / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    pred = pq.read_table(OUT / 'ALL_POOLED5_TEST_PREDICTIONS_FROZEN.parquet').to_pandas()
    assert len(pred) == 13216 and (not pred.duplicated(['seed', 'sample_id']).any())
    meta = pq.read_table(cfg['master_path'], columns=['sample_id', 'class', 'label', 'block_id', 'native_group_id', 'native_group_size', 'native_equal_weight']).to_pandas()
    assert meta.sample_id.tolist() == load(DATA / 'MODEL_INPUT_ROW_ORDER.json') and np.array_equal(meta['class'], meta.label)
    assert meta['class'].astype(np.int64).value_counts().to_dict() == {0: 6000, 1: 6000, 2: 6000}
    assert meta.native_group_id.nunique() == 17879 and np.array_equal(meta.native_equal_weight.to_numpy(), 1 / meta.native_group_size.to_numpy())
    source = pq.read_table(SINGLE / 'ALL_SAMPLE_PREDICTIONS.parquet').to_pandas()
    local = pq.read_table(LOCAL / 'ALL_LOCAL_TEST_PREDICTIONS.parquet').to_pandas()
    ensemble = pq.read_table(OLD / 'ENSEMBLE5_ALL_TEST_PREDICTIONS.parquet').to_pandas()
    previous = pd.read_csv(OLD / 'ALL_METHOD_SAME_TEST_COMPARISON.csv', float_precision='round_trip')
    single_metrics = pd.read_csv(SINGLE / 'ALL_SOURCE_SEED_METRICS.csv', float_precision='round_trip')
    local_metrics = pd.read_csv(LOCAL / 'LOCAL_REFERENCE_METRICS.csv', float_precision='round_trip')
    ensemble_metrics = pd.read_csv(OLD / 'ENSEMBLE5_METRICS.csv', float_precision='round_trip')
    metrics = metrics_helper()
    all_rows = []
    pooled_rows = []
    paired = []
    misses = []
    labeled = []
    metric_names = None
    for seed in SEEDS:
        test = meta.iloc[cfg['test_indices_by_seed'][str(seed)]]
        ids = test.sample_id.tolist()
        y = test['class'].to_numpy(np.int64)
        w = test.native_equal_weight.to_numpy(np.float64)
        pool = pred.loc[pred.seed == seed]
        assert pool.sample_id.tolist() == ids and np.array_equal(pool.native_equal_weight.to_numpy(), w)
        assert pool.native_group_id.tolist() == test.native_group_id.tolist() and pool.block_id.tolist() == test.block_id.tolist()
        saved_probability = pool[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float32)
        assert np.array_equal(saved_probability.argmax(axis=1), pool.predicted_class.to_numpy())
        current = pool.copy()
        current['true_class'] = y
        labeled.append(current)
        methods = {'POOLED5': pool}
        for city in SOURCES:
            methods['SINGLE_' + city] = source.loc[(source.seed == seed) & (source.source_city == city)]
        methods['ENSEMBLE5'] = ensemble.loc[ensemble.seed == seed]
        methods['LOCAL_REFERENCE'] = local.loc[local.seed == seed]
        for name, rows in methods.items():
            assert rows.sample_id.tolist() == ids
            assert np.array_equal(rows[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy().argmax(axis=1), rows.predicted_class.to_numpy())
            if name != 'POOLED5':
                assert np.array_equal(rows.true_class.to_numpy(), y)
        for weighting, weight in [('point_weight', None), ('native_equal_weight', w)]:
            values = {name: metrics(y, rows.predicted_class.to_numpy(), weight) for name, rows in methods.items()}
            if metric_names is None:
                metric_names = [k for k in values['POOLED5'] if not k.startswith('cm_')]
            means = {k: float(np.mean([values['SINGLE_' + city][k] for city in SOURCES])) for k in metric_names}
            values['MEAN_SINGLE_METRICS'] = means
            for name, m in values.items():
                row = {'method': name, 'seed': seed, 'weighting': weighting, 'test_samples': len(ids), **m}
                all_rows.append(row)
                if name == 'POOLED5':
                    pooled_rows.append(row)
                else:
                    old = previous.loc[(previous.method == name) & (previous.seed == seed) & (previous.weighting == weighting)]
                    assert len(old) == 1 and all((abs(m[k] - float(old.iloc[0][k])) < 1e-12 for k in metric_names))
                    if name.startswith('SINGLE_'):
                        canonical = single_metrics.loc[(single_metrics.source_city == name[7:]) & (single_metrics.seed == seed) & (single_metrics.weighting == weighting)]
                    elif name == 'LOCAL_REFERENCE':
                        canonical = local_metrics.loc[(local_metrics.seed == seed) & (local_metrics.weighting == weighting)]
                    elif name == 'ENSEMBLE5':
                        canonical = ensemble_metrics.loc[(ensemble_metrics.seed == seed) & (ensemble_metrics.weighting == weighting)]
                    else:
                        canonical = None
                    if canonical is not None:
                        assert len(canonical) == 1 and all((abs(m[k] - float(canonical.iloc[0][k])) < 1e-12 for k in m))
                if name != 'MEAN_SINGLE_METRICS':
                    fn = m['cm_20'] + m['cm_21']
                    support = fn + m['cm_22']
                    misses.append({'method': name, 'seed': seed, 'weighting': weighting, 'true_expansion_support': support, 'false_negative_to_class0': m['cm_20'], 'false_negative_to_class1': m['cm_21'], 'false_negatives': fn, 'false_negative_rate': fn / support, 'expansion_precision': m['class2_precision'], 'expansion_recall': m['class2_recall'], 'expansion_f1': m['expansion_f1']})
            for comparator in sorted((k for k in values if k != 'POOLED5')):
                row = {'seed': seed, 'weighting': weighting, 'comparator': comparator, 'test_samples': len(ids)}
                for m in metric_names:
                    row['pooled_' + m] = values['POOLED5'][m]
                    row['comparator_' + m] = values[comparator][m]
                    row['delta_' + m] = values['POOLED5'][m] - values[comparator][m]
                paired.append(row)
    assert len(all_rows) == 90 and len(paired) == 80 and (len(pooled_rows) == 10)
    summaries = []
    for weighting in ['point_weight', 'native_equal_weight']:
        for method in ['POOLED5', 'ENSEMBLE5', 'MEAN_SINGLE_METRICS'] + ['SINGLE_' + c for c in SOURCES] + ['LOCAL_REFERENCE']:
            subset = [r for r in all_rows if r['method'] == method and r['weighting'] == weighting]
            assert len(subset) == 5
            row = {'method': method, 'weighting': weighting, 'n_seeds': 5}
            for m in metric_names:
                a = np.array([r[m] for r in subset])
                row[m + '_mean'] = float(a.mean())
                row[m + '_std'] = float(a.std(ddof=1))
            summaries.append(row)
    sens = []
    for seed in SEEDS:
        a = next((r for r in pooled_rows if r['seed'] == seed and r['weighting'] == 'point_weight'))
        b = next((r for r in pooled_rows if r['seed'] == seed and r['weighting'] == 'native_equal_weight'))
        row = {'seed': seed}
        for m in metric_names:
            row[m + '_signed_change'] = b[m] - a[m]
            row[m + '_absolute_change'] = abs(b[m] - a[m])
        sens.append(row)
    pair_summary = []
    for weighting in ['point_weight', 'native_equal_weight']:
        for comp in sorted({r['comparator'] for r in paired}):
            part = [r for r in paired if r['weighting'] == weighting and r['comparator'] == comp]
            row = {'comparator': comp, 'weighting': weighting, 'n_seeds': 5}
            for m in metric_names:
                a = np.array([r['delta_' + m] for r in part])
                row['delta_' + m + '_mean'] = float(a.mean())
                row['delta_' + m + '_std'] = float(a.std(ddof=1))
                row['positive_' + m + '_seeds'] = int((a > 0).sum())
                row['negative_' + m + '_seeds'] = int((a < 0).sum())
                row['zero_' + m + '_seeds'] = int((a == 0).sum())
            pair_summary.append(row)
    csv('POOLED5_ALL_SEED_METRICS.csv', pooled_rows)
    csv('ALL_METHOD_SAME_TEST_COMPARISON.csv', all_rows)
    csv('METHOD_FIVE_SEED_SUMMARY.csv', summaries)
    csv('POOLED5_PAIRED_COMPARISONS.csv', paired)
    csv('POOLED5_PAIRED_COMPARISON_SUMMARY.csv', pair_summary)
    csv('POOLED5_NATIVE_EQUAL_SENSITIVITY.csv', sens)
    csv('EXPANSION_MISS_DIAGNOSTICS.csv', misses)
    pd.concat(labeled, ignore_index=True).to_parquet(OUT / 'POOLED5_LABELED_EVALUATION_RECORDS.parquet', index=False, compression='zstd')
    assert all((sha(p) == h for p, h in frozen['files'].items()))
    protected = load(OUT / 'PROTECTED_INPUTS_BEFORE.json')
    changes = [p for p, h in protected.items() if not Path(p).is_file() or sha(p).lower() != h.lower()]
    assert not changes, changes
    primary = [r for r in summaries if r['weighting'] == 'point_weight']
    pool = next((r for r in primary if r['method'] == 'POOLED5'))
    ensemble = next((r for r in primary if r['method'] == 'ENSEMBLE5'))
    native = next((r for r in summaries if r['method'] == 'POOLED5' and r['weighting'] == 'native_equal_weight'))

    def paired_summary(comp, weighting='point_weight'):
        return next((r for r in pair_summary if r['comparator'] == comp and r['weighting'] == weighting))
    core = [paired_summary(c) for c in ['ENSEMBLE5', 'MEAN_SINGLE_METRICS']]
    max_sens = {m: max((r[m + '_absolute_change'] for r in sens)) for m in metric_names}
    audit = {'status': 'JOHANNESBURG_POOLED5_COMPARISON_COMPLETE', 'evaluated_at': started, 'finished_at': now(), 'predictions_frozen_at': frozen['frozen_at'], 'predictions_saved_before_metrics': True, 'source_model_provenance': contract['model_provenance'], 'model_prediction_calls': 5, 'model_fit_calls': 0, 'test_prediction_rows': 13216, 'seed_keys': 5, 'comparison_methods': 9, 'main_and_sensitive_metric_rows': 90, 'old_metric_mismatches': 0, 'protected_files_rechecked': len(protected), 'protected_file_changes': changes, 'R4_recalculation_or_calibration': 0, 'resampling_or_dedup_training': 0, 'old_result_changes': 0, 'manuscript_changes': 0, 'primary_pooled5': pool, 'native_equal_pooled5': native, 'core_comparisons': core, 'max_abs_native_sensitivity': max_sens, 'original_weight_bytes_recovered': False, 'original_complete_blind_timeline_claimed': False, 'inference_or_method_selection_based_on_target_performance': False}
    save('FINAL_POOLED5_COMPARISON_AUDIT.json', audit)
    DOC.mkdir(parents=True, exist_ok=True)
    method_table = '\n'.join(('| ' + r['method'] + ' | ' + ' | '.join((f"{r[m + '_mean']:.6f} ± {r[m + '_std']:.6f}" for m in ['macro_f1', 'expansion_f1', 'accuracy', 'class2_precision', 'class2_recall'])) + ' |' for r in primary))
    deltas = '\n'.join((f"| {r['comparator']} | {r['delta_macro_f1_mean']:+.6f} | {r['positive_macro_f1_seeds']}/5 | {r['delta_expansion_f1_mean']:+.6f} | {r['positive_expansion_f1_seeds']}/5 | {r['delta_class2_recall_mean']:+.6f} |" for r in core))
    per_seed = []
    for seed in SEEDS:
        m = next((r for r in pooled_rows if r['seed'] == seed and r['weighting'] == 'point_weight'))
        fn = m['cm_20'] + m['cm_21']
        support = fn + m['cm_22']
        per_seed.append(f"| {seed} | {m['test_samples']} | {m['macro_f1']:.6f} | {m['expansion_f1']:.6f} | {m['class2_precision']:.6f} | {m['class2_recall']:.6f} | {fn}/{support} |")
    native_deltas = '\n'.join((f"- 对{c}：ΔMacro={paired_summary(c, 'native_equal_weight')['delta_macro_f1_mean']:+.6f}，ΔExpansion={paired_summary(c, 'native_equal_weight')['delta_expansion_f1_mean']:+.6f}；分别{paired_summary(c, 'native_equal_weight')['positive_macro_f1_seeds']}/5、{paired_summary(c, 'native_equal_weight')['positive_expansion_f1_seeds']}/5 seed正向。" for c in ['ENSEMBLE5', 'MEAN_SINGLE_METRICS']))
    negative_table = '\n'.join((f"| {r['comparator']} | {r['delta_macro_f1_mean']:+.6f} | {r['negative_macro_f1_seeds']}/5 | {r['delta_expansion_f1_mean']:+.6f} | {r['negative_expansion_f1_seeds']}/5 |" for r in pair_summary if r['weighting'] == 'point_weight'))
    report = f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{frozen['frozen_at']}\n{started}\n{method_table}\n{deltas}\n{chr(10).join(per_seed)}\n{pool['class2_precision_mean']:.6f}\n{pool['class2_recall_mean']:.6f}\n{ensemble['class2_precision_mean']:.6f}\n{ensemble['class2_recall_mean']:.6f}\n{pool['class2_recall_mean'] - ensemble['class2_recall_mean']:+.6f}\n{pool['class2_precision_mean'] - ensemble['class2_precision_mean']:+.6f}\n{1 - pool['class2_recall_mean']:.6f}\n{1 - ensemble['class2_recall_mean']:.6f}\n{negative_table}\n{native['macro_f1_mean']:.6f}\n{native['expansion_f1_mean']:.6f}\n{max_sens['macro_f1']:.9f}\n{max_sens['expansion_f1']:.9f}\n{native_deltas}\n{len(protected)}\n"
    with (DOC / 'JOHANNESBURG_POOLED5_SCIENTIFIC_REPORT_ZH.md').open('x', encoding='utf-8') as f:
        f.write(report)
    files = [p for folder in [OUT, DOC] for p in folder.rglob('*') if p.is_file()]
    save('FINAL_PACKAGE_SHA256.json', {str(p): sha(p) for p in files})
    print(json.dumps({'audit': audit, 'report': str(DOC / 'JOHANNESBURG_POOLED5_SCIENTIFIC_REPORT_ZH.md')}, ensure_ascii=True), flush=True)
if __name__ == '__main__':
    main()
