# Project research code; see LICENSE and provenance/source_map.csv.
"""PHASES 3/4: paired gaps and validation of already immutable R4 predictions."""
import os
from common import *
from scipy.stats import spearmanr, pearsonr

def main():
    risk_manifest = verify_risk()
    metrics = original_metrics()
    contract = load(OUT / 'APPROVED_EXECUTION_CONTRACT.json')
    risk_rows = csv_read(OUT / 'risk/R4_DIRECTION_PREDICTIONS_FROZEN.csv')
    assert len(risk_rows) == 5
    old_source_metrics = csv_read(INFER / 'ALL_SOURCE_SEED_METRICS.csv')
    source_predictions = pq.read_table(INFER / 'ALL_SAMPLE_PREDICTIONS.parquet').to_pydict()
    source_keys = {}
    for i, (city, seed) in enumerate(zip(source_predictions['source_city'], source_predictions['seed'])):
        source_keys.setdefault((city, seed), []).append(i)
    local_metrics = []
    gap_rows = []
    delta_rows = []
    receipts = []
    pred_tables = []
    local_cache = {}
    metric_names = None
    for seed in SEEDS:
        folder = OUT / 'models' / f'seed{seed}'
        done = load(folder / 'MODEL_AND_RELOAD_COMPLETE.json')
        assert done['status'] == 'PASS'
        assert all((sha(Path(p)) == h for p, h in done['artifact_sha256'].items()))
        receipt = load(folder / 'FIT_RECEIPT.json')
        receipts.append(receipt)
        assert risk_manifest['frozen_at_utc'] < receipt['started_at_utc']
        reload = load(folder / 'RELOAD_AUDIT.json')
        assert reload['probability_bitwise_identical']
        cfg, meta, ids, x, y, w, ix, task = data(seed)
        test = ix['test']
        tab = pq.read_table(folder / 'TEST_PREDICTIONS.parquet')
        pred_tables.append(tab)
        p = tab.to_pydict()
        assert p['sample_id'] == [ids[i] for i in test] and p['true_class'] == y[test].tolist()
        probs = np.column_stack([np.array(p[f'prob_class{k}'], np.float32) for k in range(3)])
        yp = probs.argmax(axis=1)
        assert yp.tolist() == p['predicted_class']
        for mode, weight in [('point_weight', None), ('native_equal_weight', w[test])]:
            values = metrics(y[test], yp, weight)
            local_cache[seed, mode] = values
            if metric_names is None:
                metric_names = [k for k in values if not k.startswith('cm_')]
            local_metrics.append({'seed': seed, 'weighting': mode, 'test_samples': len(test), 'best_iteration': receipt['best_iteration'], 'best_rounds': receipt['best_rounds'], 'num_boosted_rounds': receipt['num_boosted_rounds'], 'fit_seconds': receipt['fit_seconds'], **values})
        for source in SOURCES:
            selected = source_keys[source, seed]
            assert [source_predictions['sample_id'][i] for i in selected] == p['sample_id']
            assert [source_predictions['true_class'][i] for i in selected] == p['true_class']
            sy = np.array([source_predictions['predicted_class'][i] for i in selected], np.int64)
            for mode, weight in [('point_weight', None), ('native_equal_weight', w[test])]:
                values = metrics(y[test], sy, weight)
                frozen = next((r for r in old_source_metrics if r['source_city'] == source and int(r['seed']) == seed and (r['weighting'] == mode)))
                assert all((abs(values[k] - float(frozen[k])) < 1e-12 for k in values)), 'Existing source metric mismatch'
                ref = local_cache[seed, mode]
                row = {'source_city': source, 'seed': seed, 'weighting': mode, 'test_samples': len(test), 'test_ordered_id_sha256': idsha(p['sample_id']), 'G_macro': ref['macro_f1'] - values['macro_f1'], 'G_expansion': ref['expansion_f1'] - values['expansion_f1'], 'paired_test_id_and_true_class_match': True}
                row.update({'source_' + k: v for k, v in values.items()})
                row.update({'local_' + k: v for k, v in ref.items()})
                gap_rows.append(row)
    assert len(local_metrics) == 10 and len(gap_rows) == 50 and (len(receipts) == 5)
    for source in SOURCES:
        for seed in SEEDS:
            a = next((r for r in gap_rows if r['source_city'] == source and r['seed'] == seed and (r['weighting'] == 'point_weight')))
            b = next((r for r in gap_rows if r['source_city'] == source and r['seed'] == seed and (r['weighting'] == 'native_equal_weight')))
            delta_rows.append({'source_city': source, 'seed': seed, 'G_macro_point': a['G_macro'], 'G_macro_native_equal': b['G_macro'], 'G_macro_signed_change': b['G_macro'] - a['G_macro'], 'G_macro_absolute_change': abs(b['G_macro'] - a['G_macro']), 'G_expansion_point': a['G_expansion'], 'G_expansion_native_equal': b['G_expansion'], 'G_expansion_signed_change': b['G_expansion'] - a['G_expansion'], 'G_expansion_absolute_change': abs(b['G_expansion'] - a['G_expansion'])})
    summaries = []
    for source in SOURCES:
        for mode in ['point_weight', 'native_equal_weight']:
            rows = [r for r in gap_rows if r['source_city'] == source and r['weighting'] == mode]
            result = {'source_city': source, 'weighting': mode, 'n_seeds': 5}
            for name in ['G_macro', 'G_expansion'] + ['source_' + m for m in metric_names] + ['local_' + m for m in metric_names]:
                values = np.array([r[name] for r in rows])
                result[name + '_mean'] = float(values.mean())
                result[name + '_std'] = float(values.std(ddof=1))
            summaries.append(result)
    risk_comparisons = []
    for frozen in risk_rows:
        source = frozen['source_city']
        row = next((r for r in summaries if r['source_city'] == source and r['weighting'] == 'point_weight'))
        predicted = float(frozen['R4_predicted_macro_gap'])
        actual = row['G_macro_mean']
        err = predicted - actual
        risk_comparisons.append({'source_city': source, 'mean_entropy_frozen': float(frozen['mean_entropy']), 'R4_predicted_macro_gap_frozen': predicted, 'actual_mean_G_macro': actual, 'prediction_minus_actual_error': err, 'absolute_error': abs(err), 'actual_high_risk_ge_0_05': actual >= 0.05, 'predicted_high_risk_ge_0_05': predicted >= 0.05})
    actual = np.array([r['actual_mean_G_macro'] for r in risk_comparisons])
    pred = np.array([r['R4_predicted_macro_gap_frozen'] for r in risk_comparisons])
    rho = float(spearmanr(actual, pred).statistic) if len(np.unique(actual)) > 1 and len(np.unique(pred)) > 1 else None
    pearson = float(pearsonr(actual, pred).statistic) if len(np.unique(actual)) > 1 and len(np.unique(pred)) > 1 else None
    ah = actual >= 0.05
    ph = pred >= 0.05
    auc = float(skm.roc_auc_score(ah, pred)) if len(np.unique(ah)) == 2 else None
    validation = {'risk_model': 'Frozen R4 only', 'n_source_directions': 5, 'n_independent_target_cities': 1, 'MAE': float(np.mean(np.abs(pred - actual))), 'RMSE': float(np.sqrt(np.mean((pred - actual) ** 2))), 'mean_signed_error_prediction_minus_actual': float(np.mean(pred - actual)), 'descriptive_spearman_rho': rho, 'descriptive_pearson_r': pearson, 'p_values_not_reported': True, 'high_risk_threshold_unchanged': 0.05, 'actual_high_risk_directions': int(ah.sum()), 'predicted_high_risk_directions': int(ph.sum()), 'false_negative_directions': int(np.sum(ah & ~ph)), 'false_positive_directions': int(np.sum(~ah & ph)), 'AUROC': auc, 'AUROC_scope': 'NA if actual directions contain one class; five correlated directions otherwise descriptive only', 'R1_PCD_run': False, 'risk_refits': 0, 'Expansion_F1_risk_model_used': False}
    csv_save(OUT / 'LOCAL_REFERENCE_METRICS.csv', local_metrics)
    csv_save(OUT / 'PAIRED_GAPS_ALL_50_WEIGHTING_ROWS.csv', gap_rows)
    csv_save(OUT / 'PAIRED_GAPS_PRIMARY_25.csv', [r for r in gap_rows if r['weighting'] == 'point_weight'])
    csv_save(OUT / 'PAIRED_GAPS_NATIVE_EQUAL_25.csv', [r for r in gap_rows if r['weighting'] == 'native_equal_weight'])
    csv_save(OUT / 'GAP_SENSITIVITY_CHANGES_25.csv', delta_rows)
    csv_save(OUT / 'SOURCE_FIVE_SEED_PERFORMANCE_AND_GAP_SUMMARY.csv', summaries)
    csv_save(OUT / 'R4_FROZEN_PREDICTION_VS_ACTUAL_5.csv', risk_comparisons)
    save(OUT / 'R4_VALIDATION_STATISTICS.json', validation)
    pq.write_table(pa.concat_tables(pred_tables), OUT / 'ALL_LOCAL_TEST_PREDICTIONS.parquet', compression='zstd')
    assert sum((t.num_rows for t in pred_tables)) == 13216
    for seed in SEEDS:
        p = pq.read_table(OUT / 'models' / f'seed{seed}' / 'TEST_PREDICTIONS.parquet').to_pydict()
        truth = np.array(p['true_class'])
        yp = np.column_stack([p[f'prob_class{k}'] for k in range(3)]).argmax(axis=1)
        for mode, weight in [('point_weight', None), ('native_equal_weight', np.array(p['native_equal_weight']))]:
            values = metrics(truth, yp, weight)
            ref = local_cache[seed, mode]
            assert all((abs(values[k] - ref[k]) < 1e-12 for k in values))
    verify_risk()
    assert all((sha(Path(p)) == v for p, v in contract['protected_input_sha256'].items()))
    events = [json.loads(s) for s in (OUT / 'EXECUTION_EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
    fit_events = [e for e in events if e['event'] == 'REFERENCE_FIT_STARTED']
    assert len(fit_events) == 5 and sorted((e['seed'] for e in fit_events)) == SEEDS
    assert all((r['fit_calls'] == 1 for r in receipts))
    status = 'JOHANNESBURG_R4_AND_TARGET_REFERENCE_GAP_COMPLETE'
    audit = {'status': status, 'finished_at_utc': now(), 'local_fits': 5, 'source_fits': 0, 'R1_PCD_runs': 0, 'R4_refits': 0, 'R4_readonly_frozen_hash_checks': 'PASS', 'all_R4_frozen_before_first_fit': True, 'local_test_predictions': 13216, 'primary_gap_keys': 25, 'native_equal_gap_keys': 25, 'negative_primary_macro_gaps': sum((r['G_macro'] < 0 for r in gap_rows if r['weighting'] == 'point_weight')), 'negative_primary_expansion_gaps': sum((r['G_expansion'] < 0 for r in gap_rows if r['weighting'] == 'point_weight')), 'all_5_independent_process_reload_checks': 'PASS', 'all_25_source_metrics_unchanged': 'PASS', 'all_primary_and_sensitive_metrics_saved_prediction_recheck': 'PASS', 'protected_input_or_source_model_hash_changes': 0, 'resampling': 0, 'manuscript_changes': 0, 'GEE_queries': 0, 'github_push': 0, 'journal_submission': 0, 'original_R4_and_CDHZ_history_changed': False, 'chronology_limit': 'New risks frozen before target reference/gap, but source test outcomes had already been observed', 'risk_validation': validation, 'fit_receipts': receipts}
    save(OUT / 'FINAL_EXPERIMENT_AUDIT.json', audit)
    local_point = [r for r in local_metrics if r['weighting'] == 'point_weight']
    source_point = [r for r in summaries if r['weighting'] == 'point_weight']
    local_table = '\n'.join((f"| {r['seed']} | {r['best_iteration']} | {r['num_boosted_rounds']} | {r['macro_f1']:.6f} | {r['expansion_f1']:.6f} | {r['accuracy']:.6f} | PASS |" for r in local_point))
    summary_table = '\n'.join(('| ' + r['source_city'] + ' | ' + ' | '.join((f"{r[m + '_mean']:.6f} ± {r[m + '_std']:.6f}" for m in ['G_macro', 'G_expansion'])) + ' |' for r in source_point))
    complete_table = '\n'.join((f"| {r['source_city']} | {r['seed']} | {r['G_macro_point']:.6f} | {r['G_expansion_point']:.6f} | {r['G_macro_native_equal']:.6f} | {r['G_expansion_native_equal']:.6f} |" for r in delta_rows))
    risk_table = '\n'.join((f"| {r['source_city']} | {r['mean_entropy_frozen']:.6f} | {r['R4_predicted_macro_gap_frozen']:.6f} | {r['actual_mean_G_macro']:.6f} | {r['prediction_minus_actual_error']:+.6f} | {r['absolute_error']:.6f} |" for r in risk_comparisons))
    max_macro = max((r['G_macro_absolute_change'] for r in delta_rows))
    max_exp = max((r['G_expansion_absolute_change'] for r in delta_rows))
    local_mean = float(np.mean([r['macro_f1'] for r in local_point]))
    local_std = float(np.std([r['macro_f1'] for r in local_point], ddof=1))
    under = int(np.sum(pred < actual))
    report = f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{status}\n{local_table}\n{local_mean:.6f}\n{local_std:.6f}\n{audit['negative_primary_macro_gaps']}\n{audit['negative_primary_expansion_gaps']}\n{summary_table}\n{complete_table}\n{max_macro:.9f}\n{max_macro * 100:.6f}\n{max_exp:.9f}\n{max_exp * 100:.6f}\n{risk_table}\n{validation['MAE']:.6f}\n{validation['RMSE']:.6f}\n{rho}\n{pearson}\n{int(ah.sum())}\n{int(ph.sum())}\n{validation['false_negative_directions']}\n{validation['false_positive_directions']}\n{('NA（真实风险标签只有一类）' if auc is None else str(auc))}\n{under}\n"
    text(DOC / 'JOHANNESBURG_REFERENCE_GAP_R4_REPORT_ZH.md', report)
    event('ALL_AUTHORIZED_EXPERIMENTS_COMPLETE', local_fits=5, paired_gaps=25, risk_directions=5, MAE=validation['MAE'], RMSE=validation['RMSE'])
    save(OUT / 'RESULTS_SHA256.json', {str(p): sha(p) for p in sorted(list(OUT.rglob('*')) + list(DOC.iterdir())) if p.is_file()})
    print(json.dumps({'status': status, 'local_point_metrics': local_point, 'source_gap_summary': source_point, 'risk_validation': validation, 'maximum_gap_sensitivity_changes': {'macro': max_macro, 'expansion': max_exp}}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
