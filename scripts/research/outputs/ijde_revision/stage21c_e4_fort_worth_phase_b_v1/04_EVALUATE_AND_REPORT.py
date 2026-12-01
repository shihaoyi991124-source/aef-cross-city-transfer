# Project research code; see LICENSE and provenance/source_map.csv.
"""Evaluate frozen PhaseA predictions plus five saved local references; no fits."""
import os
from common import *

def descriptive_rho(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return None
    return float(np.corrcoef(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())[0, 1])

def risk_statistics(actual, pred):
    actual = np.asarray(actual, float)
    pred = np.asarray(pred, float)
    e = pred - actual
    truth = actual >= 0.05
    positive = pred >= 0.05
    return {'n_shared_target_directions': len(actual), 'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt(np.mean(e ** 2))), 'Spearman_rho': descriptive_rho(actual, pred), 'Pearson_r': float(np.corrcoef(actual, pred)[0, 1]) if np.unique(actual).size > 1 and np.unique(pred).size > 1 else None, 'mean_signed_error_pred_minus_actual': float(e.mean()), 'actual_high_risk_directions': int(truth.sum()), 'predicted_high_risk_directions': int(positive.sum()), 'high_risk_threshold': 0.05, 'high_risk_accuracy': float((truth == positive).mean()), 'TP': int((truth & positive).sum()), 'FN': int((truth & ~positive).sum()), 'FP': int((~truth & positive).sum()), 'TN': int((~truth & ~positive).sum()), 'AUROC': float(skm.roc_auc_score(truth.astype(int), pred)) if np.unique(truth).size == 2 else None, 'AUROC_limit': 'NA if actual high-risk indicator has one class; five directions share one target, no city-IID significance inference'}

def main():
    assert load(OUT / 'REFERENCE_TRAINING_COMPLETE.json')['status'] == 'PASS'
    protected_count = verify_originals()
    cfg, ids, x, y, meta, ix, blocks = data()
    contract = load(OUT / 'PHASE_B_EXECUTION_CONTRACT.json')
    for p, h in contract['code_sha256'].items():
        assert sha(p) == h, p
    phase_a = pd.read_parquet(A / 'FTW_PHASE_A_ALL_SAMPLE_PREDICTIONS.parquet')
    assert not {'class', 'label', 'true_class'}.intersection(phase_a.columns)
    local = pd.read_parquet(OUT / 'ALL_LOCAL_REFERENCE_TEST_PREDICTIONS.parquet')
    model_metrics = metric_helper()
    rows = []
    gaps = []
    paired = []
    misses = []
    joined = []
    for seed in SEEDS:
        test = ix[seed]['test']
        test_ids = [ids[i] for i in test]
        truth = y[test]
        w = meta.iloc[test].native_equal_weight.to_numpy()
        frozen = phase_a.loc[phase_a.seed == seed]
        new = local.loc[local.seed == seed]
        methods = {f'SINGLE_{s}': frozen.loc[frozen.source_city_or_model == s] for s in SOURCES}
        methods.update({'POOLED5': frozen.loc[frozen.source_city_or_model == 'POOLED5'], 'ENSEMBLE5': frozen.loc[frozen.source_city_or_model == 'ENSEMBLE5'], 'LOCAL_REFERENCE': new})
        for name, part in methods.items():
            assert part.sample_id.tolist() == test_ids and np.array_equal(part.native_equal_weight.to_numpy(), w)
            probs = part[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy()
            assert np.array_equal(probs.argmax(axis=1), part.predicted_class.to_numpy())
            cp = part.copy()
            cp['true_class'] = truth
            cp['method'] = name
            cp['prediction_origin'] = 'NEW_TARGET_REFERENCE' if name == 'LOCAL_REFERENCE' else 'UNCHANGED_PHASE_A_FROZEN'
            joined.append(cp)
        for weighting, weights in [('point_weight', None), ('native_equal_weight', w)]:
            values = {name: model_metrics(truth, part.predicted_class.to_numpy(), weights) for name, part in methods.items()}
            metrics = [k for k in values['LOCAL_REFERENCE'] if not k.startswith('cm_')]
            values['MEAN_SINGLE_METRICS'] = {m: float(np.mean([values[f'SINGLE_{s}'][m] for s in SOURCES])) for m in metrics}
            for name, m in values.items():
                rows.append({'method': name, 'seed': seed, 'weighting': weighting, 'test_samples': len(test), **m})
                if name != 'MEAN_SINGLE_METRICS':
                    fn = m['cm_20'] + m['cm_21']
                    support = fn + m['cm_22']
                    misses.append({'method': name, 'seed': seed, 'weighting': weighting, 'expansion_support': support, 'FN': fn, 'FN_to_class0': m['cm_20'], 'FN_to_class1': m['cm_21'], 'false_negative_rate': fn / support if support else None, 'expansion_precision': m['class2_precision'], 'expansion_recall': m['class2_recall']})
            for s in SOURCES:
                v = values[f'SINGLE_{s}']
                ref = values['LOCAL_REFERENCE']
                gaps.append({'source_city': s, 'target_city': 'FortWorth', 'seed': seed, 'weighting': weighting, 'test_samples': len(test), 'local_macro_f1': ref['macro_f1'], 'source_macro_f1': v['macro_f1'], 'G_macro': ref['macro_f1'] - v['macro_f1'], 'local_expansion_f1': ref['expansion_f1'], 'source_expansion_f1': v['expansion_f1'], 'G_expansion': ref['expansion_f1'] - v['expansion_f1']})
            for comparator in values:
                if comparator == 'POOLED5':
                    continue
                r = {'seed': seed, 'weighting': weighting, 'comparator': comparator}
                for m in metrics:
                    r['delta_' + m] = values['POOLED5'][m] - values[comparator][m]
                paired.append(r)
    assert len(rows) == 90 and len(gaps) == 50 and (len(paired) == 80)
    csvout('CLASSIFICATION_METRICS_ALL_SEEDS.csv', rows)
    csvout('FTW_PAIRED_TRANSFER_GAPS.csv', gaps)
    csvout('POOLED5_PAIRED_COMPARISONS.csv', paired)
    csvout('EXPANSION_MISS_DIAGNOSTICS.csv', misses)
    combined = pd.concat(joined, ignore_index=True)
    assert len(combined) == 97440
    combined.to_parquet(OUT / 'ALL_METHOD_PREDICTIONS_WITH_LABELS.parquet', index=False, compression='zstd')
    frame = pd.DataFrame(rows)
    gapdf = pd.DataFrame(gaps)
    pairdf = pd.DataFrame(paired)
    summaries = []
    direction = []
    pair_summary = []
    for (weighting, method), g in frame.groupby(['weighting', 'method'], sort=False):
        assert len(g) == 5
        r = {'method': method, 'weighting': weighting, 'n_seeds': 5}
        for m in metrics:
            r[m + '_mean'] = float(g[m].mean())
            r[m + '_std'] = float(g[m].std(ddof=1))
        summaries.append(r)
    for (weighting, source), g in gapdf.groupby(['weighting', 'source_city'], sort=False):
        r = {'source_city': source, 'target_city': 'FortWorth', 'weighting': weighting, 'n_seeds': 5}
        for m in ['local_macro_f1', 'source_macro_f1', 'G_macro', 'local_expansion_f1', 'source_expansion_f1', 'G_expansion']:
            r[m + '_mean'] = float(g[m].mean())
            r[m + '_std'] = float(g[m].std(ddof=1))
        r['negative_macro_gap_seeds'] = int((g.G_macro < 0).sum())
        r['negative_expansion_gap_seeds'] = int((g.G_expansion < 0).sum())
        direction.append(r)
    for (weighting, comparator), g in pairdf.groupby(['weighting', 'comparator'], sort=False):
        r = {'weighting': weighting, 'comparator': comparator, 'n_seeds': 5}
        for m in metrics:
            s = g['delta_' + m]
            r['delta_' + m + '_mean'] = float(s.mean())
            r['delta_' + m + '_std'] = float(s.std(ddof=1))
            r['positive_' + m + '_seeds'] = int((s > 0).sum())
            r['negative_' + m + '_seeds'] = int((s < 0).sum())
        pair_summary.append(r)
    csvout('METHOD_FIVE_SEED_SUMMARY.csv', summaries)
    csvout('SOURCE_DIRECTION_PERFORMANCE_AND_GAPS.csv', direction)
    csvout('POOLED5_PAIRED_COMPARISON_SUMMARY.csv', pair_summary)
    frozen_risk = pd.read_csv(A / 'FTW_PHASE_A_FROZEN_DIRECTION_RISK.csv', float_precision='round_trip').set_index('source_city')
    risk_rows = []
    risk_stats = []
    for weighting in ['point_weight', 'native_equal_weight']:
        ds = [next((r for r in direction if r['source_city'] == s and r['weighting'] == weighting)) for s in SOURCES]
        actual = np.array([r['G_macro_mean'] for r in ds])
        for model in ['R1', 'R4']:
            pred = np.array([float(frozen_risk.loc[s, model + '_predicted_macro_gap']) for s in SOURCES])
            stat = {'risk_model': model, 'weighting': weighting, **risk_statistics(actual, pred)}
            risk_stats.append(stat)
            for source, p, a in zip(SOURCES, pred, actual):
                risk_rows.append({'source_city': source, 'weighting': weighting, 'risk_model': model, 'frozen_predicted_macro_gap': p, 'actual_mean_macro_gap': a, 'signed_error_pred_minus_actual': p - a, 'absolute_error': abs(p - a), 'squared_error': (p - a) ** 2, 'actual_high_risk': bool(a >= 0.05), 'predicted_high_risk': bool(p >= 0.05)})
    csvout('FROZEN_RISK_PREDICTION_VS_ACTUAL.csv', risk_rows)
    save(OUT / 'R1_R4_VALIDATION_STATISTICS.json', risk_stats)
    sensitivity = []
    for method in frame.method.unique():
        for seed in SEEDS:
            p = frame.loc[(frame.method == method) & (frame.seed == seed) & (frame.weighting == 'point_weight')].iloc[0]
            n = frame.loc[(frame.method == method) & (frame.seed == seed) & (frame.weighting == 'native_equal_weight')].iloc[0]
            r = {'method': method, 'seed': seed}
            for m in metrics:
                r[m + '_signed_change'] = float(n[m] - p[m])
                r[m + '_absolute_change'] = abs(float(n[m] - p[m]))
            sensitivity.append(r)
    csvout('NATIVE_EQUAL_SENSITIVITY_ALL_METHODS.csv', sensitivity)
    gs = []
    for source in SOURCES:
        for seed in SEEDS:
            p = gapdf.loc[(gapdf.source_city == source) & (gapdf.seed == seed) & (gapdf.weighting == 'point_weight')].iloc[0]
            n = gapdf.loc[(gapdf.source_city == source) & (gapdf.seed == seed) & (gapdf.weighting == 'native_equal_weight')].iloc[0]
            gs.append({'source_city': source, 'seed': seed, 'G_macro_change': float(n.G_macro - p.G_macro), 'G_expansion_change': float(n.G_expansion - p.G_expansion)})
    csvout('NATIVE_EQUAL_GAP_SENSITIVITY.csv', gs)
    readback = pd.read_parquet(OUT / 'ALL_METHOD_PREDICTIONS_WITH_LABELS.parquet')
    for seed in SEEDS:
        for method in readback.method.unique():
            g = readback.loc[(readback.seed == seed) & (readback.method == method)]
            for weighting, weights in [('point_weight', None), ('native_equal_weight', g.native_equal_weight.to_numpy())]:
                calculated = model_metrics(g.true_class.to_numpy(), g.predicted_class.to_numpy(), weights)
                r = next((r for r in rows if r['method'] == method and r['seed'] == seed and (r['weighting'] == weighting)))
                assert all((abs(calculated[k] - r[k]) < 1e-12 for k in calculated))
    jhroot = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_pooled5_comparison_v1'
    jh = pd.read_csv(jhroot / 'METHOD_FIVE_SEED_SUMMARY.csv', float_precision='round_trip')
    comparison = []
    for r in summaries:
        old = jh.loc[(jh.method == r['method']) & (jh.weighting == r['weighting'])]
        assert len(old) == 1
        old = old.iloc[0]
        q = {'method': r['method'], 'weighting': r['weighting']}
        for m in ['macro_f1', 'expansion_f1', 'accuracy', 'class2_recall']:
            q['FortWorth_' + m] = r[m + '_mean']
            q['Johannesburg_' + m] = float(old[m + '_mean'])
            q['FTW_minus_JH_' + m] = r[m + '_mean'] - float(old[m + '_mean'])
        comparison.append(q)
    csvout('FORT_WORTH_VS_JOHANNESBURG_DESCRIPTIVE.csv', comparison)
    jhrisk_path = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1/R4_VALIDATION_STATISTICS.json'
    jhrisk = load(jhrisk_path)
    save(OUT / 'JOHANNESBURG_FROZEN_R4_COMPARISON_SOURCE.json', {'path': str(jhrisk_path), 'sha256': sha(jhrisk_path), 'contents': jhrisk, 'R1_Johannesburg': 'NOT_COMPUTED_IN_THAT_AUTHORIZED_EXPERIMENT; no new calculation here'})
    model_index = []
    for seed in SEEDS:
        folder = OUT / 'models' / f'seed{seed}'
        rec = load(folder / 'FIT_RECEIPT.json')
        reload = load(folder / 'RELOAD_AUDIT.json')
        assert sha(folder / 'model.ubj') == rec['model_sha256'] and reload['status'] == 'PASS'
        model_index.append({'seed': seed, 'model_path': rec['model_path'], 'model_sha256': rec['model_sha256'], 'receipt': rec, 'reload': reload, 'environment': load(folder / 'ENVIRONMENT.json')})
    save(OUT / 'TARGET_REFERENCE_MODEL_ENVIRONMENT_INDEX.json', model_index)
    final = {'status': 'FORT_WORTH_PHASE_B_COMPLETE_FOR_AUTHOR_REVIEW', 'finished_at': now(), 'label_gate': 'PASS', 'duplicate_group_conflicts': 0, 'original_PhaseA_manifest_sha256': sha(A / 'FTW_PHASE_A_FREEZE_MANIFEST.json'), 'source_predictions_rerun': 0, 'target_reference_fits': 5, 'all_independent_reload_checks_pass': True, 'test_sample_seed_records': 12180, 'metric_rows_including_weighting': 90, 'paired_source_gap_rows_including_weighting': 50, 'risk_comparisons_each_weighting': 10, 'classification_metric_readback_mismatches': 0, 'negative_primary_macro_gap_seed_keys': int(((gapdf.weighting == 'point_weight') & (gapdf.G_macro < 0)).sum()), 'negative_primary_expansion_gap_seed_keys': int(((gapdf.weighting == 'point_weight') & (gapdf.G_expansion < 0)).sum()), 'R1_R4_predictions_refit_or_changed': False, 'threshold_changed': False, 'old_files_verified_unchanged': verify_originals(), 'manuscript_changes': 0, 'risk_primary_statistics': [r for r in risk_stats if r['weighting'] == 'point_weight']}
    save(OUT / 'FINAL_PHASE_B_AUDIT.json', final)
    primary = [r for r in summaries if r['weighting'] == 'point_weight']
    table = '\n'.join(('| ' + r['method'] + ' | ' + ' | '.join((f"{r[m + '_mean']:.6f}±{r[m + '_std']:.6f}" for m in ['macro_f1', 'expansion_f1', 'accuracy', 'class2_precision', 'class2_recall'])) + ' |' for r in primary))
    gap_table = '\n'.join((f"| {r['source_city']} | {r['G_macro_mean']:.6f}±{r['G_macro_std']:.6f} | {r['G_expansion_mean']:.6f}±{r['G_expansion_std']:.6f} | {r['negative_macro_gap_seeds']}/5 | {r['negative_expansion_gap_seeds']}/5 |" for r in direction if r['weighting'] == 'point_weight'))
    risk_table = '\n'.join((f"| {r['risk_model']} | {r['MAE']:.6f} | {r['RMSE']:.6f} | {r['Spearman_rho']} | {r['actual_high_risk_directions']}/5 | {r['predicted_high_risk_directions']}/5 | {r['AUROC']} |" for r in risk_stats if r['weighting'] == 'point_weight'))
    risk_values = '\n'.join((f"| {s} | {float(frozen_risk.loc[s, 'R1_predicted_macro_gap']):.6f} | {float(frozen_risk.loc[s, 'R4_predicted_macro_gap']):.6f} | {next((r['G_macro_mean'] for r in direction if r['source_city'] == s and r['weighting'] == 'point_weight')):.6f} |" for s in SOURCES))
    pairs = '\n'.join((f"| {r['comparator']} | {r['delta_macro_f1_mean']:+.6f} | {r['positive_macro_f1_seeds']}/5 | {r['delta_expansion_f1_mean']:+.6f} | {r['positive_expansion_f1_seeds']}/5 |" for r in pair_summary if r['weighting'] == 'point_weight'))
    compare_table = '\n'.join((f"| {r['method']} | {r['FortWorth_macro_f1']:.6f} | {r['Johannesburg_macro_f1']:.6f} | {r['FortWorth_expansion_f1']:.6f} | {r['Johannesburg_expansion_f1']:.6f} |" for r in comparison if r['weighting'] == 'point_weight'))
    max_macro = max((r['macro_f1_absolute_change'] for r in sensitivity))
    max_exp = max((r['expansion_f1_absolute_change'] for r in sensitivity))
    report = f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{load(OUT / 'LABEL_GATE_RESULT.json')['label_sha256']}\n{table}\n{gap_table}\n{final['negative_primary_macro_gap_seed_keys']}\n{final['negative_primary_expansion_gap_seed_keys']}\n{risk_values}\n{risk_table}\n{pairs}\n{max_macro:.9f}\n{max_exp:.9f}\n{compare_table}\n{final['old_files_verified_unchanged']}\n"
    with (DOC / 'FORT_WORTH_PHASE_B_SCIENTIFIC_REPORT_ZH.md').open('x', encoding='utf-8') as f:
        f.write(report)
    files = [p for folder in [OUT, DOC] for p in folder.rglob('*') if p.is_file()]
    save(OUT / 'FINAL_PACKAGE_SHA256.json', {str(p): sha(p) for p in files})
    print(json.dumps({'audit': final, 'primary_methods': primary, 'primary_gaps': [r for r in direction if r['weighting'] == 'point_weight'], 'primary_pooled_comparisons': [r for r in pair_summary if r['weighting'] == 'point_weight']}, ensure_ascii=True), flush=True)
if __name__ == '__main__':
    main()
