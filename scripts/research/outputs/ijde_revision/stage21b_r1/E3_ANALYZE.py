# Project research code; see LICENSE and provenance/source_map.csv.
"""Independently audit every repeated E3 checkpoint and summarize all outcomes."""
from __future__ import annotations
import os
import importlib.util
import csv
import gzip
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT = Path(__file__).parent
ROOT = OUT.parents[2]
DOC = ROOT / 'docs/ijde_revision/stage21b_r1'
spec = importlib.util.spec_from_file_location('e3_runner', OUT / 'E3_REPRODUCE.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

def main():
    m = r.base()
    manifest = r.verify(m)
    stage03 = m.load_stage03()
    label_table = pd.read_parquet(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', columns=['city', 'class'])
    ledger = pd.read_csv(OUT / 'E3_PREFLIGHT_RUN_LEDGER.csv')
    id_groups = 0
    archived_ids = 0
    ledger_index = ledger.set_index(['replicate_id', 'run_id'])
    with gzip.open(OUT / 'E3_ALL_SAMPLE_IDS.csv.gz', 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        for (rep, key, part), group in itertools.groupby(reader, lambda z: (int(z['replicate_id']), z['run_id'], z['partition'])):
            entries = list(group)
            ids = [z['sample_id'] for z in entries]
            assert len(ids) == len(set(ids))
            q = ledger_index.loc[rep, key]
            expected = q['target_test_sample_id_sha256'] if part == 'test' else q[part + '_sample_id_sha256']
            assert m.sample_hash(ids) == expected
            if part != 'test':
                assert len(ids) == q[part + '_realized']
                assert all((z['city'] != q.target_city for z in entries))
            else:
                assert all((z['city'] == q.target_city for z in entries))
            id_groups += 1
            archived_ids += len(ids)
    assert id_groups == 600
    old = pd.read_csv(ROOT / 'outputs/tables/stage20c2_equal_budget_runs.csv')
    old.insert(0, 'replicate_id', 0)
    old.to_csv(OUT / 'E3_ORIGINAL_100_RESULTS.csv', index=False, float_format='%.12f')
    rows = []
    errors = []
    outputs_hash = {}
    for rep in r.REPS:
        cpdir = OUT / str(rep) / 'checkpoints'
        predir = OUT / str(rep) / 'predictions'
        expected = set(ledger.loc[ledger.replicate_id == rep, 'run_id'])
        assert {f.stem for f in cpdir.glob('*.json')} == expected
        assert {f.stem for f in predir.glob('*.npz')} == expected
        for key in sorted(expected):
            f = cpdir / f'{key}.json'
            p = predir / f'{key}.npz'
            cp = json.loads(f.read_text())
            q = ledger.loc[(ledger.replicate_id == rep) & (ledger.run_id == key)].iloc[0]
            rm = OUT / str(rep) / 'selection_manifest.json'
            assert cp['manifest_sha256'] == m.sha_file(rm)
            assert cp['protocol_sha256'] == manifest['protocol_sha256']
            assert cp['selection_sha256'] == q.selection_sha256
            pred = np.load(p)
            idx = pred['test_index']
            assert m.index_hash(idx) == q.target_test_index_sha256 == cp['target_test_index_sha256']
            assert cp['target_test_sample_id_sha256'] == q.target_test_sample_id_sha256
            actual = label_table.loc[label_table.city == cp['target_city'], 'class'].to_numpy()[idx]
            assert np.array_equal(actual, pred['y_true'])
            metrics = stage03.land_cover_metrics(pred['y_true'], pred['y_pred'])
            for metric, value in metrics.items():
                error = abs(float(value) - float(cp['b_metrics'][metric]))
                errors.append(error)
                assert error < 1e-12, (key, metric, error)
            f1, e = r.score_from_cm(metrics)
            assert abs(f1 - cp['b_macro_f1']) < 1e-12 and abs(e - cp['b_expansion_f1']) < 1e-12
            for part in ['train', 'validation']:
                assert cp[f'b_{part}_samples'] == q[part + '_realized']
                assert cp[f'b_{part}_signed_deviation'] == q[part + '_deviation']
                assert cp[f'b_{part}_sample_id_sha256'] == q[part + '_sample_id_sha256']
            flat = {k: v for k, v in cp.items() if not isinstance(v, (dict, list))}
            flat['replicate_id'] = rep
            flat['historical_run_id'] = key
            flat['warning_count'] = len(cp['warnings'])
            for metric in ['macro_f1', 'expansion_f1']:
                flat[f'delta_ba_{metric}'] = cp[f'b_{metric}'] - cp[f'a_{metric}']
                flat[f'delta_cb_{metric}'] = cp[f'c_{metric}'] - cp[f'b_{metric}']
                original = old.loc[old.run_id == key].iloc[0]
                assert abs(cp[f'a_{metric}'] - original[f'a_{metric}']) < 1e-12
                assert abs(cp[f'c_{metric}'] - original[f'c_{metric}']) < 1e-12
                flat[f'new_minus_original_b_{metric}'] = cp[f'b_{metric}'] - original[f'b_{metric}']
            for metric, v in metrics.items():
                flat['b_' + metric] = v
            rows.append(flat)
            outputs_hash[str(f.relative_to(OUT))] = m.sha_file(f)
            outputs_hash[str(p.relative_to(OUT))] = m.sha_file(p)
    runs = pd.DataFrame(rows).sort_values(['replicate_id', 'target_city', 'seed', 'anchor_source'])
    assert len(runs) == 200 and (not runs.duplicated(['replicate_id', 'run_id']).any())
    runs.to_csv(OUT / 'E3_REPEAT_RESULTS.csv', index=False, float_format='%.12f')
    allruns = pd.concat([old, runs], ignore_index=True)
    allruns.to_csv(OUT / 'E3_ALL_300_RESULTS.csv', index=False, float_format='%.12f')
    summaries = []
    cityseed = allruns.groupby(['replicate_id', 'target_city', 'seed'])[['delta_ba_macro_f1', 'delta_ba_expansion_f1', 'delta_cb_macro_f1', 'delta_cb_expansion_f1']].mean().reset_index()
    cityseed.to_csv(OUT / 'E3_TARGET_SEED_SUMMARY.csv', index=False, float_format='%.12f')
    for (rep, city), g in allruns.groupby(['replicate_id', 'target_city']):
        ss = cityseed.loc[(cityseed.replicate_id == rep) & (cityseed.target_city == city)]
        row = {'replicate_id': rep, 'target_city': city, 'anchor_comparisons': len(g), 'seed_count': 5}
        for metric in ['macro_f1', 'expansion_f1']:
            col = 'delta_ba_' + metric
            row[col + '_mean'] = ss[col].mean()
            row[col + '_seed_sd'] = ss[col].std(ddof=1)
            row[col + '_seed_min'] = ss[col].min()
            row[col + '_seed_max'] = ss[col].max()
            row['negative_' + metric + '_count'] = int((g[col] < 0).sum())
            row['negative_' + metric + '_fraction'] = (g[col] < 0).mean()
            row['c_minus_b_' + metric] = ss['delta_cb_' + metric].mean()
        summaries.append(row)
    city = pd.DataFrame(summaries)
    city.to_csv(OUT / 'E3_CITY_LEVEL_SUMMARY.csv', index=False, float_format='%.12f')
    totals = []
    for rep, g in city.groupby('replicate_id'):
        rr = allruns.loc[allruns.replicate_id == rep]
        row = {'replicate_id': int(rep)}
        for metric in ['macro_f1', 'expansion_f1']:
            col = 'delta_ba_' + metric + '_mean'
            row['delta_ba_' + metric] = g[col].mean()
            row['positive_target_' + metric] = int((g[col] > 0).sum())
            row['negative_anchor_' + metric] = int((rr['delta_ba_' + metric] < 0).sum())
            row['c_minus_b_' + metric] = g['c_minus_b_' + metric].mean()
        row['train_deviation_min'] = int(rr.b_train_signed_deviation.min())
        row['train_deviation_max'] = int(rr.b_train_signed_deviation.max())
        row['validation_deviation_min'] = int(rr.b_validation_signed_deviation.min())
        row['validation_deviation_max'] = int(rr.b_validation_signed_deviation.max())
        row['fit_seconds'] = rr.training_seconds.sum()
        totals.append(row)
    totals = pd.DataFrame(totals)
    totals.to_csv(OUT / 'E3_ALLOCATION_SUMMARY.csv', index=False, float_format='%.12f')
    leave = []
    for rep, g in city.groupby('replicate_id'):
        for target in m.CITIES:
            other = g.loc[g.target_city != target]
            leave.append({'replicate_id': int(rep), 'excluded_target': target, 'remaining_four_target_macro_mean': other.delta_ba_macro_f1_mean.mean(), 'remaining_four_target_expansion_mean': other.delta_ba_expansion_f1_mean.mean()})
    pd.DataFrame(leave).to_csv(OUT / 'E3_TARGET_LEAVE_ONE_OUT.csv', index=False, float_format='%.12f')
    stability = []
    for target, g in city.groupby('target_city'):
        row = {'target_city': target}
        for metric in ['macro_f1', 'expansion_f1']:
            col = 'delta_ba_' + metric + '_mean'
            row['allocation_mean_' + metric] = g[col].mean()
            row['allocation_sd_' + metric] = g[col].std(ddof=1)
            row['allocation_min_' + metric] = g[col].min()
            row['allocation_max_' + metric] = g[col].max()
            row['positive_allocation_count_' + metric] = int((g[col] > 0).sum())
        stability.append(row)
    pd.DataFrame(stability).to_csv(OUT / 'E3_CROSS_ALLOCATION_STABILITY.csv', index=False, float_format='%.12f')
    paired = []
    for (rep, target), g in runs.groupby(['replicate_id', 'target_city']):
        row = {'replicate_id': int(rep), 'target_city': target}
        for metric in ['macro_f1', 'expansion_f1']:
            z = g['new_minus_original_b_' + metric]
            row['new_minus_original_' + metric + '_mean'] = z.mean()
            row['new_minus_original_' + metric + '_min'] = z.min()
            row['new_minus_original_' + metric + '_max'] = z.max()
        paired.append(row)
    pd.DataFrame(paired).to_csv(OUT / 'E3_NEW_MINUS_ORIGINAL.csv', index=False, float_format='%.12f')
    runs.loc[runs.target_city == 'Beijing'].to_csv(OUT / 'E3_BEIJING_ALL_NEW_RESULTS.csv', index=False, float_format='%.12f')
    negative = allruns.loc[(allruns.delta_ba_macro_f1 < 0) | (allruns.delta_ba_expansion_f1 < 0)]
    negative.to_csv(OUT / 'E3_ALL_NEGATIVE_COMPARISONS.csv', index=False, float_format='%.12f')
    before = json.loads((OUT / 'E3_PROTECTED_INPUTS_BEFORE.json').read_text())
    after = {p: m.sha_file(ROOT / p) for p in before}
    assert before == after
    report = {'status': 'STAGE21B_R1_E3_COMPLETE_FOR_AUTHOR_REVIEW', 'new_runs': 200, 'old_runs': 100, 'max_metric_recalculation_error': max(errors), 'unique_geographic_targets': 5, 'warnings_new': int(runs.warning_count.sum()), 'protected_files_checked': len(before), 'protected_hash_mismatches': 0, 'allocation_summary': totals.to_dict('records'), 'leave_one_target_out': leave, 'beijing_new_runs': 40, 'sample_id_archive_groups_rehashed': id_groups, 'sample_id_archive_rows': archived_ids}
    m.atomic_json(OUT / 'E3_QUALITY_AUDIT.json', report)
    m.atomic_json(OUT / 'E3_RESULT_FILE_HASHES.json', outputs_hash)
    m.atomic_json(OUT / 'E3_STATUS.json', {'status': report['status'], 'time': r.now(), 'new_runs': 200})
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
