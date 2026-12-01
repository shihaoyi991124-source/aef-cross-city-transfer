# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage21B E2: read-only frozen confusion-matrix audit and locked prior scenarios.

Modes:
  python E2_REPRODUCE.py audit
  python E2_REPRODUCE.py run

No model fitting or prediction occurs. All writes stay inside the Stage21B output dir.
"""
from __future__ import annotations
import os
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs' / 'ijde_revision' / 'stage21b'
DOC = ROOT / 'docs' / 'ijde_revision' / 'stage21b'
INPUTS = {'cross': ROOT / 'outputs' / 'tables' / 'stage07_cross_city_runs.csv', 'same': ROOT / 'outputs' / 'tables' / 'stage07_same_city_runs.csv', 'gaps': ROOT / 'outputs' / 'tables' / 'stage07_target_normalized_gap.csv', 'splits': ROOT / 'outputs' / 'tables' / 'stage07_spatial_splits.csv'}
CM_COLS = [f'cm_{i}{j}' for i in range(3) for j in range(3)]
KEY = ['source_city', 'target_city', 'seed', 'model', 'feature_set']
TARGET_KEY = ['target_city', 'seed', 'model', 'feature_set']
TOL = 1e-09
EXPECTED_CITIES = {'Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing'}
EXPECTED_SEEDS = {20261008, 20261009, 20261010, 20261011, 20261012}
EXPECTED_MODELS = {'XGBoost', 'Logistic Regression'}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def safe_div(num: np.ndarray | float, den: np.ndarray | float):
    return np.divide(num, den, out=np.zeros_like(np.asarray(num, dtype=float)), where=np.asarray(den) != 0)

def metrics(cm: np.ndarray) -> dict[str, float | np.ndarray]:
    cm = np.asarray(cm, dtype=float).reshape(3, 3)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    precision = safe_div(tp, predicted)
    recall = safe_div(tp, support)
    f1 = safe_div(2 * precision * recall, precision + recall)
    total = cm.sum()
    return {'accuracy': float(tp.sum() / total), 'balanced_accuracy': float(recall.mean()), 'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()), 'weighted_f1': float((f1 * support).sum() / total), 'class0_f1': float(f1[0]), 'class1_f1': float(f1[1]), 'expansion_f1': float(f1[2]), 'precision': precision, 'recall': recall, 'f1': f1}

def matrix(row: pd.Series) -> np.ndarray:
    return np.array([row[c] for c in CM_COLS], dtype=float).reshape(3, 3)

def audit() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    for label, path in INPUTS.items():
        if not path.is_file():
            raise AssertionError(f'Missing frozen input: {label}: {path}')
    cross = pd.read_csv(INPUTS['cross'])
    same = pd.read_csv(INPUTS['same'])
    gaps = pd.read_csv(INPUTS['gaps'])
    splits = pd.read_csv(INPUTS['splits'])
    all_runs = pd.concat([cross, same], ignore_index=True)
    if len(cross) != 200 or len(same) != 50 or len(gaps) != 200:
        raise AssertionError(f'Unexpected run rows: cross={len(cross)}, same={len(same)}, gaps={len(gaps)}')
    if all_runs[KEY].duplicated().any() or gaps[KEY].duplicated().any():
        raise AssertionError('Duplicate run or gap key')
    if set(all_runs['source_city']) != EXPECTED_CITIES or set(all_runs['target_city']) != EXPECTED_CITIES:
        raise AssertionError('Unexpected city coverage')
    if set(all_runs['seed']) != EXPECTED_SEEDS or set(all_runs['model']) != EXPECTED_MODELS:
        raise AssertionError('Unexpected seed/model coverage')
    if set(all_runs['feature_set']) != {'AEF-192'}:
        raise AssertionError('Unexpected feature version')
    if not all((c in all_runs for c in CM_COLS)):
        raise AssertionError('Missing confusion matrix cells')
    if all_runs[CM_COLS].isna().any().any() or (all_runs[CM_COLS].to_numpy() < 0).any() or (not np.all(all_runs[CM_COLS].to_numpy() == np.floor(all_runs[CM_COLS].to_numpy()))):
        raise AssertionError('Invalid confusion matrix cells')
    if not (cross.source_city != cross.target_city).all() or not (same.source_city == same.target_city).all():
        raise AssertionError('Cross/same city key mismatch')
    if set(cross['experiment_type']) != {'cross-city zero-shot'} or set(same['experiment_type']) != {'same-city spatial'}:
        raise AssertionError('Experiment type mismatch')
    expected_keys = {(src, dst, seed, model, 'AEF-192') for src in EXPECTED_CITIES for dst in EXPECTED_CITIES for seed in EXPECTED_SEEDS for model in EXPECTED_MODELS}
    actual_keys = set(map(tuple, all_runs[KEY].itertuples(index=False, name=None)))
    if actual_keys != expected_keys:
        raise AssertionError('Incomplete or unexpected city×seed×model matrix')
    if set(map(tuple, cross[KEY].itertuples(index=False, name=None))) != set(map(tuple, gaps[KEY].itertuples(index=False, name=None))):
        raise AssertionError('Gap table key coverage differs')
    max_error = {c: 0.0 for c in ('accuracy', 'balanced_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'class0_f1', 'class1_f1', 'expansion_f1')}
    support_lookup: dict[tuple[str, int], tuple[int, int, int]] = {}
    for _, row in all_runs.iterrows():
        cm = matrix(row)
        row_support = cm.sum(axis=1)
        if (row_support <= 0).any() or cm.sum() != row['target_test_samples']:
            raise AssertionError(f'Invalid class support/test count: {tuple((row[k] for k in KEY))}')
        target_seed = (str(row.target_city), int(row.seed))
        support = tuple((int(x) for x in row_support))
        if target_seed in support_lookup and support_lookup[target_seed] != support:
            raise AssertionError(f'Target test class totals vary across models/sources: {target_seed}')
        support_lookup[target_seed] = support
        recomputed = metrics(cm)
        for name in max_error:
            error = abs(float(row[name]) - float(recomputed[name]))
            max_error[name] = max(max_error[name], error)
            if error > TOL:
                raise AssertionError(f'Frozen {name} mismatch {error}: {tuple((row[k] for k in KEY))}')
    split_test = splits.loc[splits['split'] == 'test'].groupby(['city', 'seed'], as_index=False).agg(test_samples=('block_samples', 'sum'), class0=('class0_samples', 'sum'), class1=('class1_samples', 'sum'), class2=('class2_samples', 'sum'), test_blocks=('block_id', 'nunique'))
    if len(split_test) != 25:
        raise AssertionError('Expected 25 target×seed split summaries')
    for _, rec in split_test.iterrows():
        target_seed = (str(rec.city), int(rec.seed))
        if support_lookup[target_seed] != (int(rec.class0), int(rec.class1), int(rec.class2)):
            raise AssertionError(f'Confusion matrix true-class rows disagree with spatial split: {target_seed}')
        run = same.loc[(same.target_city == rec.city) & (same.seed == rec.seed)]
        if not (run.target_test_samples == rec.test_samples).all() or not (run.target_test_blocks == rec.test_blocks).all():
            raise AssertionError(f'Target test split count mismatch: {target_seed}')
    same_by_target = same.set_index(TARGET_KEY, verify_integrity=True)
    gaps_by_key = gaps.set_index(KEY, verify_integrity=True)
    hash_fields = ['target_test_index_sha256', 'target_test_sample_id_sha256']
    for _, row in cross.iterrows():
        key = tuple((row[k] for k in KEY))
        reference = same_by_target.loc[tuple((row[k] for k in TARGET_KEY))]
        frozen_gap = gaps_by_key.loc[key]
        for field in hash_fields:
            if row[field] != reference[field] or row[field] != frozen_gap[field]:
                raise AssertionError(f'Target test hash mismatch {field}: {key}')
        if row['target_test_samples'] != reference['target_test_samples']:
            raise AssertionError(f'Target test count mismatch: {key}')
        for field in ('macro_f1', 'expansion_f1'):
            gap = float(reference[field]) - float(row[field])
            if abs(gap - float(frozen_gap[f'{field}_gap'])) > TOL:
                raise AssertionError(f'Frozen target-normalized gap mismatch {field}: {key}')
    fingerprint = {name: sha256(path) for name, path in INPUTS.items()}
    report = {'status': 'PASS', 'rows': {'cross': len(cross), 'same': len(same), 'gaps': len(gaps), 'splits': len(splits)}, 'cities': sorted(EXPECTED_CITIES), 'models': sorted(EXPECTED_MODELS), 'seeds': sorted(EXPECTED_SEEDS), 'feature_set': 'AEF-192', 'class_mapping': {'0': 'Stable Non-built', '1': 'Stable Built', '2': 'Strict Expansion'}, 'matrix_orientation': 'row=true class; column=predicted class', 'max_absolute_recalculation_error': max_error, 'max_allowed_error': TOL, 'target_test_hash_pairs_checked': len(cross), 'source_sha256': fingerprint, 'no_model_training': True}
    return (cross, same, report)

def scenario_priors(config: dict, cm: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    observed = cm.sum(axis=1) / cm.sum()
    out = [('OBSERVED_TEST', 'FROZEN_CONTROL', observed)]
    for exp in config['expansion_priors']:
        for built_fraction in config['built_fraction_of_nonexpansion']:
            prior = np.array([(1 - exp) * (1 - built_fraction), (1 - exp) * built_fraction, exp], dtype=float)
            if not np.isclose(prior.sum(), 1.0, atol=1e-12):
                raise AssertionError('Invalid prior sum')
            out.append((f'E{round(exp * 100):02d}_B{round(built_fraction * 100):02d}', 'HYPOTHETICAL', prior))
    return out

def reweight(cm: np.ndarray, prior: np.ndarray) -> np.ndarray:
    rates = cm / cm.sum(axis=1)[:, None]
    return rates * prior[:, None]

def run() -> None:
    cross, same, audit_report = audit()
    config_path = DOC / 'E2_SCENARIOS.json'
    if not config_path.is_file():
        raise AssertionError(f'Locked scenario file missing: {config_path}')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('status') != 'LOCKED_BEFORE_SCENARIO_RESULTS':
        raise AssertionError('Scenario protocol is not locked')
    if config.get('source_sha256') != audit_report['source_sha256']:
        raise AssertionError('Source hashes changed after scenario lock')
    if config.get('script_sha256') != sha256(Path(__file__)):
        raise AssertionError('Reproduction script changed after scenario lock')
    if config.get('expansion_priors') != [0.01, 0.05, 0.1, 0.2, 1 / 3]:
        raise AssertionError('Scenario expansion grid differs from locked design')
    if config.get('built_fraction_of_nonexpansion') != [0.25, 0.5, 0.75]:
        raise AssertionError('Scenario built-share grid differs from locked design')
    same_by_target = same.set_index(TARGET_KEY, verify_integrity=True)
    rows: list[dict] = []
    for _, src in cross.iterrows():
        ref = same_by_target.loc[tuple((src[k] for k in TARGET_KEY))]
        src_cm, ref_cm = (matrix(src), matrix(ref))
        if not np.array_equal(src_cm.sum(axis=1), ref_cm.sum(axis=1)):
            raise AssertionError('Source/reference true-class supports differ')
        for scenario_id, kind, prior in scenario_priors(config, src_cm):
            source_metrics = metrics(reweight(src_cm, prior))
            target_metrics = metrics(reweight(ref_cm, prior))
            record = {'scenario_id': scenario_id, 'scenario_type': kind, 'model': src.model, 'feature_set': src.feature_set, 'source_city': src.source_city, 'target_city': src.target_city, 'seed': int(src.seed), 'target_test_index_sha256': src.target_test_index_sha256, 'target_test_sample_id_sha256': src.target_test_sample_id_sha256, 'target_test_samples': int(src.target_test_samples), 'observed_test_prior_class0': src_cm.sum(axis=1)[0] / src_cm.sum(), 'observed_test_prior_class1': src_cm.sum(axis=1)[1] / src_cm.sum(), 'observed_test_prior_class2': src_cm.sum(axis=1)[2] / src_cm.sum(), 'scenario_prior_class0': prior[0], 'scenario_prior_class1': prior[1], 'scenario_prior_class2': prior[2], 'source_macro_f1': source_metrics['macro_f1'], 'target_reference_macro_f1': target_metrics['macro_f1'], 'target_normalized_macro_gap': target_metrics['macro_f1'] - source_metrics['macro_f1'], 'source_expansion_precision': source_metrics['precision'][2], 'target_reference_expansion_precision': target_metrics['precision'][2], 'source_expansion_recall': source_metrics['recall'][2], 'target_reference_expansion_recall': target_metrics['recall'][2], 'source_expansion_f1': source_metrics['expansion_f1'], 'target_reference_expansion_f1': target_metrics['expansion_f1'], 'target_normalized_expansion_gap': target_metrics['expansion_f1'] - source_metrics['expansion_f1']}
            for cls in range(3):
                record[f'source_class{cls}_precision'] = source_metrics['precision'][cls]
                record[f'source_class{cls}_recall'] = source_metrics['recall'][cls]
                record[f'source_class{cls}_f1'] = source_metrics['f1'][cls]
                record[f'target_reference_class{cls}_precision'] = target_metrics['precision'][cls]
                record[f'target_reference_class{cls}_recall'] = target_metrics['recall'][cls]
                record[f'target_reference_class{cls}_f1'] = target_metrics['f1'][cls]
            rows.append(record)
    frame = pd.DataFrame(rows).sort_values(['model', 'scenario_id', 'target_city', 'source_city', 'seed']).reset_index(drop=True)
    if len(frame) != 200 * (1 + 15):
        raise AssertionError('Unexpected output row count')
    control = frame.loc[frame.scenario_id == 'OBSERVED_TEST'].set_index(KEY)
    original = cross.set_index(KEY)
    for field, old in (('source_macro_f1', 'macro_f1'), ('source_expansion_f1', 'expansion_f1')):
        if not np.allclose(control[field].sort_index(), original[old].sort_index(), rtol=0, atol=TOL):
            raise AssertionError(f'Observed-test scenario failed exact control: {field}')
    target_dir = OUT / 'E2_FIGURES'
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / 'E2_PRIOR_SCENARIO_RESULTS.csv'
    frame.to_csv(csv_path, index=False, float_format='%.10f')
    summary = {'status': 'E2_COMPLETE', 'scenario_count_hypothetical': 15, 'control_count': 1, 'rows': len(frame), 'source_sha256': audit_report['source_sha256'], 'scenario_config_sha256': sha256(config_path), 'results_sha256': sha256(csv_path), 'independence_note': '5 geographic targets, 5 seeds; 20 shared-city edges are not independent cities', 'assumption': 'P(predicted class | true class, model, target, seed) fixed under prior shift', 'no_model_training': True}
    (OUT / 'E2_RUN_MANIFEST.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit', 'run'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == 'audit':
        try:
            _, _, report = audit()
        except Exception as exc:
            report = {'status': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'}
            (OUT / 'E2_AUDIT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            raise
        (OUT / 'E2_AUDIT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    else:
        run()
if __name__ == '__main__':
    main()
