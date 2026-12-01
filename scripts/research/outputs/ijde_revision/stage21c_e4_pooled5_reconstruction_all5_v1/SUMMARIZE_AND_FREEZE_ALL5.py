# Project research code; see LICENSE and provenance/source_map.csv.
"""Aggregate saved results only. No model fitting/loading/prediction/calibration."""
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib, json, stat
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1'
PILOT = ROOT / 'outputs/ijde_revision/stage21c_e4_pooled5_reconstruction_pilot_v1'
SEEDS = list(range(20261008, 20261013))

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def save(p, obj):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def csv(name, rows):
    pd.DataFrame(rows).to_csv(BASE / name, index=False, encoding='utf-8-sig', float_format='%.17g')

def text(name, body):
    with (DOC / name).open('x', encoding='utf-8') as f:
        f.write(body)

def main():
    DOC.mkdir(parents=True, exist_ok=True)
    batch = load(BASE / 'BATCH_EXECUTION_STATUS.json')
    source_hashes = load(BASE / 'ORIGINAL_PILOT_PACKAGE_HASHES.json')
    for p, h in source_hashes.items():
        assert sha(p) == h, p
    seeds = []
    target_rows = []
    models = []
    comparisons = []
    protected = {}
    failures = []
    for seed in SEEDS:
        folder = PILOT if seed == 20261008 else BASE / 'runs' / f'seed{seed}'
        if not (folder / 'PILOT_STATUS.json').is_file():
            seeds.append({'seed': seed, 'status': 'NOT_RUN', 'fit_calls': 0})
            continue
        status = load(folder / 'PILOT_STATUS.json')
        if not (folder / 'FIT_RECEIPT.json').is_file():
            seeds.append({'seed': seed, 'status': status['status'], 'fit_calls': 0})
            failures.append(status)
            continue
        receipt = load(folder / 'FIT_RECEIPT.json')
        contract = load(folder / 'LOCKED_EXECUTION_CONTRACT.json')
        protected.update(load(folder / 'PROTECTED_FILES_BEFORE.json'))
        if not (folder / 'HISTORICAL_EQUIVALENCE_AUDIT.json').is_file():
            seeds.append({'seed': seed, 'status': status['status'], 'fit_calls': receipt['fit_calls']})
            failures.append(status)
            continue
        history = load(folder / 'HISTORICAL_EQUIVALENCE_AUDIT.json')
        reload = load(folder / 'MODEL_RELOAD_AUDIT.json')
        attrs = receipt['model_attributes']
        model = folder / receipt['model_file']
        assert sha(model) == receipt['model_sha256'] == history['model_sha256']
        validation = load(folder / 'VALIDATION_EVALUATION_HISTORY.json')['validation_0']['mlogloss']
        assert len(validation) == attrs['physical_boosted_rounds'] and int(np.argmin(validation)) == attrs['best_iteration']
        comp = pd.read_csv(folder / 'HISTORICAL_PROBABILITY_COMPARISON.csv', float_precision='round_trip')
        assert len(comp) == history['total_samples'] and set(comp.seed) == {seed}
        assert not comp.duplicated(['target_city', 'seed', 'sample_id']).any()
        err = np.abs(comp[[f'reconstructed_prob_class{i}' for i in range(3)]].to_numpy() - comp[[f'historical_prob_class{i}' for i in range(3)]].to_numpy())
        assert err.size == history['probability_components'] and float(err.max()) == history['probability_max_abs_error'] and (float(err.mean()) == history['probability_mean_abs_error'])
        assert int((err == 0).sum()) == history['identical_probability_components']
        assert len(pd.read_csv(folder / 'ALL_NONZERO_DIFFERENCES.csv')) == history['all_nonzero_difference_rows']
        assert len(pd.read_csv(folder / 'FAILED_SAMPLE_GATES.csv')) == history['failed_sample_gate_rows']
        comparisons.append(comp)
        passed = history['all_history_gates_pass'] and reload['status'] == 'PASS' and status['history_gates_pass'] and status['reload_pass'] and (not status['protected_files_changed'])
        if not passed:
            failures.append({'seed': seed, 'status': status})
        row = {'seed': seed, 'status': 'PASS' if passed else 'FAIL', 'fit_calls': receipt['fit_calls'], 'historical_samples': history['total_samples'], 'probability_components': history['probability_components'], 'identical_probability_components': history['identical_probability_components'], 'probability_max_abs_error': history['probability_max_abs_error'], 'probability_mean_abs_error': history['probability_mean_abs_error'], 'class_agreement': min((t['class_agreement'] for t in history['targets'])), 'entropy_max_abs_error': max((t['entropy_max_abs_error'] for t in history['targets'])), 'all_confusion_matrices_exact': all((t['gates']['confusion_matrix'] for t in history['targets'])), 'all_f1_gates_pass': all((t['gates']['macro_f1'] and t['gates']['expansion_f1'] for t in history['targets'])), 'reload_status': reload['status'], 'best_iteration': attrs['best_iteration'], 'physical_rounds': attrs['physical_boosted_rounds'], 'physical_trees': attrs['physical_tree_count'], 'fit_seconds': receipt['fit_seconds'], 'train_samples': contract['training_samples'], 'validation_samples': contract['validation_samples'], 'model_path': str(model), 'model_sha256': sha(model), 'warnings': json.dumps(receipt['warnings'], ensure_ascii=False)}
        seeds.append(row)
        for t in history['targets']:
            target_rows.append({'seed': seed, 'target_city': t['target_city'], 'samples': t['samples'], 'probability_components': t['probability_components'], 'probability_max_abs_error': t['probability_max_abs_error'], 'probability_mean_abs_error': t['probability_mean_abs_error'], 'exact_probability_components': t['exact_probability_components'], 'class_agreement': t['class_agreement'], 'entropy_max_abs_error': t['entropy_max_abs_error'], 'mean_entropy_abs_error': t['mean_entropy_abs_error'], 'macro_f1_archive_error': t['f1_archive_errors']['macro_f1'], 'expansion_f1_archive_error': t['f1_archive_errors']['expansion_f1'], 'confusion_matrix_exact': t['gates']['confusion_matrix'], 'all_gates_pass': t['all_gates_pass'], **t['reconstructed_metrics']})
        models.append({'seed': seed, 'method': 'POOLED5_POST_REVIEW_RECONSTRUCTED', 'model_path': str(model), 'model_sha256': sha(model), 'model_read_only': bool(model.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY), 'validation_status': 'PASS' if passed else 'FAIL', 'original_model_bytes_recovered': False, 'model_attributes': attrs, 'environment': contract['environment'], 'input_matrix_sha256': {'train': contract['training_matrix_sha256'], 'validation': contract['validation_matrix_sha256']}, 'input_label_sha256': {'train': contract['training_labels_sha256'], 'validation': contract['validation_labels_sha256']}, 'training_sample_index_path': str(folder / 'TRAINING_VALIDATION_SAMPLE_INDEX.csv'), 'training_sample_index_sha256': contract['training_sample_index_sha256'], 'original_inputs': load(folder / 'PROTECTED_FILES_BEFORE.json'), 'full_unfitted_parameters': receipt['full_unfitted_parameters'], 'contract_path': str(folder / 'LOCKED_EXECUTION_CONTRACT.json'), 'contract_sha256': sha(folder / 'LOCKED_EXECUTION_CONTRACT.json'), 'booster_config_path': str(folder / 'BOOSTER_CONFIG_AFTER_FIT.json'), 'booster_config_sha256': sha(folder / 'BOOSTER_CONFIG_AFTER_FIT.json'), 'validation_history_path': str(folder / 'VALIDATION_EVALUATION_HISTORY.json'), 'validation_history_sha256': sha(folder / 'VALIDATION_EVALUATION_HISTORY.json'), 'fit_receipt_path': str(folder / 'FIT_RECEIPT.json'), 'fit_receipt_sha256': sha(folder / 'FIT_RECEIPT.json'), 'history_audit_path': str(folder / 'HISTORICAL_EQUIVALENCE_AUDIT.json'), 'history_audit_sha256': sha(folder / 'HISTORICAL_EQUIVALENCE_AUDIT.json'), 'reload_audit_path': str(folder / 'MODEL_RELOAD_AUDIT.json'), 'reload_audit_sha256': sha(folder / 'MODEL_RELOAD_AUDIT.json')})
        if seed != 20261008:
            save(folder / 'MODEL_AND_ENVIRONMENT_MANIFEST.json', {'model': models[-1], 'fit_receipt': receipt, 'execution_contract': contract, 'historical_equivalence': history, 'independent_reload': reload, 'limitation': 'Historical checked-input prediction-output equivalence only; not original weight bytes or guaranteed equality on new inputs.'})
    protected.update(source_hashes)
    changes = [p for p, h in protected.items() if not Path(p).is_file() or sha(p).lower() != h.lower()]
    complete = len(models) == 5 and all((m['validation_status'] == 'PASS' and m['model_read_only'] for m in models)) and (not changes) and (not failures)
    final_status = 'POOLED5_ALL_5_MODELS_HISTORICALLY_EQUIVALENT' if complete else 'POOLED5_RECONSTRUCTION_PARTIAL_OR_BLOCKED'
    csv('POOLED5_ALL5_SEED_EQUIVALENCE_SUMMARY.csv', seeds)
    csv('POOLED5_ALL5_TARGET_EQUIVALENCE_AND_METRICS.csv', target_rows)
    all_comp = pd.concat(comparisons, ignore_index=True)
    assert not all_comp.duplicated(['target_city', 'seed', 'sample_id']).any()
    if complete:
        assert len(all_comp) == 26761 and sum((r['probability_components'] for r in seeds)) == 80283
    all_comp.to_csv(BASE / 'ALL5_HISTORICAL_PROBABILITY_COMPARISON.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    all_comp.loc[(all_comp.probability_max_abs_error > 0) | ~all_comp.class_equal | (all_comp.entropy_abs_error > 0)].to_csv(BASE / 'ALL5_NONZERO_DIFFERENCES.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    save(BASE / 'POOLED5_ALL5_MODEL_INDEX.json', {'status': final_status, 'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'fixed_seeds': SEEDS, 'cities': ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing'], 'feature_dimension': 192, 'prediction_semantics': 'XGBClassifier.predict_proba best_iteration + 1; no probability renormalization', 'models': models, 'Johannesburg_prediction_authorized': False, 'provenance': 'Post-review reconstruction following original Stage09B; historical CD/HZ output-equivalence checked, original bytes not recovered.'})
    model_hashes = {m['model_path']: m['model_sha256'] for m in models}
    save(BASE / 'POOLED5_ALL5_FROZEN_MODEL_SHA256.json', model_hashes)
    final = {'status': final_status, 'new_models_fitted_this_round': sum((r['fit_calls'] for r in seeds if r['seed'] != 20261008)), 'pilot_retrained': False, 'five_seed_pass_count': sum((r['status'] == 'PASS' for r in seeds)), 'total_historical_samples': len(all_comp), 'total_probability_components': sum((r.get('probability_components', 0) for r in seeds)), 'exact_probability_components': sum((r.get('identical_probability_components', 0) for r in seeds)), 'max_probability_abs_error': max((r.get('probability_max_abs_error', 0) for r in seeds)), 'mean_probability_abs_error': sum((r.get('probability_mean_abs_error', 0) * r.get('probability_components', 0) for r in seeds)) / sum((r.get('probability_components', 0) for r in seeds)), 'all_reload_passed': len(models) == 5 and all((r.get('reload_status') == 'PASS' for r in seeds)), 'historical_protected_files_rechecked': len(protected), 'historical_file_changes': changes, 'failures': failures, 'retry_count': 0, 'Johannesburg_predictions': 0, 'R4_recalibration': 0, 'old_experiment_change': 0, 'manuscript_change': 0, 'new_input_equivalence_guaranteed': False, 'original_model_bytes_recovered': False, 'Johannesburg_pooled5_data_and_model_ready': complete, 'Johannesburg_execution_requires_separate_authorization': True, 'finished_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    save(BASE / 'FINAL_ALL5_FREEZE_AUDIT.json', final)
    lines = []
    for r in seeds:
        lines.append(f"| {r['seed']} | {r.get('historical_samples', '—')} | {r.get('identical_probability_components', '—')}/{r.get('probability_components', '—')} | {r.get('probability_max_abs_error', '—')} / {r.get('probability_mean_abs_error', '—')} | {r.get('best_iteration', '—')} | {r.get('reload_status', '—')} | {r['status']} |")
    text('POOLED5_ALL5_HISTORICAL_EQUIVALENCE_REPORT_ZH.md', f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{final_status}\n{chr(10).join(lines)}\n{final['total_historical_samples']}\n{final['total_probability_components']}\n{final['exact_probability_components']}\n{final['max_probability_abs_error']}\n{final['mean_probability_abs_error']}\n{len(protected)}\n{len(changes)}\n{json.dumps(failures, ensure_ascii=False)}\n")
    for p in [BASE / 'POOLED5_ALL5_MODEL_INDEX.json', BASE / 'POOLED5_ALL5_FROZEN_MODEL_SHA256.json']:
        p.chmod(stat.S_IREAD)
    files = [p for folder in [BASE, DOC] for p in folder.rglob('*') if p.is_file()]
    save(BASE / 'FINAL_PACKAGE_SHA256.json', {str(p): sha(p) for p in files})
    print(json.dumps(final, ensure_ascii=True, indent=2))
if __name__ == '__main__':
    main()
