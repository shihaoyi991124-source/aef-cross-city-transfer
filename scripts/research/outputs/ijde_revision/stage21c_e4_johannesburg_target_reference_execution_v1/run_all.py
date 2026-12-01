# Project research code; see LICENSE and provenance/source_map.csv.
"""Strict phase order: immutable R4 -> five serial fits/reloads -> gaps -> risk validation."""
import os
from common import *
import subprocess

def main():
    assert not (OUT / 'FINAL_EXPERIMENT_AUDIT.json').exists(), 'Completed experiment preserved'
    DOC.mkdir(parents=True, exist_ok=True)
    env = environment()
    inputs = load(PLAN / 'PLAN_INPUT_SHA256.json')
    assert all((sha(p) == v for p, v in inputs.items())), 'Approved plan inputs changed'
    compat = load(BASE / 'SOURCE_25_MODEL_COMPATIBILITY.json')
    assert all((sha(m['model_path']) == m['sha256'] for m in compat['models']))
    watched = {**inputs, **{m['model_path']: m['sha256'] for m in compat['models']}}
    watched[str(ROOT / 'docs/ijde_revision/stage21c_e4_r4/R4_LABEL_PROTOCOL_AUDIT.md')] = sha(ROOT / 'docs/ijde_revision/stage21c_e4_r4/R4_LABEL_PROTOCOL_AUDIT.md')
    for name in ['config.json', 'scripts/02_baseline_experiment.py']:
        assert sha(ROOT / name) == load(PLAN / 'PLAN_INPUT_SHA256.json')[str(ROOT / name)]
    if not (OUT / 'APPROVED_EXECUTION_CONTRACT.json').exists():
        save(OUT / 'APPROVED_EXECUTION_CONTRACT.json', {'created_at_utc': now(), 'historical_execution_scope': 'R4 freeze, 5 local reference fits, 25 paired gaps, native equal-weight sensitivity and R4 validation in strict order; R1 excluded', 'environment': env, 'protected_input_sha256': watched, 'max_local_fits': 5, 'source_fits': 0, 'code_sha256': {str(OUT / n): sha(OUT / n) for n in SCRIPTS}, 'old_config_not_modified': True})
    else:
        assert load(OUT / 'APPROVED_EXECUTION_CONTRACT.json')['protected_input_sha256'] == watched
    event('PHASE1_FREEZE_R4_BEGIN')
    subprocess.run([sys.executable, str(OUT / 'freeze_r4.py')], check=True)
    verify_risk()
    event('PHASE2_SERIAL_REFERENCE_MODELS_BEGIN')
    for seed in SEEDS:
        subprocess.run([sys.executable, str(OUT / 'train_reference.py'), str(seed)], check=True)
    event('PHASE3_AND_4_GAPS_AND_RISK_VALIDATION_BEGIN')
    subprocess.run([sys.executable, str(OUT / 'evaluate_results.py')], check=True)
if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        save(OUT / f'EXECUTION_STOP_{int(time.time())}.json', {'status': 'BLOCKED_OR_FAILED_ALL_EVIDENCE_PRESERVED', 'at_utc': now(), 'error': str(e), 'traceback': traceback.format_exc()})
        raise
