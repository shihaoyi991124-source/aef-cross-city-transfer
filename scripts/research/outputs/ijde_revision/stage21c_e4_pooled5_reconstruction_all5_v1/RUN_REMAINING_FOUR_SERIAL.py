# Project research code; see LICENSE and provenance/source_map.csv.
"""Sequential controller: no retrials, no fit beyond four named seed keys."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib, json, os, stat, subprocess, sys
BASE = Path(__file__).resolve().parent
SEEDS = [20261009, 20261010, 20261011, 20261012]

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(name, value):
    with (BASE / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert len(sys.argv) == 1
    assert not (BASE / 'BATCH_AUTHORIZATION_CONSUMED.json').exists(), 'Batch already reserved; no automatic retry'
    for path, h in load(BASE / 'ORIGINAL_PILOT_PACKAGE_HASHES.json').items():
        assert sha(Path(path)) == h, path
    save('BATCH_AUTHORIZATION_CONSUMED.json', {'reserved_at': now(), 'seeds': SEEDS, 'maximum_additional_fit_calls': 4, 'each_seed_max_fits': 1, 'retry_allowed': False, 'Johannesburg_prediction_authorized': False})
    completed = []
    for seed in SEEDS:
        folder = BASE / 'runs' / f'seed{seed}'
        assert not (folder / 'SINGLE_FIT_AUTHORIZATION_CONSUMED.json').exists()
        print(json.dumps({'at': now(), 'event': 'SEED_STARTED', 'seed': seed}), flush=True)
        with (folder / 'PROCESS_OUTPUT.txt').open('x', encoding='utf-8') as log:
            p = subprocess.Popen([sys.executable, '-B', str(BASE / 'RUN_ONE_POOLED5.py'), '--seed', str(seed)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in p.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            code = p.wait()
        status = load(folder / 'PILOT_STATUS.json') if (folder / 'PILOT_STATUS.json').is_file() else {'status': 'NO_STATUS'}
        if code != 0 or status['status'] != 'POOLED5_SEED_EQUIVALENCE_PASSED':
            save('BATCH_EXECUTION_STATUS.json', {'status': 'POOLED5_RECONSTRUCTION_PARTIAL_OR_BLOCKED', 'stopped_at_seed': seed, 'completed_seeds': completed, 'exit_code': code, 'seed_status': status, 'not_run_seeds': SEEDS[SEEDS.index(seed) + 1:], 'automatic_retry': False, 'Johannesburg_predictions': 0, 'finished_at': now()})
            return 2
        receipt = load(folder / 'FIT_RECEIPT.json')
        model = folder / receipt['model_file']
        assert sha(model) == receipt['model_sha256']
        for path in [model, folder / 'LOCKED_EXECUTION_CONTRACT.json']:
            os.chmod(path, stat.S_IREAD)
        completed.append(seed)
        print(json.dumps({'at': now(), 'event': 'SEED_VERIFIED_AND_FROZEN', 'seed': seed, 'completed': completed}), flush=True)
    save('BATCH_EXECUTION_STATUS.json', {'status': 'FOUR_ADDITIONAL_POOLED5_MODELS_EQUIVALENT', 'completed_seeds': completed, 'remaining_seed_fit_calls': 4, 'Johannesburg_predictions': 0, 'finished_at': now()})
    return 0
if __name__ == '__main__':
    sys.exit(main())
