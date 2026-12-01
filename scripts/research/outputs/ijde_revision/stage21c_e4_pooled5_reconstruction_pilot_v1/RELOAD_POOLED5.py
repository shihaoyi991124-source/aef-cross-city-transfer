# Project research code; see LICENSE and provenance/source_map.csv.
"""Independent-process native model reload. No fit; only original CD/HZ inputs."""
import os
from pathlib import Path
import hashlib, json, sys
import numpy as np
from xgboost import XGBClassifier
OUT = Path(__file__).resolve().parent

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def main():
    c = json.loads((OUT / 'RELOAD_CONTRACT.json').read_text(encoding='utf-8'))
    model_path = OUT / c['model_file']
    cache_path = OUT / c['cache_file']
    assert model_path.resolve().parent == OUT / 'models' and cache_path.resolve().parent == OUT
    assert sha(model_path) == c['model_sha256'] and sha(cache_path) == c['cache_sha256']
    model = XGBClassifier()
    model.load_model(model_path)
    b = model.get_booster()
    attrs = {'best_iteration': int(model.best_iteration), 'prediction_iteration_end': int(model.best_iteration) + 1, 'physical_boosted_rounds': int(b.num_boosted_rounds()), 'physical_tree_count': len(b.get_dump()), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist()}
    details = []
    with np.load(cache_path, allow_pickle=False) as z:
        for city in c['targets']:
            assert city in ['Chengdu', 'Hangzhou']
            x = z[f'{city}_x']
            old = z[f'{city}_probability']
            assert hashlib.sha256(x.tobytes()).hexdigest() == c['input_sha256'][city]
            new = model.predict_proba(x)
            identical = new.shape == old.shape and new.dtype == old.dtype and (new.tobytes() == old.tobytes())
            details.append({'target_city': city, 'samples': len(x), 'bitwise_identical': identical, 'probability_max_abs_error': float(np.abs(new.astype(np.float64) - old.astype(np.float64)).max())})
    passed = attrs == c['model_attributes'] and all((r['bitwise_identical'] for r in details))
    result = {'status': 'PASS' if passed else 'FAIL', 'new_process': True, 'model_attributes': attrs, 'targets': details, 'fit_calls': 0, 'model_sha256_unchanged': sha(model_path) == c['model_sha256']}
    with (OUT / 'MODEL_RELOAD_AUDIT.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
    return 0 if passed else 2
if __name__ == '__main__':
    sys.exit(main())
