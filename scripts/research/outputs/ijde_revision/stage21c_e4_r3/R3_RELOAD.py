# Project research code; see LICENSE and provenance/source_map.csv.
"""Independent clean-process native reload for one R3 model; NEVER fits."""
import os
from pathlib import Path
import hashlib, json, sys
import numpy as np
from xgboost import XGBClassifier

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    contract_path = Path(sys.argv[1]).resolve()
    folder = contract_path.parent
    c = json.loads(contract_path.read_text(encoding='utf-8'))
    model_path = Path(c['model_path'])
    cache_path = folder / 'reload_cache.npz'
    assert sha(model_path) == c['model_sha256'] and sha(cache_path) == c['cache_sha256']
    model = XGBClassifier()
    model.load_model(model_path)
    details = []
    with np.load(cache_path, allow_pickle=False) as z:
        for target in ['Chengdu', 'Hangzhou', 'source_test']:
            x = z[target + '_x']
            old = z[target + '_p']
            assert hashlib.sha256(x.tobytes()).hexdigest() == c['matrix_hashes'][target]
            new = model.predict_proba(x)
            exact = new.dtype == old.dtype and new.shape == old.shape and (new.tobytes() == old.tobytes())
            details.append({'target': target, 'samples': len(x), 'dtype': str(new.dtype), 'bitwise_equal': exact, 'max_abs_error': float(np.max(np.abs(new.astype(float) - old.astype(float))))})
    cfg = json.loads(model.get_booster().save_config())
    attrs = {'best_iteration': int(model.best_iteration), 'best_rounds': int(model.best_iteration) + 1, 'num_boosted_rounds': int(model.get_booster().num_boosted_rounds()), 'num_trees': int(cfg['learner']['gradient_booster']['gbtree_model_param']['num_trees']), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist()}
    passed = all((r['bitwise_equal'] for r in details)) and attrs == c['model_attributes']
    r = {'status': 'PASS' if passed else 'FAIL', 'clean_process': True, 'source_city': c['city'], 'seed': c['seed'], 'model_sha256': sha(model_path), 'model_attributes': attrs, 'details': details, 'fit_calls': 0}
    (folder / 'reload_result.json').write_text(json.dumps(r, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'city': c['city'], 'seed': c['seed'], 'reload': r['status']}))
    return 0 if passed else 2
if __name__ == '__main__':
    sys.exit(main())
