# Project research code; see LICENSE and provenance/source_map.csv.
"""Clean-process reload of the SINGLE newly reconstructed model; NEVER fits."""
import os
from pathlib import Path
import hashlib, json, sys
import numpy as np
from xgboost import XGBClassifier
OUT = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    contract = json.loads((OUT / 'RELOAD_CONTRACT.json').read_text(encoding='utf-8'))
    model_path = OUT / contract['model_file']
    cache_path = OUT / contract['cache_file']
    assert OUT == model_path.resolve().parent.parent and cache_path.resolve().parent == OUT
    assert sha(model_path) == contract['model_sha256'] and sha(cache_path) == contract['cache_sha256']
    model = XGBClassifier()
    model.load_model(model_path)
    details = []
    with np.load(cache_path, allow_pickle=False) as z:
        for target in ['Chengdu', 'Hangzhou', 'Shenzhen_test']:
            x = z[target + '_x']
            expected = z[target + '_probability']
            assert hashlib.sha256(x.tobytes()).hexdigest() == contract['input_matrix_sha256'][target]
            probability = model.predict_proba(x)
            bitwise = probability.shape == expected.shape and probability.dtype == expected.dtype and (probability.tobytes() == expected.tobytes())
            details.append({'target': target, 'samples': len(x), 'probability_dtype': str(probability.dtype), 'bitwise_equal': bitwise, 'max_abs_error': float(np.max(np.abs(probability.astype(np.float64) - expected.astype(np.float64))))})
    attrs = {'best_iteration': int(model.best_iteration), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist(), 'num_boosted_rounds': int(model.get_booster().num_boosted_rounds())}
    passed = all((r['bitwise_equal'] for r in details)) and attrs == contract['model_attributes']
    result = {'status': 'PASS' if passed else 'FAIL', 'clean_process': True, 'model_sha256': sha(model_path), 'model_attributes': attrs, 'details': details, 'fit_calls': 0, 'historical_original_model_bytes_available': False}
    (OUT / 'MODEL_RELOAD_RESULT.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'reload_status': result['status'], 'best_iteration': attrs['best_iteration'], 'fit_calls': 0}))
    return 0 if passed else 2
if __name__ == '__main__':
    sys.exit(main())
