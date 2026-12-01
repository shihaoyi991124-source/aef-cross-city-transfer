# Project research code; see LICENSE and provenance/source_map.csv.
"""Fresh-process model reload and bitwise prediction check; never fits."""
import os
from common import *

def main(seed):
    verify_risk()
    environment()
    folder = OUT / 'models' / f'seed{seed}'
    receipt = load(folder / 'FIT_RECEIPT.json')
    assert sha(folder / 'model.ubj') == receipt['model_sha256']
    cfg, meta, ids, x, y, w, ix, task = data(seed)
    saved = pq.read_table(folder / 'TEST_PREDICTIONS.parquet').to_pydict()
    assert saved['sample_id'] == [ids[i] for i in ix['test']]
    old = np.column_stack([np.array(saved[f'prob_class{k}'], np.float32) for k in range(3)])
    model = XGBClassifier()
    model.load_model(folder / 'model.ubj')
    assert model.best_iteration == receipt['best_iteration'] and model.classes_.tolist() == [0, 1, 2]
    new = model.predict_proba(x[ix['test']], iteration_range=(0, int(model.best_iteration) + 1))
    exact = new.dtype == old.dtype and new.shape == old.shape and (new.tobytes() == old.tobytes())
    save(folder / 'RELOAD_AUDIT.json', {'status': 'PASS' if exact else 'FAIL', 'independent_process': True, 'seed': seed, 'probability_bitwise_identical': exact, 'max_absolute_probability_difference': float(np.max(np.abs(new.astype(float) - old.astype(float)))), 'samples': len(new), 'model_sha256': sha(folder / 'model.ubj'), 'fit_calls': 0, 'prediction_calls': 1})
    assert exact, 'Reload prediction mismatch'
    print(json.dumps({'reload': 'PASS', 'seed': seed}))
if __name__ == '__main__':
    main(int(sys.argv[1]))
