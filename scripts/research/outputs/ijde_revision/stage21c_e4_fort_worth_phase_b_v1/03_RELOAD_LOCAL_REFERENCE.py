# Project research code; see LICENSE and provenance/source_map.csv.
"""Independent reload: only the NEW local model, never frozen source inference."""
import os
from common import *

def main(seed):
    verify_originals()
    environment()
    folder = OUT / 'models' / f'seed{seed}'
    rec = load(folder / 'FIT_RECEIPT.json')
    assert sha(folder / 'model.ubj') == rec['model_sha256']
    cfg, ids, x, y, meta, ix, blocks = data()
    old = pd.read_parquet(folder / 'TEST_PREDICTIONS.parquet')
    test = ix[seed]['test']
    assert old.sample_id.tolist() == [ids[i] for i in test]
    model = XGBClassifier()
    model.load_model(folder / 'model.ubj')
    assert model.best_iteration == rec['best_iteration'] and model.classes_.tolist() == [0, 1, 2] and (model.n_features_in_ == 192)
    new = model.predict_proba(x[test], iteration_range=(0, int(model.best_iteration) + 1))
    expected = old[['prob_class0', 'prob_class1', 'prob_class2']].to_numpy(np.float32)
    exact = new.dtype == expected.dtype and new.shape == expected.shape and (new.tobytes() == expected.tobytes())
    save(folder / 'RELOAD_AUDIT.json', {'status': 'PASS' if exact else 'FAIL', 'independent_process': True, 'samples': len(test), 'bitwise_identical': exact, 'max_abs_difference': float(np.abs(new.astype(float) - expected.astype(float)).max()), 'fit_calls': 0, 'prediction_calls': 1, 'model_sha256_unchanged': sha(folder / 'model.ubj') == rec['model_sha256']})
    assert exact
    print(json.dumps({'seed': seed, 'reload': 'PASS'}))
if __name__ == '__main__':
    main(int(sys.argv[1]))
