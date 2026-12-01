# Project research code; see LICENSE and provenance/source_map.csv.
"""Shared R3 audit/loader primitives; no training at import, no legacy main."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast, ctypes, gc, gzip, hashlib, importlib.metadata, importlib.util, json, math, os, platform, shutil, sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost
from threadpoolctl import threadpool_info
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_r3'
R1 = ROOT / 'docs/ijde_revision/stage21c_e4_r1'
R2 = ROOT / 'outputs/ijde_revision/stage21c_e4_r2'
CITIES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
SEEDS = list(range(20261008, 20261013))
REUSED = ('Shenzhen', 20261008)
KEYS = [(c, s) for c in CITIES for s in SEEDS if (c, s) != REUSED]
FEATURES = [f'A{i:02d}_{y}' for y in (2020, 2022, 2024) for i in range(64)]
TARGETS = ['Chengdu', 'Hangzhou']
GATES = {'probability_max_abs_error': 1e-07, 'probability_mean_abs_error': 1e-08, 'prediction_agreement_fraction': 1.0, 'per_sample_entropy_max_abs_error': 1e-06, 'mean_entropy_abs_error': 1e-07, 'macro_expansion_f1_abs_error_vs_10dp_archive': 5e-10, 'confusion_matrix_count_mismatches': 0, 'reload_probability_bitwise_equal': True}
XGB = {'n_estimators': 400, 'max_depth': 6, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'min_child_weight': 1.0, 'reg_lambda': 1.0, 'early_stopping_rounds': 30, 'tree_method': 'hist', 'n_jobs': 4}
CRITICAL = ['config.json', 'data/processed/FiveCity_AEF_195D.parquet', 'data/processed/external/Chengdu_External_AEF_195D.parquet', 'data/processed/external/Hangzhou_External_AEF_195D.parquet', 'scripts/02_baseline_experiment.py', 'scripts/07_multicity_transfer_matrix.py', 'scripts/09b_phaseA_freeze_external_predictions.py', 'outputs/tables/stage07_spatial_splits.csv', 'outputs/tables/stage07_same_city_runs.csv', 'outputs/tables/stage09b_external_block_splits.csv', 'outputs/tables/stage09b_external_single_source.csv', 'outputs/frozen_external/stage09b_external_sample_predictions.parquet']

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def arrsha(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()

def idsha(a, sort=False):
    return hashlib.sha256('\n'.join(sorted(map(str, a)) if sort else map(str, a)).encode()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def clean(v):
    if isinstance(v, (float, np.floating)) and (not math.isfinite(v)):
        return '__float_nan__' if math.isnan(v) else str(v)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v

def save(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(v), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def event(path, name, **kw):
    obj = {'at': now(), 'event': name, **kw}
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(obj), ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(clean(obj), ensure_ascii=True), flush=True)

def keyname(c, s):
    return f'{c}__{s}'

def resources():

    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ('total', 'avail', 'p1', 'p2', 'p3', 'p4', 'p5')]
    m = M()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free = shutil.disk_usage(ROOT).free
    return {'checked_at': now(), 'available_ram_bytes': m.avail, 'free_disk_bytes': free, 'ram_gate_bytes': 2 * 2 ** 30, 'disk_gate_bytes': 5 * 2 ** 30, 'passed': m.avail >= 2 * 2 ** 30 and free >= 5 * 2 ** 30}

def environment():
    dll = Path(xgboost.__file__).parent / 'lib/xgboost.dll'
    return {'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(), 'packages': {p: importlib.metadata.version(p) for p in ('xgboost', 'numpy', 'pandas', 'pyarrow', 'scikit-learn', 'scipy')}, 'xgboost_dll_sha256': sha(dll), 'cpu_logical': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}, 'threadpool_info': threadpool_info()}

def check_environment(env):
    r2 = load(R2 / 'MODEL_AND_ENVIRONMENT_MANIFEST.json')['execution_environment']
    for field in ('python', 'executable', 'packages', 'xgboost_dll_sha256', 'thread_environment'):
        assert env[field] == r2[field], field
    cfg = load(ROOT / 'config.json')['stage_03']
    assert cfg['models']['XGBoost'] == XGB and cfg['random_seeds'] == SEEDS
    return cfg

def helper():
    spec = importlib.util.spec_from_file_location('original_stage03_for_r3', ROOT / 'scripts/02_baseline_experiment.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
_r2_ast = ast.parse((R2 / 'RUN_PILOT.py').read_text(encoding='utf-8'))
_reader = next((n for n in _r2_ast.body if isinstance(n, ast.FunctionDef) and n.name == 'read_selected_rows'))
exec(compile(ast.Module(body=[_reader], type_ignores=[]), str(R2 / 'RUN_PILOT.py'), 'exec'), globals())
READER_AST_SHA256 = hashlib.sha256(ast.dump(_reader, include_attributes=False).encode()).hexdigest()

def source_data(city):
    frame = read_selected_rows(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', ['sample_id', 'city', 'class', 'block_id'] + FEATURES, lambda f: f.city == city)
    x = frame[FEATURES].to_numpy(np.float32, copy=False)
    y = frame['class'].to_numpy(np.int64, copy=False)
    meta = frame[['sample_id', 'city', 'class', 'block_id']].copy()
    del frame
    gc.collect()
    pa.default_memory_pool().release_unused()
    assert x.shape == (18000, 192) and np.isfinite(x).all() and (np.bincount(y, minlength=3).tolist() == [6000] * 3)
    return (meta, x, y)

def source_split(city, seed, frame, x, y):
    table = pd.read_csv(ROOT / 'outputs/tables/stage07_spatial_splits.csv', dtype={'block_id': str})
    rows = table.loc[(table.city == city) & (table.seed == seed)]
    groups = {n: np.flatnonzero(frame.block_id.astype(str).isin(set(rows.loc[rows.split == n, 'block_id'])).to_numpy()) for n in ('train', 'validation', 'test')}
    union = np.concatenate(list(groups.values()))
    assert len(union) == len(np.unique(union)) == 18000
    definition = next((r for r in load(R1 / 'evidence/ALL_25_SOURCE_DEFINITIONS.json')['models'] if r['city'] == city and r['seed'] == seed))
    for n, idx in groups.items():
        r = definition['partitions'][n]
        assert len(idx) == r['rows'] and frame.iloc[idx].block_id.nunique() == r['blocks']
        assert arrsha(idx.astype(np.int64)) == r['index_sha256'] and arrsha(x[idx]) == r['float32_matrix_sha256']
        assert arrsha(y[idx]) == r['int64_label_sha256'] and idsha(frame.iloc[idx].sample_id) == r['ordered_sample_id_sha256']
        assert idsha(frame.iloc[idx].sample_id, True) == r['sorted_sample_id_sha256']
        assert np.bincount(y[idx], minlength=3).tolist() == r['class_counts'] and all(np.bincount(y[idx], minlength=3) > 0)
    return (groups, definition)

def target_data(city, seed):
    splits = pd.read_csv(ROOT / 'outputs/tables/stage09b_external_block_splits.csv', dtype={'block_id': str})
    rows = splits.loc[(splits.city == city) & (splits.seed == seed)]
    block_sets = [set(rows.loc[rows.split == n, 'block_id']) for n in ('train', 'validation', 'test')]
    assert not (block_sets[0] & block_sets[1] or block_sets[0] & block_sets[2] or block_sets[1] & block_sets[2])
    frame = read_selected_rows(ROOT / f'data/processed/external/{city}_External_AEF_195D.parquet', ['sample_id', 'city', 'block_id'] + FEATURES, lambda f: f.block_id.isin(block_sets[2]))
    x = frame[FEATURES].to_numpy(np.float32, copy=False)
    meta = frame[['sample_id', 'city', 'block_id']].copy()
    info = {'target_city': city, 'seed': seed, 'samples': len(meta), 'blocks': len(block_sets[2]), 'matrix_sha256': arrsha(x), 'ordered_sample_id_sha256': idsha(meta.sample_id), 'sorted_sample_id_sha256': idsha(meta.sample_id, True)}
    del frame
    gc.collect()
    pa.default_memory_pool().release_unused()
    assert x.shape == (len(meta), 192) and np.isfinite(x).all() and (not meta.sample_id.duplicated().any())
    return (meta, x, info)

def attributes(model):
    configuration = json.loads(model.get_booster().save_config())
    return {'best_iteration': int(model.best_iteration), 'best_rounds': int(model.best_iteration) + 1, 'num_boosted_rounds': int(model.get_booster().num_boosted_rounds()), 'num_trees': int(configuration['learner']['gradient_booster']['gbtree_model_param']['num_trees']), 'n_features_in': int(model.n_features_in_), 'classes': model.classes_.astype(int).tolist()}

def verify_protocol():
    protocol = load(OUT / 'R3_FROZEN_PROTOCOL.json')
    assert protocol['gates'] == GATES and protocol['xgb_explicit_config'] == XGB
    assert protocol['new_keys'] == [[c, s] for c, s in KEYS]
    for n, h in protocol['critical_input_hashes'].items():
        assert sha(ROOT / n) == h, n
    for n, h in protocol['execution_code_hashes'].items():
        assert sha(OUT / n) == h, n
    assert sha(R2 / 'models/Shenzhen__seed20261008__reconstructed.ubj') == protocol['r2_model_sha256']
    return protocol
