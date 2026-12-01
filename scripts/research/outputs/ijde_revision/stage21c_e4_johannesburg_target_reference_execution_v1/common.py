# Project research code; see LICENSE and provenance/source_map.csv.
"""Shared bounded helpers. Import performs no data access, fitting or inference."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from typing import Any
import ast, csv, ctypes, gc, hashlib, importlib.metadata, json, math, os, platform, shutil, sys, time, traceback
import warnings as py_warnings
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn.metrics as skm
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier
import xgboost
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_target_reference_execution_v1'
BASE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
INFER = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1'
PLAN = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_target_reference_plan_v1'
SEEDS = list(range(20261008, 20261013))
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
FEATURES = [f'A{i:02d}_{year}' for year in [2020, 2022, 2024] for i in range(64)]
SCRIPTS = ['common.py', 'freeze_r4.py', 'train_reference.py', 'reload_reference.py', 'evaluate_results.py', 'run_all.py']

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def clean(v):
    if isinstance(v, (float, np.floating)) and (not math.isfinite(v)):
        return '__NaN__' if math.isnan(v) else str(v)
    if isinstance(v, dict):
        return {k: clean(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(a) for a in v]
    if isinstance(v, np.generic):
        return v.item()
    return v

def save(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(clean(v), f, ensure_ascii=False, indent=2, allow_nan=False)

def text(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        f.write(v)

def csv_read(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))

def csv_save(p, rows):
    with Path(p).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def idsha(ids, sort=False):
    s = sorted(map(str, ids)) if sort else list(map(str, ids))
    return hashlib.sha256('\n'.join(s).encode()).hexdigest()

def event(name, **details):
    v = {'at_utc': now(), 'event': name, **details}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(v), ensure_ascii=False) + '\n')
    print(json.dumps(clean(v), ensure_ascii=False), flush=True)

def resources():

    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ['total', 'avail', 'p1', 'p2', 'p3', 'p4', 'p5']]
    m = M()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free = shutil.disk_usage(ROOT).free
    return {'checked_at_utc': now(), 'available_ram_bytes': m.avail, 'free_disk_bytes': free, 'min_ram_bytes': 2 * 2 ** 30, 'min_disk_bytes': 5 * 2 ** 30, 'pass': m.avail >= 2 * 2 ** 30 and free >= 5 * 2 ** 30}

def environment():
    expected = load(PLAN / 'FIVE_TARGET_REFERENCE_TRAINING_TASKS.json')['execution_environment']
    current = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {p: importlib.metadata.version(p) for p in expected['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert all((current[k] == expected[k] for k in current)), 'Pinned environment changed'
    current.update({'platform': platform.platform(), 'cpu_logical': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}})
    return current

def verify_risk():
    h = load(OUT / 'risk/R4_FROZEN_SHA256.json')
    assert all((sha(Path(p)) == v for p, v in h.items())), 'Immutable R4 file changed'
    m = load(OUT / 'risk/R4_FREEZE_MANIFEST.json')
    assert all((sha(Path(p)) == v for p, v in m['input_sha256'].items())), 'R4 input changed'
    assert all((sha(Path(p)) == v for p, v in m['execution_code_sha256'].items())), 'Execution code changed after risk freeze'
    return m

def data(seed):
    cfg = load(BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    assert cfg['model_feature_columns'] == FEATURES and cfg['seeds'] == SEEDS
    names = ['Johannesburg_AEF192_WITH_METADATA.parquet', 'Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy', 'MODEL_INPUT_ROW_ORDER.json', 'MODEL_FEATURE_ORDER_192.json', 'Johannesburg_BLOCK_SPLITS_FROZEN.csv']
    assert all((sha(BASE / n) == cfg['artifact_sha256'][n] for n in names))
    meta = pq.read_table(cfg['master_path'], columns=['sample_id', 'class', 'label', 'block_id', 'native_group_id', 'native_equal_weight']).to_pydict()
    ids = load(BASE / 'MODEL_INPUT_ROW_ORDER.json')
    assert meta['sample_id'] == ids and meta['class'] == meta['label']
    x = np.load(cfg['matrix_path'], mmap_mode='r', allow_pickle=False)
    assert x.shape == (18000, 192) and x.dtype == np.float32 and np.isfinite(x).all()
    y = np.array(meta['class'], dtype=np.int64)
    w = np.array(meta['native_equal_weight'], np.float64)
    mapping = {r['block_id']: r['split'] for r in csv_read(BASE / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv') if int(r['seed']) == seed}
    assert len(mapping) == 454 and set(mapping) == set(meta['block_id'])
    groups = {}
    for i, gid in enumerate(meta['native_group_id']):
        part = mapping[meta['block_id'][i]]
        groups.setdefault(gid, part)
        assert groups[gid] == part
    ix = {s: np.array([i for i, b in enumerate(meta['block_id']) if mapping[b] == s], dtype=np.int64) for s in ['train', 'validation', 'test']}
    assert sorted(np.concatenate(list(ix.values())).tolist()) == list(range(18000))
    assert ix['test'].tolist() == cfg['test_indices_by_seed'][str(seed)]
    task = next((t for t in load(PLAN / 'FIVE_TARGET_REFERENCE_TRAINING_TASKS.json')['tasks'] if t['seed'] == seed))
    for part, idx in ix.items():
        c = np.bincount(y[idx], minlength=3).tolist()
        r = task['partitions'][part]
        assert len(idx) == r['samples'] and c == r['class_counts'] and all((a > 0 for a in c))
        assert idsha([ids[i] for i in idx]) == r['ordered_id_sha256']
        assert idsha([ids[i] for i in idx], True).upper() == r['sorted_id_sha256_stage09b']
        assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest() == r['original_row_index_int64_le_sha256']
    return (cfg, meta, ids, x, y, w, ix, task)

def original_helpers():
    source = (ROOT / 'scripts/02_baseline_experiment.py').read_text(encoding='utf-8')
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in ['make_model', 'fit_model']]
    assert len(functions) == 2
    namespace = {'Any': Any, 'np': np, 'XGBClassifier': XGBClassifier, 'time': time, 'py_warnings': py_warnings, 'ConvergenceWarning': ConvergenceWarning}
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'EXACT_ORIGINAL_MAKE_AND_FIT_ONLY', 'exec'), namespace)
    return (namespace['make_model'], namespace['fit_model'])

def original_metrics():
    source = (INFER / 'run_frozen_inference.py').read_text(encoding='utf-8')
    fn = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'metrics'))
    namespace = {'np': np, 'skm': skm}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'SAME_FROZEN_SOURCE_METRICS', 'exec'), namespace)
    return namespace['metrics']
