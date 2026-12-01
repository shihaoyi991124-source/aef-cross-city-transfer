# Project research code; see LICENSE and provenance/source_map.csv.
"""FTW Phase B shared helpers. Imports do not fit or evaluate any model."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any
import ast, ctypes, gc, hashlib, importlib.metadata, json, math, os, platform, shutil, stat, sys, time, traceback
import warnings as py_warnings
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn.metrics as skm
from sklearn.exceptions import ConvergenceWarning
import xgboost
from xgboost import XGBClassifier
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_fort_worth_phase_b_v1'
A = ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1'
FTW = ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_stage09a2_v1'
SEEDS = list(range(20261008, 20261013))
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
FEATURES = [f'A{i:02d}_{y}' for y in [2020, 2022, 2024] for i in range(64)]

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)) and (not math.isfinite(v)):
        return '__NaN__' if math.isnan(v) else str(v)
    if isinstance(v, np.generic):
        return v.item()
    return v

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=2, allow_nan=False)

def csvout(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')

def idsha(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()

def arrsha(x):
    return hashlib.sha256(x.tobytes(order='C')).hexdigest()

def event(name, **kw):
    row = {'at': now(), 'event': name, **kw}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(row), ensure_ascii=False) + '\n')
    print(json.dumps(clean(row)), flush=True)

def verify_originals():
    original = load(OUT / 'PROTECTED_ORIGINAL_FILES_BEFORE.json')
    for p, h in original.items():
        assert sha(p).lower() == h.lower(), p
    gate = load(OUT / 'LABEL_GATE_RESULT.json')
    assert gate['status'] == 'PASS'
    assert sha(gate['label_path']) == gate['label_sha256']
    assert sha(OUT / 'FTW_LABELS_ALIGNED_FROZEN_ROW_ORDER.parquet') == gate['aligned_labels_sha256']
    return len(original)

def environment():
    expected = load(A / 'METHOD_EXECUTION_CONTRACT.json')['environment']
    current = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {k: importlib.metadata.version(k) for k in expected['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert current == expected
    current.update({'platform': platform.platform(), 'cpu_logical': os.cpu_count(), 'thread_environment': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}})
    return current

def resources():

    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ['total', 'available', 'p1', 'p2', 'v1', 'v2', 'x']]
    m = M()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    disk = shutil.disk_usage(ROOT).free
    return {'at': now(), 'available_ram_bytes': m.available, 'free_disk_bytes': disk, 'minimum_ram': 2 * 2 ** 30, 'minimum_disk': 5 * 2 ** 30, 'PASS': m.available >= 2 * 2 ** 30 and disk >= 5 * 2 ** 30}

def helpers():
    code = (ROOT / 'scripts/02_baseline_experiment.py').read_text(encoding='utf-8')
    functions = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name in ['make_model', 'fit_model']]
    assert len(functions) == 2
    ns = {'np': np, 'Any': Any, 'XGBClassifier': XGBClassifier, 'time': time, 'py_warnings': py_warnings, 'ConvergenceWarning': ConvergenceWarning}
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'ORIGINAL_STAGE03_XGB_MAKE_FIT', 'exec'), ns)
    return (ns['make_model'], ns['fit_model'])

def metric_helper():
    code = (ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1/run_frozen_inference.py').read_text(encoding='utf-8')
    fn = next((n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == 'metrics'))
    ns = {'np': np, 'skm': skm}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'UNCHANGED_POINT_NATIVE_METRICS', 'exec'), ns)
    return ns['metrics']

def data():
    cfg = load(FTW / 'FORT_WORTH_PHASE_A_INPUT_CONFIG_LABEL_BLIND.json')
    assert cfg['seeds'] == SEEDS and cfg['model_features'] == FEATURES
    ids = load(FTW / 'MODEL_INPUT_ROW_ORDER.json')
    x = np.load(cfg['matrix_path'], mmap_mode='r', allow_pickle=False)
    assert x.shape == (18000, 192) and x.dtype == np.float32 and np.isfinite(x).all()
    labels = pd.read_parquet(OUT / 'FTW_LABELS_ALIGNED_FROZEN_ROW_ORDER.parquet')
    assert labels.src_id.tolist() == ids
    y = labels['class'].to_numpy(np.int64)
    assert np.bincount(y, minlength=3).tolist() == [6000] * 3
    meta = pd.read_parquet(A / 'ALL18K_SCHEME_B_FROZEN_WEIGHTS.parquet')
    assert meta.src_id.tolist() == ids
    blocks = pd.read_parquet(FTW / 'FortWorth_SAMPLE_SPLITS_LABEL_BLIND.parquet')
    ix = {}
    for seed in SEEDS:
        part = blocks.loc[blocks.seed == seed]
        assert part.src_id.tolist() == ids
        assert part.groupby('block_id')['split'].nunique().max() == 1 and part.groupby('reported_native_union_group_id')['split'].nunique().max() == 1
        ix[seed] = {s: np.flatnonzero(part['split'].eq(s).to_numpy()) for s in ['train', 'validation', 'test']}
        assert sorted(np.concatenate(list(ix[seed].values())).tolist()) == list(range(18000))
        assert ix[seed]['test'].tolist() == cfg['test_indices_by_seed'][str(seed)]
    return (cfg, ids, x, y, meta, ix, blocks)

def lock_contract():
    verify_originals()
    env = environment()
    cfg, ids, x, y, meta, ix, blocks = data()
    stage = load(ROOT / 'config.json')['stage_03']
    expected = {'n_estimators': 400, 'max_depth': 6, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'min_child_weight': 1.0, 'reg_lambda': 1.0, 'early_stopping_rounds': 30, 'tree_method': 'hist', 'n_jobs': 4}
    assert stage['models']['XGBoost'] == expected and stage['random_seeds'] == SEEDS
    tasks = []
    counts = []
    for seed in SEEDS:
        task = {'seed': seed, 'parameters': expected, 'partitions': {}}
        for subset, idx in ix[seed].items():
            b = blocks.loc[blocks.seed == seed].iloc[idx].block_id.nunique()
            c = np.bincount(y[idx], minlength=3).tolist()
            if subset in ['train', 'validation']:
                assert all((k > 0 for k in c)), 'Cannot change split to repair absent fitting classes'
            task['partitions'][subset] = {'samples': len(idx), 'blocks': b, 'class_counts': c, 'ordered_ID_sha256': idsha([ids[i] for i in idx]), 'matrix_sha256': arrsha(x[idx]), 'class_sha256': arrsha(y[idx])}
            counts.append({'seed': seed, 'split': subset, 'samples': len(idx), 'blocks': b, 'class0': c[0], 'class1': c[1], 'class2': c[2]})
        tasks.append(task)
    csvout('FROZEN_SPLIT_CLASS_COUNTS.csv', counts)
    code_files = ['common.py', '01_LABEL_GATE_AND_REVEAL.py', '02_TRAIN_LOCAL_REFERENCES.py', '03_RELOAD_LOCAL_REFERENCE.py', '04_EVALUATE_AND_REPORT.py']
    contract = {'locked_at': now(), 'authorization': 'Five FTW local reference fits and evaluation of frozen PhaseA outputs only; no source/pool reruns or risk refit.', 'phase_A_manifest_sha256': sha(A / 'FTW_PHASE_A_FREEZE_MANIFEST.json'), 'label_gate': load(OUT / 'LABEL_GATE_RESULT.json'), 'phase_A_contract': load(A / 'METHOD_EXECUTION_CONTRACT.json'), 'exact_xgboost_parameters': expected, 'fit_rule': 'Only train fit, validation-only early stopping, no sample weights; no train+validation refit; test only after model serialized', 'evaluation_rule': 'Same seed and ordered test IDs for every method; class order[0,1,2], zero_division=0; original frozen point and 1/native_group_size sensitivity weights; all methods and signs retained', 'risk_validation': 'Read frozen PhaseA R1/R4 gap predictions unchanged; compare to unweighted mean of five paired actual Macro gaps; no entropy/PCD recalculation, calibration, clipping, method selection or threshold change', 'future_sensitivity': 'Same predictions; both sides weighted equally; primary R1/R4 predictors unchanged. Weighted-gap risk diagnostic is explicitly secondary.', 'source_and_target_prediction_restriction': 'Never predict with PhaseA single/pool/ensemble again; only five newly fitted local models predict and independently reload', 'environment': env, 'tasks': tasks, 'code_sha256': {str(OUT / n): sha(OUT / n) for n in code_files}, 'original_helper_sha256': sha(ROOT / 'scripts/02_baseline_experiment.py'), 'Johannesburg_comparison': 'Read previously saved method and R4 statistics descriptively after current results; never use them for fitting or metric selection', 'no_manuscript_or_frozen_experiment_modifications': True}
    save(OUT / 'PHASE_B_EXECUTION_CONTRACT.json', contract)
    (OUT / 'PHASE_B_EXECUTION_CONTRACT.json').chmod(stat.S_IREAD)
    return contract
