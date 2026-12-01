# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage20C-2: pre-registered development-only equal-total-budget pooled control."""
from __future__ import annotations
import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'outputs' / 'tables'
CHECKPOINTS = TABLES / 'stage20c2_checkpoints'
PROTOCOL = ROOT / 'docs' / 'retargeting' / 'STAGE20C2_PRE_RUN_PROTOCOL.md'
SELECTED = TABLES / 'stage20c2_selected_blocks.csv'
MANIFEST = CHECKPOINTS / 'selection_manifest.json'
RUNS = TABLES / 'stage20c2_equal_budget_runs.csv'
SUMMARY = TABLES / 'stage20c2_equal_budget_summary.csv'
AUDIT = TABLES / 'stage20c2_comparator_audit.csv'
CITIES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
SEEDS = [20261008, 20261009, 20261010, 20261011, 20261012]
PARTITIONS = ['train', 'validation']
FEATURES = [f'A{i:02d}_{year}' for year in (2020, 2022, 2024) for i in range(64)]
FORBIDDEN = {'city', 'sample_id', 'block_id', 'block_x', 'block_y', 'longitude', 'latitude', 'utm_x', 'utm_y', 'class', 'D_20_22', 'D_22_24', 'D_20_24'}
EXPECTED_HASHES = {'data/processed/FiveCity_AEF_195D.parquet': 'c68147608896e9cf0a522625496872e7540afbe959ff665e8efbd08a7a7d9fae', 'config.json': '67c6ac3fd61ad341718042f7187ade6719faabc02b1eb18e7ab8f7431a88bdee', 'scripts/02_baseline_experiment.py': '315a206322cc863bf17e45496c391eb9c080ba84b0670c3de173b1337eed3b40', 'scripts/07_multicity_transfer_matrix.py': '20b0b57914cba4e82ca5cc830507b0c99edf04d8e1ab1501e26d450df8dbde8d', 'scripts/08_label_free_transfer_risk.py': '79affe44ee661693569785bff20e108696ad67393a04f84dfdf8a9a9597d7b56', 'outputs/tables/stage07_spatial_splits.csv': '372ae6a17ba414f00f7fd20a13d14206081698bc457c5291414962153c6da47b', 'outputs/tables/stage07_cross_city_runs.csv': 'fc3642f9bed6de5c5b7f9b1f8efa3b3ab9b71c30eb9f5d8714077dda34c577bf', 'outputs/tables/stage07_same_city_runs.csv': '5c8abf38da8a4466a4c7220fe91525bced143b66ecc5946127a46002dcca99f1', 'outputs/tables/stage08_multisource_runs.csv': '2cba0e57febcdc822c5b10a94ee5f5051816419392921f077004ec072979085a'}
EXPECTED_PROTOCOL_HASH = 'd647c68f680d075abe3fc8e9197ff4a614a83d13382a36e8d05e813cb7a42842'

def fail(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)

def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()

def index_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()

def sample_hash(ids: list[str]) -> str:
    return sha_text('\n'.join(sorted(ids)))

def atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def atomic_json(path: Path, obj: dict) -> None:
    atomic_bytes(path, (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))

def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format='%.10f').encode('utf-8-sig')

def write_new_or_verify(path: Path, content: bytes) -> None:
    if path.exists():
        fail(path.read_bytes() == content, f'Existing verified output differs; refusing overwrite: {path}')
    else:
        atomic_bytes(path, content)

def check_frozen_inputs() -> None:
    for rel, digest in EXPECTED_HASHES.items():
        path = ROOT / rel
        fail(path.is_file(), f'Missing frozen input: {path}')
        fail(sha_file(path) == digest, f'Frozen input changed: {path}')
    fail(sha_file(PROTOCOL) == EXPECTED_PROTOCOL_HASH, 'Pre-run protocol changed')
    fail(len(FEATURES) == 192 and (not FORBIDDEN.intersection(FEATURES)), 'Predictor list invalid')

def load_stage03():
    path = ROOT / 'scripts' / '02_baseline_experiment.py'
    spec = importlib.util.spec_from_file_location('stage03_baseline', path)
    fail(spec is not None and spec.loader is not None, 'Cannot load Stage03 helper')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def load_data() -> tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    fail(config['selected_multicity_cities'] == CITIES, 'City order changed')
    fail([int(v) for v in config['stage_03']['random_seeds']] == SEEDS, 'Seed list changed')
    fail(config['stage_03']['models']['XGBoost'] == {'n_estimators': 400, 'max_depth': 6, 'learning_rate': 0.08, 'subsample': 0.85, 'colsample_bytree': 0.85, 'min_child_weight': 1.0, 'reg_lambda': 1.0, 'early_stopping_rounds': 30, 'tree_method': 'hist', 'n_jobs': 4}, 'XGBoost settings changed')
    full = pd.read_parquet(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', engine='pyarrow')
    fail(full.shape == (90000, 205) and set(FEATURES).issubset(full.columns), 'Parquet shape/features changed')
    fail(not full.sample_id.duplicated().any() and (not full.isna().any().any()), 'Missing/duplicate input')
    frames = {c: full.loc[full.city == c].reset_index(drop=True) for c in CITIES}
    matrices = {c: frames[c][FEATURES].to_numpy(np.float32, copy=False) for c in CITIES}
    labels = {c: frames[c]['class'].to_numpy(np.int64, copy=False) for c in CITIES}
    for c in CITIES:
        fail(len(frames[c]) == 18000 and np.bincount(labels[c], minlength=3).tolist() == [6000] * 3, f'City/class count changed: {c}')
        fail(np.isfinite(matrices[c]).all(), f'Non-finite feature: {c}')
    split_table = pd.read_csv(ROOT / 'outputs/tables/stage07_spatial_splits.csv', dtype={'block_id': str})
    fail(len(split_table) == 42230 and (not split_table.duplicated(['city', 'seed', 'block_id']).any()), 'Split block inventory invalid')
    splits = {}
    for c in CITIES:
        blocks = frames[c].block_id.astype(str)
        actual = frames[c].groupby('block_id').agg(block_samples=('sample_id', 'size'), class0_samples=('class', lambda v: int((v == 0).sum())), class1_samples=('class', lambda v: int((v == 1).sum())), class2_samples=('class', lambda v: int((v == 2).sum()))).sort_index()
        for seed in SEEDS:
            part = split_table.loc[(split_table.city == c) & (split_table.seed == seed)]
            fail(set(part.split) == {'train', 'validation', 'test'}, f'Split partitions missing: {c},{seed}')
            merged = part.set_index('block_id')[['block_samples', 'class0_samples', 'class1_samples', 'class2_samples']]
            fail(merged.index.is_unique and merged.sort_index().equals(actual), f'Block counts differ from parquet: {c},{seed}')
            sets = {}
            for p in ('train', 'validation', 'test'):
                eligible = set(part.loc[part.split == p, 'block_id'])
                sets[p] = np.flatnonzero(blocks.isin(eligible).to_numpy())
            all_idx = np.concatenate(list(sets.values()))
            fail(len(all_idx) == 18000 and len(np.unique(all_idx)) == 18000, f'Split coverage/overlap: {c},{seed}')
            splits[c, seed] = sets
    a = pd.read_csv(ROOT / 'outputs/tables/stage07_cross_city_runs.csv')
    a = a.loc[(a.model == 'XGBoost') & (a.feature_set == 'AEF-192')].copy()
    same = pd.read_csv(ROOT / 'outputs/tables/stage07_same_city_runs.csv')
    same = same.loc[(same.model == 'XGBoost') & (same.feature_set == 'AEF-192')].copy()
    ctab = pd.read_csv(ROOT / 'outputs/tables/stage08_multisource_runs.csv')
    fail(len(a) == 100 and len(same) == 25 and (len(ctab) == 25), 'Frozen comparator row counts invalid')
    fail(not a.duplicated(['target_city', 'seed', 'source_city']).any(), 'A duplicate key')
    fail(not ctab.duplicated(['target_city', 'seed']).any(), 'C duplicate key')
    for target in CITIES:
        for seed in SEEDS:
            idx = splits[target, seed]['test']
            ih = index_hash(idx)
            sh = sample_hash(frames[target].iloc[idx].sample_id.astype(str).tolist())
            arows = a.loc[(a.target_city == target) & (a.seed == seed)]
            crow = ctab.loc[(ctab.target_city == target) & (ctab.seed == seed)]
            srow = same.loc[(same.target_city == target) & (same.seed == seed)]
            fail(len(arows) == 4 and len(crow) == 1 and (len(srow) == 1), f'Missing comparators: {target},{seed}')
            for item in [*arows.itertuples(index=False), crow.iloc[0], srow.iloc[0]]:
                fail(item.target_test_index_sha256 == ih and item.target_test_sample_id_sha256 == sh, f'Target-test hash mismatch: {target},{seed}')
                fail(int(item.target_test_samples) == len(idx), f'Target-test count mismatch: {target},{seed}')
            for ar in arows.itertuples(index=False):
                fail(int(ar.source_train_samples) == len(splits[ar.source_city, seed]['train']), 'A train budget mismatch')
                fail(int(ar.source_validation_samples) == len(splits[ar.source_city, seed]['validation']), 'A validation budget mismatch')
            source_cities = [x for x in CITIES if x != target]
            fail(int(crow.iloc[0].train_samples) == sum((len(splits[x, seed]['train']) for x in source_cities)), 'C train budget mismatch')
            fail(int(crow.iloc[0].validation_samples) == sum((len(splits[x, seed]['validation']) for x in source_cities)), 'C validation budget mismatch')
    return (frames, matrices, labels, a, ctab, split_table, splits, config)

def select_city_blocks(part: pd.DataFrame, target: str, seed: int, anchor: str, source: str, partition: str, quota: int) -> pd.DataFrame:
    part = part.sort_values('block_id').reset_index(drop=True)
    sizes = part.block_samples.to_numpy(np.int64)
    classes = part[['class0_samples', 'class1_samples', 'class2_samples']].to_numpy(np.int64)
    stream = f'stage20c2|{target}|{seed}|{anchor}|{source}|{partition}'
    rng_seed = int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(rng_seed)
    rank = np.empty(len(part), dtype=np.int64)
    rank[rng.permutation(len(part))] = np.arange(len(part))
    chosen = np.zeros(len(part), dtype=bool)
    count = 0
    by_class = np.zeros(3, dtype=np.int64)
    while abs(count - quota) > 8:
        new_count = count + sizes
        viable = ~chosen & (np.abs(new_count - quota) < abs(count - quota))
        if not viable.any():
            break
        new_class = by_class[None, :] + classes
        score = 10 * np.abs(new_class - quota / 3).sum(axis=1) + np.abs(quota - new_count)
        valid = np.flatnonzero(viable)
        best = valid[np.lexsort((rank[valid], score[valid]))[0]]
        chosen[best] = True
        count += int(sizes[best])
        by_class += classes[best]
    fail(chosen.any(), f'No selected blocks: {stream}')
    return part.loc[chosen].copy()

def make_plan(frames, a, ctab, split_table, splits):
    plans = {}
    rows = []
    block_hashes = {city: {str(block): (len(group), sample_hash(group.sample_id.astype(str).tolist())) for block, group in frame.groupby('block_id', sort=False)} for city, frame in frames.items()}
    for target in CITIES:
        for seed in SEEDS:
            for anchor in [x for x in CITIES if x != target]:
                key = f'{target}__{seed}__{anchor}'
                ar = a.loc[(a.target_city == target) & (a.seed == seed) & (a.source_city == anchor)].iloc[0]
                cr = ctab.loc[(ctab.target_city == target) & (ctab.seed == seed)].iloc[0]
                nominal = {'train': int(ar.source_train_samples), 'validation': int(ar.source_validation_samples)}
                selected = {}
                per_city = {}
                for partition in PARTITIONS:
                    remaining = nominal[partition]
                    city_blocks = {}
                    cities = [x for x in CITIES if x != target]
                    for j, source in enumerate(cities):
                        quota = (remaining + (len(cities) - j) // 2) // (len(cities) - j)
                        eligible = split_table.loc[(split_table.city == source) & (split_table.seed == seed) & (split_table.split == partition)]
                        chosen = select_city_blocks(eligible, target, seed, anchor, source, partition, quota)
                        count = int(chosen.block_samples.sum())
                        fail(count > 0 and abs(count - nominal[partition] / 4) <= 335, f'City budget gate: {key},{partition},{source}')
                        remaining -= count
                        city_blocks[source] = chosen.block_id.astype(str).tolist()
                        per_city[source, partition] = count
                        for row in chosen.itertuples(index=False):
                            block_count, block_hash = block_hashes[source][str(row.block_id)]
                            fail(block_count == int(row.block_samples), f'Block sample count mismatch: {row.block_id}')
                            rows.append({'run_id': key, 'target_city': target, 'seed': seed, 'anchor_source': anchor, 'partition': partition, 'source_city': source, 'block_id': str(row.block_id), 'block_samples': int(row.block_samples), 'class0_samples': int(row.class0_samples), 'class1_samples': int(row.class1_samples), 'class2_samples': int(row.class2_samples), 'block_sample_id_sha256': block_hash})
                    selected[partition] = city_blocks
                    realized = nominal[partition] - remaining
                    fail(-335 <= realized - nominal[partition] <= 335, f'Total {partition} budget gate: {key}')
                arrays = {}
                hashes = {}
                class_counts = {}
                for partition in PARTITIONS:
                    refs = []
                    all_ids = []
                    counts = np.zeros(3, dtype=np.int64)
                    for source in [x for x in CITIES if x != target]:
                        mask = frames[source].block_id.astype(str).isin(selected[partition][source]).to_numpy()
                        idx = np.flatnonzero(mask)
                        allowed = splits[source, seed][partition]
                        fail(np.isin(idx, allowed).all(), f'Wrong source partition: {key},{source},{partition}')
                        refs.append((source, idx))
                        all_ids.extend(frames[source].iloc[idx].sample_id.astype(str).tolist())
                        counts += np.bincount(frames[source].iloc[idx]['class'].to_numpy(int), minlength=3)
                        fail(len(idx) == per_city[source, partition], f'Selected count mismatch: {key},{source},{partition}')
                    fail(len(all_ids) == len(set(all_ids)), f'Duplicate sample: {key},{partition}')
                    total = len(all_ids)
                    fail(total > 0 and np.all(counts > 0), f'Class coverage: {key},{partition}')
                    shares = counts / total
                    lo, hi = (0.27, 0.4) if partition == 'train' else (0.2, 0.47)
                    fail(np.all((shares >= lo) & (shares <= hi)), f'Class composition gate: {key},{partition},{shares}')
                    arrays[partition] = refs
                    hashes[partition] = sample_hash(all_ids)
                    class_counts[partition] = counts.tolist()
                train_ids = {identifier for s, idx in arrays['train'] for identifier in frames[s].iloc[idx].sample_id.tolist()}
                val_ids = {identifier for s, idx in arrays['validation'] for identifier in frames[s].iloc[idx].sample_id.tolist()}
                fail(train_ids.isdisjoint(val_ids), f'Train/validation sample overlap: {key}')
                serial = {p: {s: sorted(selected[p][s]) for s in selected[p]} for p in PARTITIONS}
                selection_hash = sha_text(json.dumps(serial, sort_keys=True, separators=(',', ':')))
                plans[key] = {'target': target, 'seed': seed, 'anchor': anchor, 'nominal': nominal, 'selected': selected, 'arrays': arrays, 'hashes': hashes, 'class_counts': class_counts, 'per_city': per_city, 'selection_hash': selection_hash, 'a': ar.to_dict(), 'c': cr.to_dict()}
    fail(len(plans) == 100 and len(set(plans)) == 100, 'Expected 100 planned keys')
    selected_frame = pd.DataFrame(rows).sort_values(['run_id', 'partition', 'source_city', 'block_id']).reset_index(drop=True)
    fail(not selected_frame.duplicated(['run_id', 'partition', 'source_city', 'block_id']).any(), 'Duplicate selected block')
    return (plans, selected_frame)

def verify_or_create_manifest(selected_frame: pd.DataFrame, plans: dict, create: bool) -> dict:
    script_hash = sha_file(Path(__file__))
    data = csv_bytes(selected_frame)
    manifest = {'protocol_sha256': EXPECTED_PROTOCOL_HASH, 'script_sha256': script_hash, 'selected_blocks_sha256': hashlib.sha256(data).hexdigest(), 'input_sha256': EXPECTED_HASHES, 'run_selection_sha256': {k: v['selection_hash'] for k, v in plans.items()}, 'run_count': 100}
    if create:
        write_new_or_verify(SELECTED, data)
        write_new_or_verify(MANIFEST, (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode())
    else:
        fail(SELECTED.is_file() and MANIFEST.is_file(), 'Run preflight before training')
        fail(sha_file(SELECTED) == manifest['selected_blocks_sha256'], 'Selected-block CSV changed')
        fail(json.loads(MANIFEST.read_text(encoding='utf-8')) == manifest, 'Selection manifest/script mismatch')
    return manifest

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

def resources() -> tuple[int, int]:
    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    fail(bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))), 'Cannot read RAM')
    return (int(mem.ullAvailPhys), int(shutil.disk_usage(ROOT).free))

def train_one(key: str, plan: dict, matrices: dict, labels: dict, splits: dict, config: dict, manifest: dict, stage03) -> bool:
    path = CHECKPOINTS / f'{key}.json'
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        fail(existing['run_id'] == key and existing['selection_sha256'] == plan['selection_hash'] and (existing['protocol_sha256'] == EXPECTED_PROTOCOL_HASH) and (existing['manifest_sha256'] == sha_file(MANIFEST)), f'Checkpoint mismatch: {key}')
        return False
    mem, disk = resources()
    fail(mem >= 2 * 1024 ** 3 and disk >= 5 * 1024 ** 3, f'Unsafe resources before {key}: RAM={mem}, disk={disk}')

    def assemble(partition):
        x = np.concatenate([matrices[s][idx] for s, idx in plan['arrays'][partition]], axis=0)
        y = np.concatenate([labels[s][idx] for s, idx in plan['arrays'][partition]])
        fail(len(x) == sum((plan['per_city'][s, partition] for s in CITIES if s != plan['target'])), 'Assembled budget mismatch')
        fail(np.bincount(y, minlength=3).tolist() == plan['class_counts'][partition], 'Assembled class mismatch')
        return (x, y)
    xtrain, ytrain = assemble('train')
    xval, yval = assemble('validation')
    target_idx = splits[plan['target'], plan['seed']]['test']
    fail(index_hash(target_idx) == plan['a']['target_test_index_sha256'] == plan['c']['target_test_index_sha256'], 'Target test index mismatch at fit')
    model = stage03.make_model('XGBoost', 'land_cover', plan['seed'], config['stage_03'])
    warnings = []
    model, seconds, iterations = stage03.fit_model(model, 'XGBoost', xtrain, ytrain, xval, yval, warnings, f'Stage20C2 {key}')
    pred = model.predict(matrices[plan['target']][target_idx]).astype(int)
    metrics = stage03.land_cover_metrics(labels[plan['target']][target_idx], pred)
    result = {'run_id': key, 'target_city': plan['target'], 'seed': plan['seed'], 'anchor_source': plan['anchor'], 'protocol_sha256': EXPECTED_PROTOCOL_HASH, 'manifest_sha256': sha_file(MANIFEST), 'selection_sha256': plan['selection_hash'], 'target_test_index_sha256': plan['a']['target_test_index_sha256'], 'target_test_sample_id_sha256': plan['a']['target_test_sample_id_sha256'], 'target_test_samples': len(target_idx), 'a_train_samples': plan['nominal']['train'], 'b_train_samples': len(xtrain), 'c_train_samples': int(plan['c']['train_samples']), 'b_train_signed_deviation': len(xtrain) - plan['nominal']['train'], 'a_validation_samples': plan['nominal']['validation'], 'b_validation_samples': len(xval), 'c_validation_samples': int(plan['c']['validation_samples']), 'b_validation_signed_deviation': len(xval) - plan['nominal']['validation'], 'b_train_class_counts': plan['class_counts']['train'], 'b_validation_class_counts': plan['class_counts']['validation'], 'b_train_city_counts': {s: plan['per_city'][s, 'train'] for s in CITIES if s != plan['target']}, 'b_validation_city_counts': {s: plan['per_city'][s, 'validation'] for s in CITIES if s != plan['target']}, 'b_train_sample_id_sha256': plan['hashes']['train'], 'b_validation_sample_id_sha256': plan['hashes']['validation'], 'training_seconds': seconds, 'fitted_iterations': iterations, 'warnings': warnings, 'a_macro_f1': float(plan['a']['macro_f1']), 'a_expansion_f1': float(plan['a']['expansion_f1']), 'b_macro_f1': float(metrics['macro_f1']), 'b_expansion_f1': float(metrics['expansion_f1']), 'c_macro_f1': float(plan['c']['pooled_macro_f1']), 'c_expansion_f1': float(plan['c']['pooled_expansion_f1']), 'b_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in metrics.items()}, 'post_rejection_follow_up': True, 'development_only': True}
    fail(not path.exists(), f'Checkpoint appeared during fit: {key}')
    atomic_json(path, result)
    del model, xtrain, ytrain, xval, yval, pred
    gc.collect()
    return True

def summarize(plans: dict) -> None:
    manifest_hash = sha_file(MANIFEST)
    records = []
    for key, plan in plans.items():
        path = CHECKPOINTS / f'{key}.json'
        fail(path.is_file(), f'Missing completed B run: {key}')
        r = json.loads(path.read_text(encoding='utf-8'))
        fail(r['run_id'] == key and r['protocol_sha256'] == EXPECTED_PROTOCOL_HASH and (r['manifest_sha256'] == manifest_hash) and (r['selection_sha256'] == plan['selection_hash']), f'Invalid B checkpoint: {key}')
        fail(r['target_test_index_sha256'] == plan['a']['target_test_index_sha256'] == plan['c']['target_test_index_sha256'] and r['target_test_sample_id_sha256'] == plan['a']['target_test_sample_id_sha256'] == plan['c']['target_test_sample_id_sha256'], f'Comparator mismatch: {key}')
        flat = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        for p in PARTITIONS:
            for s in CITIES:
                if s != plan['target']:
                    flat[f'b_{p}_{s}_samples'] = r[f'b_{p}_city_counts'][s]
            for cls, n in enumerate(r[f'b_{p}_class_counts']):
                flat[f'b_{p}_class{cls}_samples'] = n
        for metric in ('macro_f1', 'expansion_f1'):
            flat[f'delta_ba_{metric}'] = r[f'b_{metric}'] - r[f'a_{metric}']
            flat[f'delta_cb_{metric}'] = r[f'c_{metric}'] - r[f'b_{metric}']
            flat[f'delta_ca_{metric}'] = r[f'c_{metric}'] - r[f'a_{metric}']
        flat['warning_count'] = len(r['warnings'])
        records.append(flat)
    runs = pd.DataFrame(records).sort_values(['target_city', 'seed', 'anchor_source']).reset_index(drop=True)
    fail(len(runs) == 100 and (not runs.run_id.duplicated().any()), 'Run table invalid')
    comparison = runs[['run_id', 'target_city', 'seed', 'anchor_source', 'target_test_index_sha256', 'target_test_sample_id_sha256', 'target_test_samples', 'a_train_samples', 'b_train_samples', 'c_train_samples', 'b_train_signed_deviation', 'a_validation_samples', 'b_validation_samples', 'c_validation_samples', 'b_validation_signed_deviation', 'a_macro_f1', 'b_macro_f1', 'c_macro_f1', 'delta_ba_macro_f1', 'delta_cb_macro_f1', 'delta_ca_macro_f1', 'a_expansion_f1', 'b_expansion_f1', 'c_expansion_f1', 'delta_ba_expansion_f1', 'delta_cb_expansion_f1', 'delta_ca_expansion_f1']].copy()
    comparison['same_target_test_identity'] = True
    comparison['c_minus_a_budget_controlled'] = False
    summary_rows = []
    metrics = ['macro_f1', 'expansion_f1']
    for target, grp in runs.groupby('target_city', sort=False):
        for metric in metrics:
            ts = grp.groupby('seed', sort=True)[[f'a_{metric}', f'b_{metric}', f'c_{metric}', f'delta_ba_{metric}', f'delta_cb_{metric}', f'delta_ca_{metric}']].mean()
            summary_rows.append({'level': 'target', 'target_city': target, 'metric': metric, 'seed_count': 5, 'anchor_runs': len(grp), 'a_mean': ts[f'a_{metric}'].mean(), 'b_mean': ts[f'b_{metric}'].mean(), 'c_mean': ts[f'c_{metric}'].mean(), 'delta_ba_mean': ts[f'delta_ba_{metric}'].mean(), 'delta_ba_seed_sd': ts[f'delta_ba_{metric}'].std(ddof=1), 'delta_cb_mean': ts[f'delta_cb_{metric}'].mean(), 'delta_cb_seed_sd': ts[f'delta_cb_{metric}'].std(ddof=1), 'delta_ca_mean': ts[f'delta_ca_{metric}'].mean(), 'delta_ca_seed_sd': ts[f'delta_ca_{metric}'].std(ddof=1), 'positive_seed_count_ba': int((ts[f'delta_ba_{metric}'] > 0).sum()), 'negative_seed_count_ba': int((ts[f'delta_ba_{metric}'] < 0).sum()), 'a_train_mean': grp.a_train_samples.mean(), 'b_train_mean': grp.b_train_samples.mean(), 'c_train_mean': grp.c_train_samples.mean(), 'b_train_deviation_mean': grp.b_train_signed_deviation.mean(), 'b_train_deviation_min': grp.b_train_signed_deviation.min(), 'b_train_deviation_max': grp.b_train_signed_deviation.max(), 'a_validation_mean': grp.a_validation_samples.mean(), 'b_validation_mean': grp.b_validation_samples.mean(), 'c_validation_mean': grp.c_validation_samples.mean(), 'b_validation_deviation_mean': grp.b_validation_signed_deviation.mean()})
    for metric in metrics:
        one = [r for r in summary_rows if r['metric'] == metric]
        target_gains = np.array([r['delta_ba_mean'] for r in one])
        seed_gains = runs.groupby(['target_city', 'seed'])[f'delta_ba_{metric}'].mean()
        summary_rows.append({'level': 'all_targets', 'target_city': 'ALL_FIVE_DEVELOPMENT_CITIES', 'metric': metric, 'seed_count': 5, 'anchor_runs': 100, 'a_mean': np.mean([r['a_mean'] for r in one]), 'b_mean': np.mean([r['b_mean'] for r in one]), 'c_mean': np.mean([r['c_mean'] for r in one]), 'delta_ba_mean': target_gains.mean(), 'delta_ba_target_sd': target_gains.std(ddof=1), 'delta_ba_target_min': target_gains.min(), 'delta_ba_target_max': target_gains.max(), 'delta_cb_mean': np.mean([r['delta_cb_mean'] for r in one]), 'delta_ca_mean': np.mean([r['delta_ca_mean'] for r in one]), 'positive_target_count_ba': int((target_gains > 0).sum()), 'negative_target_count_ba': int((target_gains < 0).sum()), 'positive_target_seed_count_ba': int((seed_gains > 0).sum()), 'negative_target_seed_count_ba': int((seed_gains < 0).sum()), 'a_train_mean': runs.a_train_samples.mean(), 'b_train_mean': runs.b_train_samples.mean(), 'c_train_mean': runs.c_train_samples.mean(), 'b_train_deviation_mean': runs.b_train_signed_deviation.mean(), 'b_train_deviation_min': runs.b_train_signed_deviation.min(), 'b_train_deviation_max': runs.b_train_signed_deviation.max(), 'a_validation_mean': runs.a_validation_samples.mean(), 'b_validation_mean': runs.b_validation_samples.mean(), 'c_validation_mean': runs.c_validation_samples.mean(), 'b_validation_deviation_mean': runs.b_validation_signed_deviation.mean()})
    summary = pd.DataFrame(summary_rows)
    fail(len(summary) == 12, 'Summary row count')
    for path, frame in [(RUNS, runs), (AUDIT, comparison), (SUMMARY, summary)]:
        write_new_or_verify(path, csv_bytes(frame))
    print('SUMMARY_COMPLETE keys=100', flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['preflight', 'smoke', 'run', 'summarize'], required=True)
    args = parser.parse_args()
    check_frozen_inputs()
    frames, matrices, labels, a, ctab, split_table, splits, config = load_data()
    plans, selected_frame = make_plan(frames, a, ctab, split_table, splits)
    manifest = verify_or_create_manifest(selected_frame, plans, create=args.mode == 'preflight')
    print(f'PREFLIGHT_OK keys={len(plans)} selected_blocks={len(selected_frame)} protocol={EXPECTED_PROTOCOL_HASH[:12]}', flush=True)
    if args.mode == 'preflight':
        return
    if args.mode == 'summarize':
        summarize(plans)
        return
    stage03 = load_stage03()
    keys = list(plans)
    if args.mode == 'smoke':
        keys = keys[:1]
    fresh = 0
    for pos, key in enumerate(keys, 1):
        did_fit = train_one(key, plans[key], matrices, labels, splits, config, manifest, stage03)
        fresh += int(did_fit)
        print(f"FIT_CHECKPOINT_OK {pos}/{len(keys)} {key} {('new' if did_fit else 'verified_existing')}", flush=True)
    print(f'FITTING_COMPLETE checked={len(keys)} new={fresh}', flush=True)
if __name__ == '__main__':
    main()
