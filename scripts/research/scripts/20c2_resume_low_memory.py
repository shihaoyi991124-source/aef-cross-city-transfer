# Project research code; see LICENSE and provenance/source_map.csv.
"""Low-memory one-key resume for the frozen Stage20C-2 v2 experiment.

This entry point changes data loading only. It imports and calls the locked
Stage20C-2 train_one and Stage03 model/metric helpers without changing the
selection manifest, scientific protocol, parameters, or checkpoint schema.
"""
from __future__ import annotations
import os
import argparse
import gc
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / 'scripts' / '20c2_equal_budget_pooled.py'
EXPECTED_LOCKED_SHA256 = 'e6c892500a604c1643900315a28f096b99925c3751fb31d0aab581189de3c743'

def locked_module():
    digest = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
    if digest != EXPECTED_LOCKED_SHA256:
        raise AssertionError('Locked Stage20C-2 fitting code changed')
    spec = importlib.util.spec_from_file_location('stage20c2_locked', LOCKED)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load locked fitter')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def ordered_keys(m):
    return [f'{target}__{seed}__{anchor}' for target in m.CITIES for seed in m.SEEDS for anchor in m.CITIES if anchor != target]

def load_one_plan(m, key: str, manifest: dict):
    target, seed_text, anchor = key.split('__')
    seed = int(seed_text)
    if key not in manifest['run_selection_sha256']:
        raise AssertionError(f'Key absent from frozen manifest: {key}')
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    if config['selected_multicity_cities'] != m.CITIES or [int(x) for x in config['stage_03']['random_seeds']] != m.SEEDS:
        raise AssertionError('Frozen city/seeds changed')
    full = pd.read_parquet(ROOT / 'data/processed/FiveCity_AEF_195D.parquet', columns=['city', 'class', 'sample_id', 'block_id'] + m.FEATURES, engine='pyarrow')
    if full.shape != (90000, 196) or full.sample_id.duplicated().any():
        raise AssertionError('Input shape or IDs changed')
    frames = {c: full.loc[full.city == c].reset_index(drop=True) for c in m.CITIES}
    del full
    matrices = {c: frames[c][m.FEATURES].to_numpy(np.float32, copy=False) for c in m.CITIES}
    labels = {c: frames[c]['class'].to_numpy(np.int64, copy=False) for c in m.CITIES}
    for c in m.CITIES:
        if len(frames[c]) != 18000 or not np.isfinite(matrices[c]).all():
            raise AssertionError(f'Feature integrity failed: {c}')
    selected_all = pd.read_csv(m.SELECTED, dtype={'block_id': str})
    chosen = selected_all.loc[selected_all.run_id == key].copy()
    del selected_all
    if len(chosen) == 0 or chosen.duplicated(['partition', 'source_city', 'block_id']).any():
        raise AssertionError('Selected block rows missing/duplicate')
    if set(chosen.partition) != set(m.PARTITIONS) or set(chosen.source_city) != set(m.CITIES) - {target}:
        raise AssertionError('Source/partition coverage failed')
    split_all = pd.read_csv(ROOT / 'outputs/tables/stage07_spatial_splits.csv', dtype={'block_id': str})
    split_one = split_all.loc[split_all.seed == seed]
    del split_all
    permitted = {(city, part): set(split_one.loc[(split_one.city == city) & (split_one.split == part), 'block_id']) for city in m.CITIES for part in ['train', 'validation', 'test']}
    selected = {}
    arrays = {}
    hashes = {}
    class_counts = {}
    per_city = {}
    for part in m.PARTITIONS:
        selected[part] = {}
        refs = []
        ids = []
        counts = np.zeros(3, dtype=np.int64)
        for source in [c for c in m.CITIES if c != target]:
            sub = chosen.loc[(chosen.partition == part) & (chosen.source_city == source)]
            blocks = set(sub.block_id.astype(str))
            if not blocks or not blocks.issubset(permitted[source, part]):
                raise AssertionError(f'Wrong source partition: {source}, {part}')
            selected[part][source] = sorted(blocks)
            idx = np.flatnonzero(frames[source].block_id.astype(str).isin(blocks).to_numpy())
            if len(idx) != int(sub.block_samples.sum()):
                raise AssertionError(f'Selected sample count mismatch: {source}, {part}')
            sample_ids = frames[source].iloc[idx].sample_id.astype(str).tolist()
            ids.extend(sample_ids)
            refs.append((source, idx))
            counts += np.bincount(labels[source][idx], minlength=3)
            per_city[source, part] = len(idx)
        if len(ids) != len(set(ids)) or np.any(counts == 0):
            raise AssertionError(f'Duplicate IDs or missing class: {part}')
        recorded_counts = chosen.loc[chosen.partition == part, ['class0_samples', 'class1_samples', 'class2_samples']].sum().astype(int).tolist()
        if counts.tolist() != recorded_counts:
            raise AssertionError(f'Class counts disagree with locked selection: {part}; actual={counts.tolist()} recorded={recorded_counts}')
        shares = counts / len(ids)
        lo, hi = (0.27, 0.4) if part == 'train' else (0.2, 0.47)
        if not np.all((shares >= lo) & (shares <= hi)):
            raise AssertionError(f'Locked class composition gate: {part}')
        arrays[part] = refs
        hashes[part] = m.sample_hash(ids)
        class_counts[part] = counts.tolist()
    train_ids = {identifier for source, idx in arrays['train'] for identifier in frames[source].iloc[idx].sample_id.tolist()}
    val_ids = {identifier for source, idx in arrays['validation'] for identifier in frames[source].iloc[idx].sample_id.tolist()}
    if not train_ids.isdisjoint(val_ids):
        raise AssertionError('Train/validation overlap')
    serial = {p: {s: sorted(selected[p][s]) for s in selected[p]} for p in m.PARTITIONS}
    selection_hash = m.sha_text(json.dumps(serial, sort_keys=True, separators=(',', ':')))
    if selection_hash != manifest['run_selection_sha256'][key]:
        raise AssertionError('Selected blocks differ from locked plan')
    a_all = pd.read_csv(ROOT / 'outputs/tables/stage07_cross_city_runs.csv')
    arow = a_all.loc[(a_all.model == 'XGBoost') & (a_all.feature_set == 'AEF-192') & (a_all.target_city == target) & (a_all.seed == seed) & (a_all.source_city == anchor)]
    c_all = pd.read_csv(ROOT / 'outputs/tables/stage08_multisource_runs.csv')
    crow = c_all.loc[(c_all.target_city == target) & (c_all.seed == seed)]
    if len(arow) != 1 or len(crow) != 1:
        raise AssertionError('Missing frozen A/C comparator')
    a = arow.iloc[0].to_dict()
    c = crow.iloc[0].to_dict()
    nominal = {'train': int(a['source_train_samples']), 'validation': int(a['source_validation_samples'])}
    for part in m.PARTITIONS:
        total = sum((per_city[s, part] for s in selected[part]))
        if abs(total - nominal[part]) > 335:
            raise AssertionError(f'Locked budget deviation gate: {part}')
        for source in selected[part]:
            if abs(per_city[source, part] - nominal[part] / 4) > 335:
                raise AssertionError(f'Locked city allocation gate: {source},{part}')
    test_idx = np.flatnonzero(frames[target].block_id.astype(str).isin(permitted[target, 'test']).to_numpy())
    test_ih = m.index_hash(test_idx)
    test_sh = m.sample_hash(frames[target].iloc[test_idx].sample_id.astype(str).tolist())
    if test_ih != a['target_test_index_sha256'] or test_ih != c['target_test_index_sha256'] or test_sh != a['target_test_sample_id_sha256'] or (test_sh != c['target_test_sample_id_sha256']) or (len(test_idx) != int(a['target_test_samples'])) or (len(test_idx) != int(c['target_test_samples'])):
        raise AssertionError('Target-test identity changed')
    plan = {'target': target, 'seed': seed, 'anchor': anchor, 'nominal': nominal, 'selected': selected, 'arrays': arrays, 'hashes': hashes, 'class_counts': class_counts, 'per_city': per_city, 'selection_hash': selection_hash, 'a': a, 'c': c}
    splits = {(target, seed): {'test': test_idx}}
    del chosen, split_one, frames
    gc.collect()
    return (matrices, labels, splits, config, plan)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['verify', 'fit-next'], required=True)
    args = parser.parse_args()
    m = locked_module()
    m.check_frozen_inputs()
    manifest = json.loads(m.MANIFEST.read_text(encoding='utf-8'))
    if manifest['protocol_sha256'] != m.EXPECTED_PROTOCOL_HASH or manifest['script_sha256'] != EXPECTED_LOCKED_SHA256 or manifest['selected_blocks_sha256'] != m.sha_file(m.SELECTED) or (manifest['run_count'] != 100):
        raise AssertionError('Frozen manifest/source mismatch')
    keys = ordered_keys(m)
    if set(keys) != set(manifest['run_selection_sha256']):
        raise AssertionError('Frozen run key set mismatch')
    pending = [k for k in keys if not (m.CHECKPOINTS / f'{k}.json').is_file()]
    if not pending:
        print('ALL_100_CHECKPOINTS_PRESENT', flush=True)
        return
    key = pending[0]
    matrices, labels, splits, config, plan = load_one_plan(m, key, manifest)
    mem, disk = m.resources()
    print(f'ONE_KEY_VERIFIED key={key} remaining={len(pending)} available_ram_bytes={mem} free_disk_bytes={disk}', flush=True)
    if args.mode == 'verify':
        return
    stage03 = m.load_stage03()
    did_fit = m.train_one(key, plan, matrices, labels, splits, config, manifest, stage03)
    print(f'FIT_CHECKPOINT_OK key={key} new={did_fit}', flush=True)
if __name__ == '__main__':
    main()
