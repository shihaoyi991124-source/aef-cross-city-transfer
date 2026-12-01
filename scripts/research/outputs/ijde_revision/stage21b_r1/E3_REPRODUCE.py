# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage21B-R1: frozen whole-block allocation preflight and isolated B fits.

No legacy files are written. The historical Stage20C2 fitter is imported by hash.
"""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import gzip
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
DOC = ROOT / 'docs/ijde_revision/stage21b_r1'
PROTOCOL = DOC / 'E3_FROZEN_REPEAT_PROTOCOL.md'
MANIFEST = OUT / 'E3_REPRODUCIBILITY_MANIFEST.json'
REPS = [20261121, 20261122]
LOCKED_SCRIPT = 'e6c892500a604c1643900315a28f096b99925c3751fb31d0aab581189de3c743'

def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def base():
    p = ROOT / 'scripts/20c2_equal_budget_pooled.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == LOCKED_SCRIPT, 'Original fitting script changed'
    return load_module('stage20c2_original', p)

def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': {n: md.version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'pyarrow']}, 'cpu_logical': os.cpu_count(), 'executable': sys.executable}

def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()

def new_selector(rep, m):

    def select(part, target, seed, anchor, source, partition, quota):
        part = part.sort_values('block_id').reset_index(drop=True)
        sizes = part.block_samples.to_numpy(np.int64)
        classes = part[['class0_samples', 'class1_samples', 'class2_samples']].to_numpy(np.int64)
        chosen = np.zeros(len(part), dtype=bool)
        count = 0
        by_class = np.zeros(3, dtype=np.int64)
        step = 0
        while abs(count - quota) > 8:
            new_count = count + sizes
            viable = ~chosen & (np.abs(new_count - quota) < abs(count - quota))
            valid = np.flatnonzero(viable)
            if len(valid) == 0:
                break
            score = 10 * np.abs(by_class[None, :] + classes - quota / 3).sum(axis=1) + np.abs(quota - new_count)
            minimum = score[valid].min()
            band = valid[score[valid] <= minimum * 1.01 + 1e-12]
            stream = f'stage21b_e3|{rep}|{target}|{seed}|{anchor}|{source}|{partition}|{step}'
            rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8], 'big')))
            best = int(rng.permutation(band)[0])
            chosen[best] = True
            count += int(sizes[best])
            by_class += classes[best]
            step += 1
        m.fail(chosen.any(), 'No selected blocks: ' + stream)
        return part.loc[chosen].copy()
    return select

def score_from_cm(metrics):
    cm = np.array([[metrics[f'cm_{i}{j}'] for j in range(3)] for i in range(3)], dtype=float)
    tp = cm.diagonal()
    p = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    r = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(3), where=p + r > 0)
    return (f.mean(), f[2])

def protected(m):
    files = [ROOT / p for p in m.EXPECTED_HASHES]
    files += list((ROOT / 'submission/ijde/stage20g_r1_final').glob('*'))
    files += list((ROOT / 'outputs/ijde_revision/stage21b').rglob('*'))
    files += list((ROOT / 'outputs/tables/stage20c2_checkpoints').glob('*.json'))
    files += [m.SELECTED, m.RUNS, m.SUMMARY, m.AUDIT, m.PROTOCOL, ROOT / 'scripts/20c2_equal_budget_pooled.py', ROOT / 'scripts/20c2_resume_low_memory.py', ROOT / 'docs/ijde_revision/stage21b/E3_REPEATED_ALLOCATION_PROTOCOL.md']
    return {str(f.relative_to(ROOT)).replace('\\', '/'): m.sha_file(f) for f in sorted(set(files)) if f.is_file()}

def preflight():
    m = base()
    m.check_frozen_inputs()
    DOC.mkdir(parents=True, exist_ok=True)
    before = protected(m)
    m.atomic_json(OUT / 'E3_PROTECTED_INPUTS_BEFORE.json', before)
    env = environment()
    frames, matrices, labels, a, c, blocks, splits, config = m.load_data()
    original, original_table = m.make_plan(frames, a, c, blocks, splits)
    original_manifest = m.verify_or_create_manifest(original_table, original, False)
    old = pd.read_csv(m.RUNS)
    assert len(old) == 100 and old.run_id.is_unique
    for row in old.itertuples(index=False):
        cp = json.loads((m.CHECKPOINTS / f'{row.run_id}.json').read_text())
        p = original[row.run_id]
        assert cp['selection_sha256'] == p['selection_hash']
        assert cp['manifest_sha256'] == m.sha_file(m.MANIFEST)
        f, e = score_from_cm(cp['b_metrics'])
        assert abs(f - cp['b_macro_f1']) < 1e-12 and abs(e - cp['b_expansion_f1']) < 1e-12
        for metric in ['macro_f1', 'expansion_f1']:
            assert abs(getattr(row, 'b_' + metric) - cp['b_' + metric]) < 1e-09
            assert abs(cp['a_' + metric] - p['a'][metric]) < 1e-12
            assert abs(cp['c_' + metric] - p['c']['pooled_' + metric]) < 1e-12
    del matrices
    gc.collect()
    selections = []
    ledger = []
    plans_out = {}
    with gzip.open(OUT / 'E3_ALL_SAMPLE_IDS.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
        stream.write('replicate_id,run_id,partition,city,block_id,sample_id\n')
        for rep in REPS:
            m.select_city_blocks = new_selector(rep, m)
            plans, table = m.make_plan(frames, a, c, blocks, splits)
            table.insert(0, 'replicate_id', rep)
            selections.append(table)
            out_rep = OUT / str(rep)
            out_rep.mkdir(exist_ok=True)
            table.drop(columns='replicate_id').to_csv(out_rep / 'selected_blocks.csv', index=False)
            rep_hashes = {}
            for key, p in plans.items():
                assert p['selection_hash'] != original[key]['selection_hash'], 'Allocation identical to original: ' + key
                if key in plans_out:
                    assert p['selection_hash'] != plans_out[key], 'Replicates identical: ' + key
                plans_out[key] = p['selection_hash']
                rep_hashes[key] = p['selection_hash']
                entry = {'replicate_id': rep, 'run_id': key, 'target_city': p['target'], 'seed': p['seed'], 'anchor_source': p['anchor'], 'selection_sha256': p['selection_hash'], 'original_selection_sha256': original[key]['selection_hash'], 'target_test_index_sha256': p['a']['target_test_index_sha256'], 'target_test_sample_id_sha256': p['a']['target_test_sample_id_sha256']}
                for part in m.PARTITIONS:
                    total = sum((p['per_city'][s, part] for s in m.CITIES if s != p['target']))
                    entry[part + '_nominal'] = p['nominal'][part]
                    entry[part + '_realized'] = total
                    entry[part + '_deviation'] = total - p['nominal'][part]
                    entry[part + '_sample_id_sha256'] = p['hashes'][part]
                    for cls in range(3):
                        entry[f'{part}_class{cls}'] = p['class_counts'][part][cls]
                    for city, idx in p['arrays'][part]:
                        x = frames[city].iloc[idx]
                        for row in x[['block_id', 'sample_id']].itertuples(index=False):
                            stream.write(f'{rep},{key},{part},{city},{row.block_id},{row.sample_id}\n')
                x = frames[p['target']].iloc[splits[p['target'], p['seed']]['test']]
                for row in x[['block_id', 'sample_id']].itertuples(index=False):
                    stream.write(f"{rep},{key},test,{p['target']},{row.block_id},{row.sample_id}\n")
                ledger.append(entry)
            m.atomic_json(out_rep / 'selection_manifest.json', {'run_count': 100, 'run_selection_sha256': rep_hashes, 'selected_blocks_sha256': m.sha_file(out_rep / 'selected_blocks.csv'), 'protocol_sha256': m.sha_file(PROTOCOL)})
            print('ALLOCATION_PREFLIGHT_PASSED', rep, '100 keys', flush=True)
    pd.concat(selections, ignore_index=True).to_csv(OUT / 'E3_SELECTED_BLOCKS.csv', index=False)
    pd.DataFrame(ledger).to_csv(OUT / 'E3_PREFLIGHT_RUN_LEDGER.csv', index=False)
    stage03 = m.load_stage03()
    model = stage03.make_model('XGBoost', 'land_cover', m.SEEDS[0], config['stage_03'])
    mem, disk = m.resources()
    assert mem >= 2 * 1024 ** 3 and disk >= 5 * 1024 ** 3, f'Unsafe preflight resources RAM={mem}, disk={disk}'
    manifest = {'status': 'PREFLIGHT_PASS', 'frozen_at': now(), 'planned_runs': 200, 'replicate_ids': REPS, 'environment': env, 'model_parameters': model.get_params(), 'stage03_config': config['stage_03'], 'features': m.FEATURES, 'class_mapping': {'0': 'Stable Non-built', '1': 'Stable Built', '2': 'Strict Expansion'}, 'protocol_sha256': m.sha_file(PROTOCOL), 'script_sha256': m.sha_file(Path(__file__)), 'protected_input_sha256': before, 'ram_available_bytes': mem, 'disk_free_bytes': disk, 'preflight_sha256': {str(f.relative_to(OUT)).replace('\\', '/'): m.sha_file(f) for f in [OUT / 'E3_ALL_SAMPLE_IDS.csv.gz', OUT / 'E3_SELECTED_BLOCKS.csv', OUT / 'E3_PREFLIGHT_RUN_LEDGER.csv'] + [OUT / str(r) / n for r in REPS for n in ['selected_blocks.csv', 'selection_manifest.json']]}}
    m.write_new_or_verify(MANIFEST, (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode())
    (DOC / 'E3_PREFLIGHT_AUDIT.md').write_text('# E3 preflight audit\n\n**PREFLIGHT_PASS — 200/200 keys passed before fitting.**\n\nOriginal frozen hashes, 100 reconstructed original allocations and original checkpoint confusion-matrix F1 passed. The 200 new selections use only the four permitted source cities and original source partitions; all three classes, complete blocks, budget ±335, source city quarter-budget ±335, class-composition and disjointness gates passed. All target test hashes match A/C. Each allocation differs from the original and its counterpart. Complete sample IDs, block IDs, counts and hashes are saved in the output ledger, compressed ID file and selection manifests.\n\nRAM/disk and environment are frozen in E3_REPRODUCIBILITY_MANIFEST.json; each future fit rechecks them. No fit occurred during this preflight.\n', encoding='utf-8')
    print('ALL_200_PREFLIGHT_PASS', mem, disk, flush=True)

def verify(m):
    manifest = json.loads(MANIFEST.read_text())
    assert manifest['status'] == 'PREFLIGHT_PASS'
    assert manifest['script_sha256'] == m.sha_file(Path(__file__))
    assert manifest['protocol_sha256'] == m.sha_file(PROTOCOL)
    assert manifest['environment'] == environment(), 'Environment changed'
    for p, h in manifest['protected_input_sha256'].items():
        assert m.sha_file(ROOT / p) == h, 'Protected file changed: ' + p
    for p, h in manifest['preflight_sha256'].items():
        assert m.sha_file(OUT / p) == h, 'Preflight artifact changed: ' + p
    return manifest

def fit_one(rep, key):
    m = base()
    manifest = verify(m)
    loader = load_module('stage20c2_resume_original', ROOT / 'scripts/20c2_resume_low_memory.py')
    repdir = OUT / str(rep)
    m.SELECTED = repdir / 'selected_blocks.csv'
    m.MANIFEST = repdir / 'selection_manifest.json'
    m.CHECKPOINTS = repdir / 'checkpoints'
    m.EXPECTED_PROTOCOL_HASH = m.sha_file(PROTOCOL)
    rm = json.loads(m.MANIFEST.read_text())
    matrices, labels, splits, config, plan = loader.load_one_plan(m, key, rm)
    stage03 = m.load_stage03()
    current_params = stage03.make_model('XGBoost', 'land_cover', plan['seed'], config['stage_03']).get_params()
    expected_params = dict(manifest['model_parameters'], random_state=plan['seed'])
    assert json.dumps(current_params, sort_keys=True) == json.dumps(expected_params, sort_keys=True), 'Model parameters changed'
    cp = m.CHECKPOINTS / f'{key}.json'
    predictions = repdir / 'predictions' / f'{key}.npz'
    if cp.exists():
        assert predictions.exists(), 'Checkpoint missing its predictions'
        print('SKIP_VERIFIED', rep, key, flush=True)
        return
    original_metrics = stage03.land_cover_metrics
    captured = {}

    def save_metrics(y, p):
        captured['y'] = np.asarray(y, dtype=np.int8)
        captured['pred'] = np.asarray(p, dtype=np.int8)
        return original_metrics(y, p)
    stage03.land_cover_metrics = save_metrics
    mem, disk = m.resources()
    print('FIT_START', rep, key, 'ram_gib', round(mem / 1024 ** 3, 3), flush=True)
    m.train_one(key, plan, matrices, labels, splits, config, rm, stage03)
    predictions.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(predictions, y_true=captured['y'], y_pred=captured['pred'], test_index=splits[plan['target'], plan['seed']]['test'])
    result = json.loads(cp.read_text())
    f, e = score_from_cm(result['b_metrics'])
    assert abs(f - result['b_macro_f1']) < 1e-12 and abs(e - result['b_expansion_f1']) < 1e-12
    print('FIT_CHECKPOINT_OK', rep, key, flush=True)

def fit_all():
    m = base()
    verify(m)
    for rep in REPS:
        for target in m.CITIES:
            for seed in m.SEEDS:
                for anchor in m.CITIES:
                    if anchor == target:
                        continue
                    key = f'{target}__{seed}__{anchor}'
                    cp = OUT / str(rep) / 'checkpoints' / f'{key}.json'
                    if cp.exists():
                        assert (OUT / str(rep) / 'predictions' / f'{key}.npz').exists()
                        continue
                    with (OUT / 'E3_EXECUTION.log').open('a', encoding='utf-8') as log:
                        run = subprocess.run([sys.executable, str(Path(__file__)), 'fit-one', '--rep', str(rep), '--key', key], stdout=log, stderr=subprocess.STDOUT)
                    if run.returncode:
                        m.atomic_json(OUT / 'E3_STATUS.json', {'status': 'STAGE21B_R1_EXECUTION_BLOCKED', 'time': now(), 'replicate': rep, 'key': key, 'returncode': run.returncode})
                        raise RuntimeError('Fit failed; inspect E3_EXECUTION.log ' + str(rep) + ' ' + key)
                    count = sum((len(list((OUT / str(r) / 'checkpoints').glob('*.json'))) for r in REPS))
                    print('COMPLETED', count, '/200', rep, key, flush=True)
    print('ALL_200_FITS_COMPLETE', flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight', 'fit-one', 'fit-all'])
    parser.add_argument('--rep', type=int)
    parser.add_argument('--key')
    args = parser.parse_args()
    try:
        if args.mode == 'preflight':
            preflight()
        elif args.mode == 'fit-one':
            fit_one(args.rep, args.key)
        else:
            fit_all()
    except Exception as e:
        if args.mode == 'preflight':
            DOC.mkdir(parents=True, exist_ok=True)
            (DOC / 'E3_PREFLIGHT_AUDIT.md').write_text('# E3 preflight audit\n\n**STAGE21B_R1_PREFLIGHT_BLOCKED**\n\n' + str(e) + '\n\nNo fit was permitted. Preserve partial diagnostic artifacts; do not adjust the protocol to improve outcomes.\n', encoding='utf-8')
            (OUT / 'E3_STATUS.json').write_text(json.dumps({'status': 'STAGE21B_R1_PREFLIGHT_BLOCKED', 'error': str(e), 'time': now()}, indent=2))
        traceback.print_exc()
        sys.exit(1)
if __name__ == '__main__':
    main()
