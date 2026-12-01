# Project research code; see LICENSE and provenance/source_map.csv.
"""Version the verified pilot runner for four historical seeds; NO FIT."""
import os
from pathlib import Path
import ast, difflib, hashlib, json
ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
PILOT = ROOT / 'outputs/ijde_revision/stage21c_e4_pooled5_reconstruction_pilot_v1'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(name, obj):
    with (BASE / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def main():
    manifest = json.loads((PILOT / 'FINAL_PACKAGE_SHA256.json').read_text(encoding='utf-8'))
    for p, h in manifest.items():
        assert sha(p) == h, p
    assert json.loads((PILOT / 'PILOT_STATUS.json').read_text(encoding='utf-8'))['status'] == 'POOLED5_PILOT_EQUIVALENCE_PASSED'
    old = (PILOT / 'RUN_POOLED5_PILOT.py').read_text(encoding='utf-8')
    new = old
    replacements = [('ONE authorized POOLED5 reconstruction, seed20261008; no legacy main.', 'One fit per authorized remaining seed; based on passed pilot; no legacy main.'), ("OUT = Path(__file__).resolve().parent\nDOC = ROOT/'docs/ijde_revision/stage21c_e4_pooled5_reconstruction_pilot_v1'", "BASE = Path(__file__).resolve().parent\nimport argparse\nparser=argparse.ArgumentParser()\nparser.add_argument('--seed',type=int,required=True,choices=[20261009,20261010,20261011,20261012])\nSEED=parser.parse_args().seed\nOUT=BASE/'runs'/f'seed{SEED}'\nDOC=ROOT/'docs/ijde_revision/stage21c_e4_pooled5_reconstruction_all5_v1'\nOUT.mkdir(parents=True,exist_ok=True)"), ("MODEL = OUT/'models/POOLED5__seed20261008__post_review_reconstructed.ubj'\nSEED = 20261008", "MODEL=OUT/'models'/f'POOLED5__seed{SEED}__post_review_reconstructed.ubj'"), ("assert plan['proposed_pilot_seed']==SEED and plan['source_order']==CITIES and plan['features']==FEATURES", "assert SEED in [20261009,20261010,20261011,20261012] and SEED in plan['seeds'] and plan['source_order']==CITIES and plan['features']==FEATURES"), ('protected[str(PLAN)]=sha(PLAN)', "protected[str(PLAN)]=sha(PLAN)\n    protected.update(load(BASE/'ORIGINAL_PILOT_PACKAGE_HASHES.json'))\n    for done in (BASE/'runs').glob('seed*/FIT_RECEIPT.json'):\n        if done.parent!=OUT:\n            receipt=load(done);protected[str(done.parent/receipt['model_file'])]=receipt['model_sha256']"), ('assert train_x.shape==(62979,192) and val_x.shape==(13440,192)', "assert train_x.shape==(key['training_samples'],192) and val_x.shape==(key['validation_samples'],192)"), ("'Author approved one post-review POOLED5 seed20261008 pilot only; remaining four seeds and JH predictions not authorized.'", "'Author approved exactly one fit for each remaining fixed seed20261009..20261012; JH prediction not authorized.'"), ("assert len(historical)==5748 and not historical.duplicated(['target_city','sample_id']).any()", "expected_key=next(k for k in load(PLAN)['keys'] if k['seed']==SEED)\n    assert len(historical)==sum(t['samples'] for t in expected_key['historical_equivalence_targets']) and not historical.duplicated(['target_city','sample_id']).any()"), ("'Post-review POOLED5 reconstruction pilot seed20261008'", "f'Post-review POOLED5 reconstruction seed{SEED}'"), ("'POOLED5_PILOT_EQUIVALENCE_PASSED' if passed else 'POOLED5_PILOT_EQUIVALENCE_FAILED'", "'POOLED5_SEED_EQUIVALENCE_PASSED' if passed else 'POOLED5_SEED_EQUIVALENCE_FAILED'"), ("'history_samples':5748,'history_probability_components':17244", "'history_samples':history['total_samples'],'history_probability_components':history['probability_components']"), ("'POOLED5_PILOT_EXECUTION_BLOCKED'", "'POOLED5_SEED_EXECUTION_BLOCKED'")]
    for a, b in replacements:
        assert new.count(a) == 1, a
        new = new.replace(a, b)
    tree = ast.parse(new)
    old_tree = ast.parse(old)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    oldfuncs = {n.name: n for n in old_tree.body if isinstance(n, ast.FunctionDef)}
    unchanged = ['resource', 'original_helper', 'bounded_read', 'attributes', 'now', 'sha', 'arrsha', 'idsha', 'lineidsha', 'clean', 'save', 'event']
    for name in unchanged:
        assert ast.dump(funcs[name]) == ast.dump(oldfuncs[name]), name
    for name in ['compare_history']:
        a = ast.dump(funcs[name])
        b = ast.dump(oldfuncs[name])
        assert '1e-07' in a and '1e-08' in a and ('5e-10' in a)
    fit_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'fit_model')]
    assert len(fit_calls) == 1
    old_call = next((n for n in ast.walk(old_tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'fit_model')))
    assert [ast.dump(n) for n in fit_calls[0].args[:-1]] == [ast.dump(n) for n in old_call.args[:-1]]
    runner = BASE / 'RUN_ONE_POOLED5.py'
    with runner.open('x', encoding='utf-8', newline='\n') as f:
        f.write(new)
    with (BASE / 'PILOT_TO_REMAINING_RUNNER.diff').open('x', encoding='utf-8') as f:
        f.write(''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=str(PILOT / 'RUN_POOLED5_PILOT.py'), tofile=str(runner))))
    for seed in [20261009, 20261010, 20261011, 20261012]:
        folder = BASE / 'runs' / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'RELOAD_POOLED5.py').open('xb') as f:
            f.write((PILOT / 'RELOAD_POOLED5.py').read_bytes())
        assert sha(folder / 'RELOAD_POOLED5.py') == sha(PILOT / 'RELOAD_POOLED5.py')
    manifest[str(PILOT / 'FINAL_PACKAGE_SHA256.json')] = sha(PILOT / 'FINAL_PACKAGE_SHA256.json')
    write('ORIGINAL_PILOT_PACKAGE_HASHES.json', manifest)
    write('RUNNER_ADAPTATION_AUDIT.json', {'pilot_package_hash_check': 'PASS', 'pilot_files_changed': 0, 'scientifically_identical_helper_fit_call_inputs': True, 'unchanged_functions': unchanged, 'seed_specific_counts_from_approved_contract': True, 'original_reload_script_byte_identical': True, 'all_thresholds_unchanged': True, 'runner_sha256': sha(runner), 'diff_sha256': sha(BASE / 'PILOT_TO_REMAINING_RUNNER.diff'), 'preparation_fit_calls': 0, 'Johannesburg_predictions': 0})
    print(json.dumps({'prepared_seeds': [20261009, 20261010, 20261011, 20261012], 'pilot_hashes_verified': len(manifest), 'fit_calls': 0}))
if __name__ == '__main__':
    main()
