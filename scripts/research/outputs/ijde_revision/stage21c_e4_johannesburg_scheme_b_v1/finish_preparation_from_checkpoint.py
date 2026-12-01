# Project research code; see LICENSE and provenance/source_map.csv.
"""Finish docs/config after a comment-only static-lint false positive.

No model reload repetition, data reconstruction, fit, prediction or GEE query.
All existing data remain unchanged and are checked before finalization.
"""
import os
from pathlib import Path
import ast
import importlib.util
import json
import re
import sys
sys.dont_write_bytecode = True
folder = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('scheme_b_build_helpers', folder / 'build_scheme_b.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ns = m.__dict__
assert not (folder / 'INPUT_READY_AUDIT.json').exists()
ns['input_hashes'] = m.load(folder / 'INPUT_SOURCES_SHA256.json')
assert all((m.sha(Path(p)) == h for p, h in ns['input_hashes'].items()))
compat = m.load(folder / 'SOURCE_25_MODEL_COMPATIBILITY.json')
assert compat['status'] == 'ALL_25_LOAD_ONLY_SCHEMA_COMPATIBILITY_PASS' and len(compat['models']) == 25
ns['model_checks'] = compat['models']
ns['models'] = m.load(m.R3 / 'R3_MODEL_ENVIRONMENT_MANIFEST.json')['model_index']
ns['approval'] = m.load(folder / 'AUTHOR_SCHEME_B_DECISION.json')
ns['ids'] = m.load(folder / 'MODEL_INPUT_ROW_ORDER.json')
ns['parquet_path'] = folder / 'Johannesburg_AEF192_WITH_METADATA.parquet'
ns['npy_path'] = folder / 'Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy'
meta = m.pq.read_table(ns['parquet_path'], columns=['sample_id', 'block_id', 'native_group_id'])
assert meta['sample_id'].to_pylist() == ns['ids']
ns['blocks'] = meta['block_id'].to_pylist()
ns['members'] = {gid: None for gid in meta['native_group_id'].to_pylist()}
ns['block_rows'] = m.csv_rows(folder / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv')
ns['official'] = {seed: {r['block_id']: r['split'] for r in ns['block_rows'] if int(r['seed']) == seed} for seed in m.SEEDS}
ns['sample_split'] = range(m.pq.read_metadata(folder / 'Johannesburg_SAMPLE_SPLITS_FROZEN.parquet').num_rows)
ns['counts_rows'] = [{k: int(v) if k in ['seed', 'blocks', 'samples', 'class0', 'class1', 'class2'] else v for k, v in r.items()} for r in m.csv_rows(folder / 'Johannesburg_SPLIT_COUNTS.csv')]
annual = m.load(m.ANN / 'ANNUAL_AEF_AUDIT.json')
ns['near'] = [g for g in m.load(m.PREV / 'DUPLICATE_GROUP_REVIEW_121.json') if g['near_native_edge_1cm_diagnostic']]
ns['expect'] = {sid: {'group_id': g['group_id'], 'native_x': g['recorded_native_cell'][0], 'native_y': g['recorded_native_cell'][1]} for g in ns['near'] for sid in g['sample_ids']}
ns['plans'] = [{'year': y, 'image_id': annual['annual_results'][str(y)]['tiles'][0]['system_id'], **{key: annual['annual_results'][str(y)]['tiles'][0][key] for key in ['native_crs', 'native_transform', 'model_version', 'dataset_version']}} for y in m.YEARS]
ns['gee_path'] = folder / '01_Johannesburg_NEAR9_NATIVE_INDEX_READ_ONLY.txt'
ns['gee'] = ns['gee_path'].read_text(encoding='utf-8')
code = re.sub('/\\*.*?\\*/|//[^\\n]*', '', ns['gee'], flags=re.S)
assert '.transform().join(' not in code and 'crsTransform:' not in code
m.save(folder / 'PREPARATION_TECHNICAL_NOTE.json', {'issue': 'Static assertion matched crsTransform: in a non-executable explanatory comment', 'fix': 'Strip comments before the static API-usage check', 'scientific_or_gee_code_change': 0, 'data_rebuilt': False, 'models_reloaded_again': False})
tree = ast.parse((folder / 'build_scheme_b.py').read_text(encoding='utf-8'))
main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main'))
start = next((i for i, n in enumerate(main.body) if isinstance(n, ast.Assign) and any((isinstance(t, ast.Name) and t.id == 'fixture' for t in n.targets))))
exec(compile(ast.Module(body=main.body[start:], type_ignores=[]), 'FINALIZE_PREPARATION_ONLY', 'exec'), ns)
