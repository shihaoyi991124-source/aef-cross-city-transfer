# Project research code; see LICENSE and provenance/source_map.csv.
"""Verify all Phase A hashes BEFORE label read. Stop on native-group conflict."""
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv, hashlib, json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_fort_worth_phase_b_v1'
A = ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1'
LABEL = ROOT / 'FTW_E4_STAGE09B_PHASEB_LABELS_ONLY_V1.csv'

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def save(name, obj):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def event(name, **kw):
    row = {'at': now(), 'event': name, **kw}
    with (OUT / 'EXECUTION_EVENTS.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row), flush=True)

def main():
    DOC.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'LABEL_GATE_RESULT.json').exists(), 'Existing label gate preserved'
    check = load(A / 'PHASE_A_FREEZE_VERIFICATION.json')
    manifest_path = A / 'FTW_PHASE_A_FREEZE_MANIFEST.json'
    assert sha(manifest_path) == check['freeze_manifest_sha256'], 'Phase A manifest changed'
    manifest = load(manifest_path)
    contract = load(A / 'METHOD_EXECUTION_CONTRACT.json')
    protected = {**manifest['input_files'], **manifest['files'], **load(A / 'FINAL_PACKAGE_SHA256.json')}
    protected[str(A / 'FINAL_PACKAGE_SHA256.json')] = sha(A / 'FINAL_PACKAGE_SHA256.json')
    for p, h in protected.items():
        assert sha(p).lower() == h.lower(), p
    assert sha(A / 'RUN_FTW_PHASE_A.py') == contract['code_sha256']['runner']
    assert sha(A / 'VERIFY_AND_REPORT_PHASE_A.py') == contract['code_sha256']['verifier']
    save('PHASE_A_PREFLIGHT_HASH_VERIFICATION.json', {'at': now(), 'status': 'PASS', 'files_verified': len(protected), 'manifest_sha256': sha(manifest_path), 'target_labels_read_before_hash_check': False, 'changed_files': []})
    save('PROTECTED_ORIGINAL_FILES_BEFORE.json', protected)
    event('PHASE_A_INTEGRITY_VERIFIED_BEFORE_LABEL_READ', files=len(protected))
    assert LABEL.is_file()
    label_hash = sha(LABEL)
    qc_started = now()
    event('LABEL_QC_READ_STARTED', label_path=str(LABEL), label_sha256=label_hash)
    with LABEL.open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f))
    assert len(header) == 2 and set(header) == {'src_id', 'class'}, 'Label file schema must be exactly src_id,class'
    labels = pd.read_csv(LABEL, dtype=str, keep_default_na=False, na_filter=False, encoding='utf-8-sig')
    target_cfg = load(ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_stage09a2_v1/FORT_WORTH_PHASE_A_INPUT_CONFIG_LABEL_BLIND.json')
    ids = load(ROOT / 'outputs/ijde_revision/stage21c_e4_fort_worth_stage09a2_v1/MODEL_INPUT_ROW_ORDER.json')
    issues = []
    if len(labels) != 18000 or labels.src_id.nunique() != 18000:
        issues.append('Rows/unique IDs not 18000')
    if labels.src_id.eq('').any() or (labels.src_id != labels.src_id.str.strip()).any():
        issues.append('Empty or whitespace source IDs')
    missing = sorted(set(ids) - set(labels.src_id))
    extra = sorted(set(labels.src_id) - set(ids))
    if missing or extra:
        issues.append('Label IDs differ from frozen sample IDs')
    counts = labels['class'].value_counts().to_dict()
    if counts != {'0': 6000, '1': 6000, '2': 6000}:
        issues.append('Class values/counts not exact 0/1/2 x6000')
    qc = {'path': str(LABEL), 'sha256': label_hash, 'first_QC_read_at': qc_started, 'rows': len(labels), 'unique_src_id': labels.src_id.nunique(), 'src_id_dtype': 'string without stripping/conversion', 'class_value_counts': counts, 'missing_ids': missing, 'extra_ids': extra, 'issues': issues}
    save('LABEL_FILE_QC.json', qc)
    if issues:
        save('LABEL_GATE_RESULT.json', {'status': 'FTW_PHASE_B_BLOCKED_LABEL_QC', 'issues': issues, 'label_sha256': label_hash, 'training_calls': 0})
        with (DOC / 'FORT_WORTH_PHASE_B_DATA_REVIEW_ZH.md').open('x', encoding='utf-8') as f:
            f.write('标签基础检查失败，停止。\n' + json.dumps(qc, ensure_ascii=False, indent=2))
        return
    aligned = labels.set_index('src_id').loc[ids].reset_index()
    weights = pd.read_parquet(A / 'ALL18K_SCHEME_B_FROZEN_WEIGHTS.parquet')
    assert weights.src_id.tolist() == ids and weights.sample_id.tolist() == ids
    review = weights[['src_id', 'native_group_id', 'native_group_size']].copy()
    review['class'] = aligned['class'].to_numpy()
    conflicts = []
    groups = []
    for gid, part in review.groupby('native_group_id', sort=False):
        if len(part) <= 1:
            continue
        distinct = sorted(set(part['class']))
        record = {'native_group_id': gid, 'samples': len(part), 'src_ids': json.dumps(part.src_id.tolist()), 'class_values': json.dumps(part['class'].tolist()), 'distinct_class_count': len(distinct), 'class_conflict': len(distinct) > 1}
        groups.append(record)
        if len(distinct) > 1:
            conflicts.append(record)
    assert len(groups) == 130 and sum((g['samples'] for g in groups)) == 260
    pd.DataFrame(groups).to_csv(OUT / 'ALL130_NATIVE_GROUP_LABEL_REVIEW.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(conflicts, columns=list(groups[0])).to_csv(OUT / 'NATIVE_GROUP_CLASS_CONFLICTS.csv', index=False, encoding='utf-8-sig')
    assert sha(LABEL) == label_hash
    if conflicts:
        save('LABEL_GATE_RESULT.json', {'status': 'FTW_PHASE_B_BLOCKED_NATIVE_CLASS_CONFLICT', 'duplicate_groups': 130, 'conflicting_groups': len(conflicts), 'label_sha256': label_hash, 'training_calls': 0, 'performance_evaluation_started': False, 'official_LABEL_REVEAL_STARTED': False})
        with (DOC / 'FORT_WORTH_PHASE_B_DATA_REVIEW_ZH.md').open('x', encoding='utf-8') as f:
            f.write(f'130组中发现{len(conflicts)}组类别冲突，按冻结合同停止。未去重、重标、补点、训练或评价。完整证据见CSV及LABEL_FILE_QC.json。\n')
        event('NATIVE_GROUP_CONFLICT_STOP', conflicting_groups=len(conflicts))
        return
    aligned['class'] = aligned['class'].to_numpy(np.int64)
    aligned['input_row_index'] = np.arange(18000, dtype=np.int64)
    aligned.to_parquet(OUT / 'FTW_LABELS_ALIGNED_FROZEN_ROW_ORDER.parquet', index=False, compression='zstd')
    reveal = now()
    event('LABEL_REVEAL_STARTED', label_QC_read_started=qc_started, label_sha256=label_hash, ID_gate='PASS', class_count_gate='PASS', duplicate_group_conflict_gate='PASS')
    save('LABEL_GATE_RESULT.json', {'status': 'PASS', 'formal_LABEL_REVEAL_STARTED': reveal, 'actual_QC_label_read_started': qc_started, 'chronology': 'Phase A hashes verified, labels first read for required QC, native conflict check passed, then official reveal transition to modelling/evaluation.', 'label_path': str(LABEL), 'label_sha256': label_hash, 'label_rows': 18000, 'unique_src_ids': 18000, 'class_counts': {'0': 6000, '1': 6000, '2': 6000}, 'duplicate_groups': 130, 'conflicting_groups': 0, 'aligned_labels_sha256': sha(OUT / 'FTW_LABELS_ALIGNED_FROZEN_ROW_ORDER.parquet'), 'target_phase_a_predictions_changed': False})
    for p, h in protected.items():
        assert sha(p).lower() == h.lower(), p
if __name__ == '__main__':
    main()
