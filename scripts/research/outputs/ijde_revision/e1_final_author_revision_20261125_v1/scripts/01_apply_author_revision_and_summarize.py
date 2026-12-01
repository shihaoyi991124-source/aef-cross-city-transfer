# Project research code; see LICENSE and provenance/source_map.csv.
import os
from pathlib import Path
from collections import Counter
import csv, json, hashlib, datetime, copy
P = Path(__file__).resolve().parents[4]
R = P / 'outputs/ijde_revision/e1_final_author_revision_20261125_v1'
D = P / 'docs/ijde_revision/e1_final_author_revision_20261125_v1'
for p in [R / 'scripts', R / 'tables', R / 'audit', R / 'qa', D]:
    p.mkdir(parents=True, exist_ok=True)
if (R / 'E1_FINAL_FREEZE_MANIFEST.json').exists():
    raise RuntimeError('Final version is frozen; do not overwrite or selectively reapply revisions.')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text(encoding='utf-8'))

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')

def csvout(name, rows, fields=None):
    with (R / 'tables' / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
E = P / 'outputs/ijde_revision/e1_exploratory_unblinding_20261125_v1'
Q = P / 'outputs/ijde_revision/e1_disagreement29_review_v2_20261125_v1'
baselinefile = E / 'tables/E1_POINTWISE_COMPARISON_PROVISIONAL.csv'
baseline = read(baselinefile)
assert len(baseline) == len({x['display_id'] for x in baseline}) == len({x['sample_id'] for x in baseline}) == 420
originalmanifest = {x['path']: x['sha256'] for x in load(E / 'DELIVERABLE_SHA256_PROVISIONAL.json')['files']}
for p in [baselinefile, E / 'RESULTS_PROVISIONAL.json', E / 'tables/E1_GROUP_SUMMARY_PROVISIONAL.csv', E / 'EXPLORATORY_PROCESS_AMENDMENT_LOCK.json']:
    assert sha(p) == originalmanifest[p.relative_to(P).as_posix()]
rawfile = Q / 'audit/RAW_29_OBSERVATIONS_VERBATIM.json'
raw = {x['display_id']: x for x in load(rawfile)}
v2audit = load(Q / 'audit/V2_READONLY_EXTRACTION_AUDIT.json')
v2snapshot = Path(v2audit['snapshot'])
assert sha(v2snapshot) == v2audit['sha256']
human = P / 'outputs/ijde_revision/e1_round1_preunblind_qc_20261125_v1/frozen_original/E1_ROUND1_AUTHOR_FILLED_FROZEN.xlsx'
assert sha(human) == '9de190554713ce5dd905df7aeb68c42ba219b778ae08539c909fd4115af6a11e'
norm = P / 'docs/ijde_revision/e1_focused_review75_20261125_v1/E1_BUILT_SURFACE_STANDARD_POST_UNBLIND_V1.md'
assert sha(norm) == v2audit['norm_sha256']
now = datetime.datetime.fromisoformat(load(R / 'AUTHOR_REVISION_CONTRACT.json')['recorded_at_utc']) if (R / 'AUTHOR_REVISION_CONTRACT.json').exists() else datetime.datetime.now(datetime.timezone.utc)
timestamp = now.isoformat()
local = now.astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
confirmation = 'Six imagery-supported post-unblinding amendments were recorded in the frozen reference-review contract; this text is not imagery evidence.'
(R / 'AUTHOR_CONFIRMATION_SOURCE.txt').write_text(confirmation, encoding='utf-8')
changes = {'KM_015': {2020: ('BUILT', 'NON_BUILT')}, 'KM_016': {2020: ('BUILT', 'NON_BUILT'), 2022: ('BUILT', 'NON_BUILT')}, 'BJ_004': {2024: ('NON_BUILT', 'BUILT')}, 'BJ_005': {2020: ('NON_BUILT', 'BUILT'), 2022: ('NON_BUILT', 'BUILT'), 2024: ('NON_BUILT', 'BUILT')}, 'CD_032': {2024: ('NON_BUILT', 'BUILT')}, 'HZ_053': {2024: ('BUILT', 'NON_BUILT')}}
reasons = {'KM_015': '作者确认2020裸露地面应为非建设；只改授权的2020，不从V2的2021记录改2022。', 'KM_016': '作者确认2020及2022裸地/施工早期状态为非建设；2024保持首轮建设，未补写其实际影像日期。', 'BJ_004': '作者确认2024建设状态，修正首轮非建设；不另推定建设材质或覆盖比例。', 'BJ_005': '作者确认三年道路建设地表支持建设；按授权调整，不虚构道路材质、图像来源或像元覆盖率。', 'CD_032': '作者确认2024建筑支持建设，修正首轮非建设；2020/2022不改，本项不自动解决其位置描述问题。', 'HZ_053': '作者确认2024非建设，修正首轮建设；现有V2只写“非建设”未记日期，按本轮确认登记，不从2022观察推断2024。'}
zh = {'BUILT': '建设', 'NON_BUILT': '非建设', 'MIXED': '混合', 'UNCERTAIN': '不确定', 'NO_IMAGE': '无合适影像', 'BLANK': ''}
code = {v: k for k, v in zh.items()}
by = {x['display_id']: x for x in baseline}
assert set(changes).issubset(by)
approved = {}
patch = []
for sid, c in changes.items():
    assert by[sid]['primary_state_only_outcome'] == 'DISAGREE'
    for y, (old, new) in c.items():
        assert by[sid][f'human_code_{y}'] == old
        note = raw[sid][f"v2_raw_{dict(zip([2020, 2022, 2024], 'MNO'))[y]}_{y}_observation"]
        row = {'version': 'AUTHOR_REVISED_POST_UNBLIND_V1', 'display_id': sid, 'sample_id': by[sid]['sample_id'], 'city': by[sid]['city'], 'year': y, 'before_code': old, 'after_code': new, 'before_Chinese': zh[old], 'after_Chinese': zh[new], 'author_confirmed': True, 'author_confirmation_source': 'AUTHOR_CONFIRMATION_SOURCE.txt', 'confirmation_recorded_at_utc': timestamp, 'version_time_china': local, 'reason': reasons[sid], 'existing_V2_observation_verbatim': note, 'documentary_source': str(v2snapshot), 'documentary_source_sha256': sha(v2snapshot), 'source_cell': dict(zip([2020, 2022, 2024], 'MNO'))[y] + str(raw[sid]['v2_excel_row']), 'historical_imagery_evidence_support': 'AUTHOR_CONFIRMED', 'image_capture_date_metadata': 'ONLY_AS_RECORDED_IN_VERBATIM_OBSERVATION_NOT_INVENTED', 'image_provider': 'NOT_RECORDED', 'screenshot_or_scene_reference': 'NOT_RECORDED', 'GSD_evidence': 'NOT_RECORDED', 'independent_file_level_imagery_audit': 'NOT_ESTABLISHED_IN_THIS_STAGE', 'original_files_modified': False}
        patch.append(row)
    approved[sid] = {'state_changes': c, 'reason': reasons[sid]}
assert len(patch) == 9 and len(changes) == 6
dump(R / 'AUTHOR_REVISION_CONTRACT.json', {'version': 'E1_AUTHOR_REVISED_POST_UNBLIND_V1', 'status': 'E1_AUTHOR_CLOSED', 'recorded_at_utc': timestamp, 'recorded_at_china': local, 'author_confirmation_source_sha256': sha(R / 'AUTHOR_CONFIRMATION_SOURCE.txt'), 'only_six_sample_ids': list(changes), 'year_state_cells_changed': 9, 'primary_rules': 'Same class-conditioned required-year assessment as frozen first-round exploratory protocol. No evidence-qualified-coverage claim from the state denominator.', 'remaining414_points': 'Keep all original values, even if later text notes mention missing or ambiguous imagery.', 'evidence_boundary': 'Six evidence-supported corrections are explicitly author confirmed. Precise imagery metadata were not newly supplied; no screenshots/provider/GSD fabricated. Author confirmation is not claimed as complete file-level provenance verification.', 'new_review_tasks': 0, 'resampling': 0, 'model_training': 0})
csvout('E1_POST_UNBLIND_CHANGELOG_9_YEAR_STATES.csv', patch)
BN = {'BUILT', 'NON_BUILT'}

def ref(v):
    if v == ['NON_BUILT'] * 3:
        return '0'
    if v == ['BUILT'] * 3:
        return '1'
    if v[0] == 'NON_BUILT' and v[2] == 'BUILT':
        return '2'
    if all((a in BN for a in v)) or (v[0] == 'BUILT' and v[2] == 'NON_BUILT'):
        return 'OTHER_PATTERN'
    return 'UNRESOLVED'

def evaluate(c, v):
    req = [0, 2] if c == 2 else [0, 1, 2]
    if not all((v[j] in BN for j in req)):
        return 'UNRESOLVED_REQUIRED_YEAR'
    ok = v == ['NON_BUILT'] * 3 if c == 0 else v == ['BUILT'] * 3 if c == 1 else v[0] == 'NON_BUILT' and v[2] == 'BUILT'
    return 'MATCH' if ok else 'DISAGREE'
round1 = []
revised = []
comparison = []
for b in baseline:
    sid = b['display_id']
    old = [b[f'human_code_{y}'] for y in [2020, 2022, 2024]]
    new = list(old)
    for y, (a, z) in changes.get(sid, {}).items():
        new[[2020, 2022, 2024].index(y)] = z
    c = int(b['consensus_class'])
    o1 = evaluate(c, old)
    o2 = evaluate(c, new)
    assert o1 == b['primary_state_only_outcome'] and ref(old) == b['state_derived_reference']
    a = copy.deepcopy(b)
    n = copy.deepcopy(b)
    for y, z in zip([2020, 2022, 2024], new):
        n[f'human_code_{y}'] = z
        n[f'human_raw_{y}'] = zh[z]
    n['state_derived_reference'] = ref(new)
    n['primary_state_only_outcome'] = o2
    n['status'] = 'AUTHOR_REVISED_POST_UNBLIND'
    n['required_years_state_assessable'] = o2 != 'UNRESOLVED_REQUIRED_YEAR'
    n['secondary_three_class_comparison'] = ('MATCH' if int(ref(new)) == c else 'DISAGREE') if ref(new) in ['0', '1', '2'] else ref(new)
    n['image_evidence_qualified'] = 'NOT_ESTABLISHED'
    n['author_confirmation_support'] = 'AUTHOR_CONFIRMED_CORRECTION_SUPPORT' if sid in changes else 'NO_NEW_CONFIRMATION_UNCHANGED_RECORD'
    round1.append(a)
    revised.append(n)
    comparison.append({'display_id': sid, 'sample_id': b['sample_id'], 'city': b['city'], 'city_cn': b['city_cn'], 'longitude': b['longitude'], 'latitude': b['latitude'], 'consensus_class_UNCHANGED': c, **{f'round1_{y}': b[f'human_raw_{y}'] for y in [2020, 2022, 2024]}, **{f'author_revised_{y}': zh[z] for y, z in zip([2020, 2022, 2024], new)}, 'round1_reference_class': ref(old), 'author_revised_reference_class': ref(new), 'round1_outcome': o1, 'author_revised_outcome': o2, 'author_revision_applied': sid in changes, 'author_confirmation_for_correction': True if sid in changes else 'NOT_APPLICABLE_UNCHANGED_RECORD', 'source_evidence_status': 'AUTHOR_CONFIRMED_SUPPORT_PARTIAL_DOCUMENTATION' if sid in changes else 'NO_NEW_PROVENANCE_VERIFICATION', 'full_file_level_imagery_verification': 'NOT_ESTABLISHED', 'revision_version': 'E1_AUTHOR_REVISED_POST_UNBLIND_V1', 'reason_if_revised': reasons.get(sid, ''), 'original_quality_note': b['quality_note_original'], 'original_comment': b['comment_original'], 'original_issue_flags_retained': b['issue_flags']})
csvout('E1_420_POINTWISE_ROUND1_AND_AUTHOR_REVISED.csv', comparison)
csvout('E1_AUTHOR_REVISED_STATE_RECORDS_420.csv', revised)
csvout('E1_REMAINING_DISAGREEMENTS_23_UNCHANGED.csv', [x for x in comparison if x['author_revised_outcome'] == 'DISAGREE'])
csvout('E1_UNRESOLVED_4_UNCHANGED.csv', [x for x in comparison if x['author_revised_outcome'] == 'UNRESOLVED_REQUIRED_YEAR'])
cities = list(dict.fromkeys((x['city'] for x in baseline)))
summaries = []
matrices = []
for version, data in [('ROUND1_FROZEN', round1), ('AUTHOR_REVISED_POST_UNBLIND', revised)]:
    groups = [('overall', 'ALL', data)] + [('city', ct, [r for r in data if r['city'] == ct]) for ct in cities] + [('consensus_class', str(c), [r for r in data if int(r['consensus_class']) == c]) for c in range(3)] + [('city_by_class', ct + '|' + str(c), [r for r in data if r['city'] == ct and int(r['consensus_class']) == c]) for ct in cities for c in range(3)]
    for typ, key, g in groups:
        n = len(g)
        a = sum((r['primary_state_only_outcome'] == 'MATCH' for r in g))
        dis = sum((r['primary_state_only_outcome'] == 'DISAGREE' for r in g))
        u = sum((r['primary_state_only_outcome'] == 'UNRESOLVED_REQUIRED_YEAR' for r in g))
        dd = a + dis
        cc = sum((r['state_derived_reference'] in ['0', '1', '2'] for r in g))
        aa = sum((r['state_derived_reference'] == str(r['consensus_class']) for r in g))
        assert a + dis + u == n
        summaries.append({'version': version, 'group_type': typ, 'group': key, 'n_selected': n, 'state_assessable_D': dd, 'matching_A': a, 'discordant': dis, 'unresolved_U': u, 'state_agreement_A_over_D': a / dd if dd else '', 'matching_fraction_A_over_all_n': a / n, 'secondary_012_denominator': cc, 'secondary_012_matching': aa, 'secondary_012_agreement': aa / cc if cc else '', 'other_pattern_count': sum((r['state_derived_reference'] == 'OTHER_PATTERN' for r in g)), 'unresolved_reference_count': sum((r['state_derived_reference'] == 'UNRESOLVED' for r in g)), 'formal_image_provenance_qualified_n': 'NOT_ESTABLISHED', 'formal_independent_accuracy': 'NOT_ESTIMATED'})
        for rr in ['0', '1', '2', 'OTHER_PATTERN', 'UNRESOLVED']:
            for c in range(3):
                matrices.append({'version': version, 'group_type': typ, 'group': key, 'row_reference_class': rr, 'column_original_consensus_class': c, 'count': sum((r['state_derived_reference'] == rr and int(r['consensus_class']) == c for r in g)), 'group_selected_n': n, 'orientation': 'row_reference_column_original_consensus'})
csvout('E1_STATISTICS_ALL_GROUPS_BOTH_VERSIONS.csv', summaries)
csvout('E1_CONFUSION_MATRICES_ALL_GROUPS_BOTH_VERSIONS.csv', matrices)
oldsum = read(E / 'tables/E1_GROUP_SUMMARY_PROVISIONAL.csv')
for x in summaries:
    if x['version'] != 'ROUND1_FROZEN':
        continue
    y = next((r for r in oldsum if r['group_type'] == x['group_type'] and r['group'] == x['group']))
    for a, b in [('n_selected', 'n_selected'), ('state_assessable_D', 'state_assessable_D'), ('matching_A', 'matching_A'), ('discordant', 'discordant'), ('unresolved_U', 'unresolved_required_years_U')]:
        assert x[a] == int(y[b])
    assert abs(x['state_agreement_A_over_D'] - float(y['state_only_agreement_A_over_D'])) < 1e-15
overall = [x for x in summaries if x['group_type'] == 'overall']
expectation = {'matching_A': 393, 'state_assessable_D': 416, 'discordant': 23, 'unresolved_U': 4}
actual = next((x for x in overall if x['version'] == 'AUTHOR_REVISED_POST_UNBLIND'))
assert all((actual[k] == v for k, v in expectation.items())), 'Author expectation not reproduced; do not tune result.'
diff = [x for x in comparison if x['author_revision_applied']]
assert len(diff) == 6
assert sum((x[f'round1_{y}'] != x[f'author_revised_{y}'] for x in comparison for y in [2020, 2022, 2024])) == 9
for x in comparison:
    if x['display_id'] not in changes:
        assert all((x[f'round1_{y}'] == x[f'author_revised_{y}'] for y in [2020, 2022, 2024]))
input_paths = [baselinefile, E / 'RESULTS_PROVISIONAL.json', E / 'tables/E1_GROUP_SUMMARY_PROVISIONAL.csv', E / 'EXPLORATORY_PROCESS_AMENDMENT_LOCK.json', rawfile, Q / 'audit/V2_READONLY_EXTRACTION_AUDIT.json', v2snapshot, human, norm]
dump(R / 'INPUT_AND_CODE_SHA256.json', {'files': [{'path': str(p), 'sha256': sha(p)} for p in input_paths], 'analysis_code_sha256': sha(Path(__file__))})
result = {'status': 'E1_CLOSED_AUTHOR_CONFIRMED_POST_UNBLIND_REVISION', 'recorded_at_china': local, 'first_round': overall[0], 'author_revised': actual, 'samples_modified': 6, 'year_state_cells_modified': 9, 'other_points_unchanged': 414, 'author_expected_counts_independently_reproduced': True, 'new_formal_image_accuracy_claim': False, 'formal_provenance_qualified_n': 'NOT_ESTABLISHED', 'no_new_manual_review_tasks': True}
dump(R / 'E1_FINAL_RESULTS.json', result)
print(json.dumps({'overall': overall, 'city_revised': [x for x in summaries if x['version'] == 'AUTHOR_REVISED_POST_UNBLIND' and x['group_type'] == 'city'], 'class_revised': [x for x in summaries if x['version'] == 'AUTHOR_REVISED_POST_UNBLIND' and x['group_type'] == 'consensus_class'], 'changed_samples': 6, 'changed_state_cells': 9}, ensure_ascii=False, indent=2))
