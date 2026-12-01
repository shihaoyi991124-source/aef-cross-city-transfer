# Project research code; see LICENSE and provenance/source_map.csv.
"""Authorized 25-model Johannesburg test-only inference. No fits or risk refit.
Pinned Python: CONFIGURED_LOCAL_PATH Original inputs are read-only.
"""
import os
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv, gc, hashlib, importlib.metadata, json, platform, sys, time, traceback
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn.metrics as skm
from xgboost import XGBClassifier
import xgboost
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOC = ROOT / 'docs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1'
BASE = ROOT / 'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
SOURCES = ['Shenzhen', 'Kunming', 'Wuhan', 'Xian', 'Beijing']
SEEDS = list(range(20261008, 20261013))
FEATURES = [f'A{i:02d}_{y}' for y in [2020, 2022, 2024] for i in range(64)]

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

def save(p, v):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)

def csv_read(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))

def csv_save(p, rows):
    with Path(p).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def metrics(y, pred, weight=None):
    cm = skm.confusion_matrix(y, pred, labels=[0, 1, 2], sample_weight=weight)
    true = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(tp, true, out=np.zeros(3), where=true != 0)
    f1 = np.divide(2 * tp, true + predicted, out=np.zeros(3), where=true + predicted != 0)
    result = {'accuracy': float(tp.sum() / cm.sum()), 'balanced_accuracy': float(recall.mean()), 'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()), 'weighted_f1': float(np.dot(f1, true) / true.sum()), 'expansion_f1': float(f1[2])}
    for c in range(3):
        result.update({f'class{c}_precision': float(precision[c]), f'class{c}_recall': float(recall[c]), f'class{c}_f1': float(f1[c])})
    assert abs(result['macro_f1'] - skm.f1_score(y, pred, labels=[0, 1, 2], average='macro', sample_weight=weight, zero_division=0)) < 1e-12
    assert abs(result['macro_precision'] - skm.precision_score(y, pred, labels=[0, 1, 2], average='macro', sample_weight=weight, zero_division=0)) < 1e-12
    for i in range(3):
        for j in range(3):
            result[f'cm_{i}{j}'] = int(cm[i, j]) if weight is None else float(cm[i, j])
    return result

def main():
    assert not (OUT / 'FINAL_EXECUTION_AUDIT.json').exists(), 'Completed outputs preserved'
    DOC.mkdir(parents=True, exist_ok=True)
    near = load(OUT / 'evidence/NEAR9_RESULT_VALIDATION.json')
    assert near['status'] == 'NEAR9_NATIVE_INDEX_CHECK_PASS_ONLY' and near['checked_point_years'] == 54
    assert sha(OUT / 'evidence/AUTHOR_PASTED_V2_CONSOLE.txt') == near['raw_console_sha256']
    frozen = load(BASE / 'FREEZE_SHA256.json')
    assert all((sha(p) == v for p, v in frozen.items())), 'Frozen package hash mismatch'
    cfg = load(BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    assert cfg['model_feature_columns'] == FEATURES
    assert cfg['seeds'] == SEEDS and cfg['sources'] == SOURCES and (cfg['feature_dtype'] == 'float32')
    assert cfg['preprocessing'] == 'NONE'
    assert all((sha(BASE / p) == v for p, v in cfg['artifact_sha256'].items()))
    compatibility = load(BASE / 'SOURCE_25_MODEL_COMPATIBILITY.json')
    models = compatibility['models']
    assert len(models) == 25
    expected_env = compatibility['environment']
    env = {'python': platform.python_version(), 'executable': sys.executable, 'packages': {p: importlib.metadata.version(p) for p in expected_env['packages']}, 'xgboost_dll_sha256': sha(Path(xgboost.__file__).parent / 'lib/xgboost.dll')}
    assert env == expected_env, 'Pinned environment mismatch'
    assert all((sha(m['model_path']) == m['sha256'] for m in models))
    assert {(m['source_city'], m['seed']) for m in models} == {(c, s) for c in SOURCES for s in SEEDS}
    ids = load(BASE / 'MODEL_INPUT_ROW_ORDER.json')
    assert len(ids) == len(set(ids)) == 18000
    x = np.load(cfg['matrix_path'], mmap_mode='r', allow_pickle=False)
    assert x.shape == (18000, 192) and x.dtype == np.float32 and np.isfinite(x).all()
    cols = ['sample_id', 'class', 'label', 'block_id', 'native_group_id', 'native_group_size', 'native_equal_weight']
    meta = pq.read_table(cfg['master_path'], columns=cols).to_pydict()
    assert meta['sample_id'] == ids and meta['class'] == meta['label']
    y = np.array(meta['class'], np.int64)
    w = np.array(meta['native_equal_weight'], np.float64)
    assert np.bincount(y, minlength=3).tolist() == [6000] * 3
    assert np.array_equal(w, 1 / np.array(meta['native_group_size']))
    for i, f in enumerate(FEATURES):
        original = pq.read_table(cfg['master_path'], columns=[f])[f].to_numpy()
        assert np.array_equal(x[:, i], original.astype(np.float32))
    splits = csv_read(BASE / 'Johannesburg_BLOCK_SPLITS_FROZEN.csv')
    subset_indices = {}
    for seed in SEEDS:
        mapping = {r['block_id']: r['split'] for r in splits if int(r['seed']) == seed}
        assert len(mapping) == 454 and set(mapping) == set(meta['block_id'])
        for group_key in ['block_id', 'native_group_id']:
            seen = {}
            for i, gid in enumerate(meta[group_key]):
                part = mapping[meta['block_id'][i]]
                seen.setdefault(gid, part)
                assert seen[gid] == part
        parts = {s: np.array([i for i, b in enumerate(meta['block_id']) if mapping[b] == s], np.int64) for s in ['train', 'validation', 'test']}
        assert sorted(np.concatenate(list(parts.values())).tolist()) == list(range(18000))
        assert all((np.all(np.bincount(y[idx], minlength=3) > 0) for idx in parts.values()))
        assert parts['test'].tolist() == cfg['test_indices_by_seed'][str(seed)]
        subset_indices[seed] = parts['test']
    historic_path = ROOT / 'outputs/tables/stage09b_external_single_source.csv'
    input_hashes = {p: sha(p) for p in frozen}
    input_hashes[str(BASE / 'FREEZE_SHA256.json')] = sha(BASE / 'FREEZE_SHA256.json')
    input_hashes[str(historic_path)] = sha(historic_path)
    input_hashes.update({m['model_path']: m['sha256'] for m in models})
    preflight = {'status': 'PASS', 'checked_at_utc': now(), 'input_sha256': input_hashes, 'environment': env, 'models': 25, 'model_input_shape': [18000, 192], 'feature_order': FEATURES, 'preprocessing': 'NONE', 'test_samples_by_seed': {str(s): len(v) for s, v in subset_indices.items()}, 'near9_result': 'PASS_FROM_AUTHOR_PASTED_RAW_CONSOLE_ONLY_9_GROUPS', 'authorization': 'Current author explicitly authorizes frozen-source inference and point/native equal-weight metrics only', 'old_config_inference_enabled_remains_false': True, 'authorization_application': 'New run-specific authorization; historical frozen configuration not edited', 'source_training': False, 'target_reference_training': False, 'risk_refit': False, 'target_normalized_gap': False}
    if not (OUT / 'PREFLIGHT_AND_RUN_AUTHORIZATION.json').exists():
        save(OUT / 'PREFLIGHT_AND_RUN_AUTHORIZATION.json', preflight)
    else:
        assert load(OUT / 'PREFLIGHT_AND_RUN_AUTHORIZATION.json')['input_sha256'] == input_hashes
    metric_names = [k for k in metrics(np.array([0, 1, 2]), np.array([0, 1, 2])) if not k.startswith('cm_')]
    rows = []
    prediction_paths = []
    receipts = []
    deltas = []
    for source in SOURCES:
        for seed in SEEDS:
            record = next((m for m in models if m['source_city'] == source and m['seed'] == seed))
            folder = OUT / 'runs' / f'{source}__{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            pred_path = folder / 'SAMPLE_PREDICTIONS.parquet'
            receipt_path = folder / 'RUN_RECEIPT.json'
            idx = subset_indices[seed]
            target = x[idx]
            if receipt_path.exists():
                receipt = load(receipt_path)
                assert receipt['status'] == 'PASS' and receipt['model_sha256'] == record['sha256']
                assert sha(pred_path) == receipt['prediction_file_sha256']
                saved = pq.read_table(pred_path).to_pydict()
                probability = np.column_stack([np.array(saved[f'prob_class{k}'], np.float32) for k in range(3)])
            else:
                assert not pred_path.exists(), 'Partial saved output preserved; inspect before resuming'
                started = now()
                t = time.perf_counter()
                model = XGBClassifier()
                model.load_model(record['model_path'])
                assert model.n_features_in_ == 192 and model.classes_.tolist() == [0, 1, 2]
                assert model.best_iteration == record['best_iteration']
                probability = model.predict_proba(target, iteration_range=(0, int(model.best_iteration) + 1))
                assert probability.shape == (len(idx), 3) and probability.dtype == np.float32
                assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
                assert np.allclose(probability.sum(axis=1), 1, atol=1e-06, rtol=0)
                predicted = probability.argmax(axis=1).astype(np.int64)
                output = {'sample_id': [ids[i] for i in idx], 'true_class': y[idx], 'predicted_class': predicted, 'source_city': [source] * len(idx), 'target_city': ['Johannesburg'] * len(idx), 'seed': [seed] * len(idx), 'input_row_index': idx, 'block_id': [meta['block_id'][i] for i in idx], 'native_group_id': [meta['native_group_id'][i] for i in idx], 'native_equal_weight': w[idx], 'input_version': ['JH_SCHEME_B_V1'] * len(idx), 'frozen_config_sha256': [sha(BASE / 'JOHANNESBURG_TEST_CONFIG_FROZEN.json')] * len(idx), 'model_sha256': [record['sha256']] * len(idx)}
                output.update({f'prob_class{k}': probability[:, k] for k in range(3)})
                pq.write_table(pa.table(output), pred_path, compression='zstd')
                receipt = {'status': 'PASS', 'source_city': source, 'seed': seed, 'started_at_utc': started, 'finished_at_utc': now(), 'elapsed_seconds': time.perf_counter() - t, 'test_samples': len(idx), 'model_sha256': record['sha256'], 'best_iteration': int(model.best_iteration), 'iteration_range': [0, int(model.best_iteration) + 1], 'loaded_wrapper_n_jobs': model.get_params().get('n_jobs'), 'prediction_dtype': str(probability.dtype), 'probability_bytes_sha256': hashlib.sha256(probability.tobytes()).hexdigest(), 'maximum_probability_sum_error': float(np.max(np.abs(probability.sum(axis=1) - 1))), 'prediction_file_sha256': sha(pred_path), 'input_float32_bytes_sha256': hashlib.sha256(target.tobytes()).hexdigest(), 'test_id_order_sha256': hashlib.sha256('\n'.join((ids[i] for i in idx)).encode()).hexdigest(), 'fit_calls': 0, 'prediction_calls': 1}
                save(receipt_path, receipt)
                del model
                gc.collect()
            predicted = probability.argmax(axis=1).astype(np.int64)
            main = metrics(y[idx], predicted)
            sensitive = metrics(y[idx], predicted, w[idx])
            for mode, values in [('point_weight', main), ('native_equal_weight', sensitive)]:
                rows.append({'source_city': source, 'seed': seed, 'weighting': mode, 'test_samples': len(idx), 'effective_weight_total': float(len(idx) if mode == 'point_weight' else w[idx].sum()), **values})
            delta = {'source_city': source, 'seed': seed}
            for name in metric_names:
                delta[name + '_signed_delta'] = sensitive[name] - main[name]
                delta[name + '_absolute_delta'] = abs(sensitive[name] - main[name])
            deltas.append(delta)
            receipts.append(receipt)
            prediction_paths.append(pred_path)
            print(json.dumps({'source': source, 'seed': seed, 'macro_f1': main['macro_f1'], 'expansion_f1': main['expansion_f1'], 'status': 'PASS'}), flush=True)
    assert len(rows) == 50 and len(receipts) == len(deltas) == 25
    csv_save(OUT / 'ALL_SOURCE_SEED_METRICS.csv', rows)
    csv_save(OUT / 'SENSITIVITY_ABSOLUTE_AND_SIGNED_CHANGES.csv', deltas)
    summary = []
    change_summary = []
    for source in SOURCES:
        for mode in ['point_weight', 'native_equal_weight']:
            part = [r for r in rows if r['source_city'] == source and r['weighting'] == mode]
            out = {'source_city': source, 'weighting': mode, 'n_seeds': 5}
            for name in metric_names:
                v = np.array([r[name] for r in part])
                out[name + '_mean'] = float(v.mean())
                out[name + '_std'] = float(v.std(ddof=1))
            summary.append(out)
        for name in metric_names:
            values = np.array([r[name + '_absolute_delta'] for r in deltas if r['source_city'] == source])
            signed = np.array([r[name + '_signed_delta'] for r in deltas if r['source_city'] == source])
            change_summary.append({'source_city': source, 'metric': name, 'mean_signed_delta': float(signed.mean()), 'mean_absolute_delta': float(values.mean()), 'std_absolute_delta': float(values.std(ddof=1)), 'max_absolute_delta': float(values.max())})
    csv_save(OUT / 'SOURCE_CITY_FIVE_SEED_SUMMARY.csv', summary)
    csv_save(OUT / 'SOURCE_CITY_SENSITIVITY_SUMMARY.csv', change_summary)
    allpred = pa.concat_tables([pq.read_table(p) for p in prediction_paths])
    assert allpred.num_rows == sum((len(v) for v in subset_indices.values())) * 5 == 66080
    pq.write_table(allpred, OUT / 'ALL_SAMPLE_PREDICTIONS.parquet', compression='zstd')
    saved_checks = []
    for path in prediction_paths:
        p = pq.read_table(path).to_pydict()
        source = p['source_city'][0]
        seed = p['seed'][0]
        assert p['sample_id'] == [ids[i] for i in subset_indices[seed]]
        pp = np.column_stack([np.array(p[f'prob_class{k}'], np.float32) for k in range(3)])
        receipt = next((r for r in receipts if r['source_city'] == source and r['seed'] == seed))
        assert hashlib.sha256(pp.tobytes()).hexdigest() == receipt['probability_bytes_sha256']
        group_prob = {}
        for g, v in zip(p['native_group_id'], pp):
            if g in group_prob:
                assert np.array_equal(v, group_prob[g])
            else:
                group_prob[g] = v
        for mode, weight in [('point_weight', None), ('native_equal_weight', np.array(p['native_equal_weight']))]:
            recomputed = metrics(np.array(p['true_class']), pp.argmax(axis=1), weight)
            original = next((r for r in rows if r['source_city'] == source and r['seed'] == seed and (r['weighting'] == mode)))
            assert all((abs(recomputed[k] - original[k]) < 1e-12 for k in recomputed))
        saved_checks.append({'source': source, 'seed': seed, 'saved_probability_bytes_and_metrics': 'PASS'})
    history = csv_read(historic_path)
    context = []
    for source in SOURCES:
        for city in ['Chengdu', 'Hangzhou', 'Johannesburg']:
            part = [r for r in rows if r['source_city'] == source and r['weighting'] == 'point_weight'] if city == 'Johannesburg' else [r for r in history if r['source_city'] == source and r['target_city'] == city]
            assert len(part) == 5
            out = {'source_city': source, 'target_city': city, 'scope': 'Descriptive unmatched-target context only; not a controlled country effect'}
            for metric in ['macro_f1', 'expansion_f1']:
                v = np.array([float(r[metric]) for r in part])
                out[metric + '_mean'] = float(v.mean())
                out[metric + '_std'] = float(v.std(ddof=1))
            context.append(out)
    csv_save(OUT / 'HISTORICAL_EXTERNAL_DESCRIPTIVE_CONTEXT.csv', context)
    assert all((sha(p) == v for p, v in input_hashes.items()))
    audit = {'status': 'JOHANNESBURG_FROZEN_SOURCE_INFERENCE_COMPLETE', 'completed_model_seed_keys': 25, 'unique_model_seed_keys': len({(r['source_city'], r['seed']) for r in receipts}), 'prediction_rows': 66080, 'probability_components': 66080 * 3, 'metrics_rows': 50, 'saved_prediction_checks': saved_checks, 'input_or_model_hash_changes': 0, 'failed_model_keys': [], 'fit_calls': 0, 'prediction_calls_total': sum((r['prediction_calls'] for r in receipts)), 'target_reference_training': 0, 'risk_refits': 0, 'target_normalized_gap_computed': False, 'historical_configuration_not_modified': True, 'manuscript_changes': 0, 'github_push': 0, 'journal_actions': 0, 'gee_evidence_scope': 'Author-run 9 groups/18 points/54 point-years only', 'provenance_warning': 'Actual V2 online source not yet supplied; raw Console and semantic center-coordinate checks archived', 'environment': env, 'run_receipts': receipts, 'finished_at_utc': now()}
    save(OUT / 'FINAL_EXECUTION_AUDIT.json', audit)
    primary = [r for r in summary if r['weighting'] == 'point_weight']
    table = '\n'.join(('| ' + r['source_city'] + ' | ' + ' | '.join((f"{r[m + '_mean']:.6f} ± {r[m + '_std']:.6f}" for m in ['macro_f1', 'expansion_f1', 'macro_precision', 'macro_recall', 'accuracy'])) + ' |' for r in primary))
    maximum = {m: max((r[m + '_absolute_delta'] for r in deltas)) for m in metric_names}
    text = f'# Johannesburg 冻结中国源模型跨国外部评价\n\n状态：**JOHANNESBURG_FROZEN_SOURCE_INFERENCE_COMPLETE**。25/25源×seed成功，66080条测试预测、198240个概率分量已保存；每个seed使用原正式测试块，五源完全同一测试ID。无训练或模型调整。\n\n| 中国源城市 | Macro-F1 | Expansion-F1 | Macro-Precision | Macro-Recall | Accuracy |\n|---|---:|---:|---:|---:|---:|\n' + table + f"Numerical outputs and provenance are recorded in the generated CSV/JSON tables.\n{maximum['macro_f1']:.9f}\n{100 * maximum['macro_f1']:.6f}\n{maximum['expansion_f1']:.9f}\n{100 * maximum['expansion_f1']:.6f}\n"
    with (DOC / 'RESULTS_REPORT_ZH.md').open('x', encoding='utf-8') as f:
        f.write(text)
    with (DOC / 'METHOD_GATE_UPDATE.md').open('x', encoding='utf-8') as f:
        f.write('# 方法门槛更新（不覆盖历史）\n\nNEAR9_NATIVE_INDEX_CHECK_PASS_ONLY：作者提供的V2三年54点年原始Console经解析和本地独立断言通过；仅9组18点，不是全市或所有样本已线上核验。原始中心坐标保留，floor格号与冻结预期一致，无修改容差或点位。V2线上源码缺口单列保留。\n\n当前作者明确批准本轮25模型只读推理；旧冻结配置中的inference_enabled=false不编辑，由PREFLIGHT_AND_RUN_AUTHORIZATION.json记载新运行授权。方案B主分析/像元等权评价依同一测试预测完成。R4旧审计、原CD/HZ结果、源模型和论文均未修改；未训练目标参照或风险模型，无目标归一化gap。\n')
    save(OUT / 'RESULTS_SHA256.json', {str(p): sha(p) for p in sorted(list(OUT.rglob('*')) + list(DOC.iterdir())) if p.is_file()})
    print(json.dumps({'status': audit['status'], 'source_summary': primary, 'maximum_absolute_sensitivity_changes': maximum}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        if not (OUT / 'EXECUTION_FAILURE.json').exists():
            save(OUT / 'EXECUTION_FAILURE.json', {'status': 'FAILED_RETAIN_ALL_EVIDENCE', 'at_utc': now(), 'error': str(e), 'traceback': traceback.format_exc()})
        raise
