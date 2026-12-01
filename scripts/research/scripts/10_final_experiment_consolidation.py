# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage 10: final experiment consolidation and paper evidence mapping.

This script performs file discovery, hashing, frozen-result extraction,
cross-stage consistency checks, and paper inventory generation only.  It does
not import model libraries, train models, tune parameters, or alter any frozen
Stage 02--09B artifact.
"""
from __future__ import annotations
import os
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'outputs' / 'tables'
FIGURES = ROOT / 'outputs' / 'figures'
LOGS = ROOT / 'outputs' / 'logs'
FROZEN = ROOT / 'outputs' / 'frozen_external'
PROCESSED = ROOT / 'data' / 'processed'
FINAL = ROOT / 'outputs' / 'final'
MANIFEST_CSV = FINAL / 'final_experiment_manifest.csv'
MANIFEST_JSON = FINAL / 'final_experiment_manifest.json'
CORE_RESULTS = FINAL / 'frozen_core_results.csv'
FIGURE_INVENTORY = FINAL / 'paper_figure_inventory.csv'
TABLE_INVENTORY = FINAL / 'paper_table_inventory.csv'
MAIN_SUPPLEMENT = FINAL / 'main_vs_supplement_inventory.csv'
REPORT = LOGS / 'stage10_final_consolidation_report.txt'
STAGE_ORDER = {'Stage02': 2, 'Stage03': 3, 'Stage03B': 4, 'Stage04': 5, 'Stage05': 6, 'Stage06': 7, 'Stage07': 8, 'Stage07B': 9, 'Stage08': 10, 'Stage09A': 11, 'Stage09B': 12}
EXPERIMENTS = {'Stage02': 'Development dataset construction', 'Stage03': 'Two-city baseline', 'Stage03B': 'Domain-shift robustness audit', 'Stage04': 'Few-shot target adaptation', 'Stage05': 'Directed transfer mechanism analysis', 'Stage06': 'Five-city dataset integration', 'Stage07': 'Five-city directed transfer matrix', 'Stage07B': 'Transfer robustness and decomposition', 'Stage08': 'Label-free risk and multi-source transfer', 'Stage09A': 'External-target dataset audit', 'Stage09B': 'Frozen external validation'}
CLAIMS = {'Stage02': 'Dataset integrity and spatially disjoint evaluation base', 'Stage03': 'Initial same-city and two-city transfer evidence', 'Stage03B': 'Domain signature robustness and target-normalized gaps', 'Stage04': 'C6', 'Stage05': 'C2; C3', 'Stage06': 'Seven-city role-separated data foundation', 'Stage07': 'C1; C2; C3', 'Stage07B': 'C4; C5', 'Stage08': 'C7; C9', 'Stage09A': 'External validation data integrity', 'Stage09B': 'C8; C10'}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest().upper()

def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()

def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.10f')

def infer_stage(path: Path) -> str:
    name = path.name.lower()
    relative = rel(path).lower()
    if 'stage09b' in name or 'frozen_external' in relative or (path.parent == FIGURES and name[:2].isdigit() and (40 <= int(name[:2]) <= 45)):
        return 'Stage09B'
    if 'stage09a' in name or name == 'stage09_external_manifest.csv' or 'external_aef_195d' in name:
        return 'Stage09A'
    if 'stage08' in name or (path.parent == FIGURES and name[:2].isdigit() and (32 <= int(name[:2]) <= 39)):
        return 'Stage08'
    if 'stage07b' in name or (path.parent == FIGURES and name[:2].isdigit() and (26 <= int(name[:2]) <= 31)):
        return 'Stage07B'
    if 'stage07' in name or (path.parent == FIGURES and name[:2].isdigit() and (19 <= int(name[:2]) <= 25)):
        return 'Stage07'
    if 'stage06' in name or 'multicity_' in name or name in {'fivecity_aef_195d.parquet', 'wuhan_aef_195d.parquet', 'xian_aef_195d.parquet', 'beijing_aef_195d.parquet'}:
        return 'Stage06'
    if name.startswith(('directed_support', 'support_', 'representation_diversity', 'domain_discrepancy', 'transfer_mechanism', 'yearly_support')) or name == 'transfer_asymmetry_report.txt' or (path.parent == FIGURES and name[:2].isdigit() and (13 <= int(name[:2]) <= 18)):
        return 'Stage05'
    if name.startswith('fewshot') or (path.parent == FIGURES and name[:2].isdigit() and (9 <= int(name[:2]) <= 12)):
        return 'Stage04'
    if name.startswith(('domain_yearly', 'domain_per_class', 'target_normalized_transfer_gap')) or name == 'domain_shift_audit_report.txt' or (path.parent == FIGURES and name[:2].isdigit() and (7 <= int(name[:2]) <= 8)):
        return 'Stage03B'
    if name.startswith(('baseline_', 'cross_city_degradation', 'domain_classifier', 'spatial_split', 'temporal_feature')) or name == 'baseline_report.txt' or (path.parent == FIGURES and name[:2].isdigit() and (1 <= int(name[:2]) <= 6)):
        return 'Stage03'
    if name in {'dataset_summary.csv', 'dataset_audit.txt', 'shenzhen_aef_195d.parquet', 'kunming_aef_195d.parquet'}:
        return 'Stage02'
    raise RuntimeError(f'Cannot infer stage for {relative}')

def artifact_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == '.csv':
        return 'table'
    if suffix == '.png':
        return 'figure'
    if suffix == '.txt':
        return 'log' if path.parent == LOGS else 'manifest'
    if suffix == '.parquet':
        return 'dataset' if path.parent == PROCESSED or PROCESSED in path.parents else 'prediction_dataset'
    return 'artifact'

def paper_section(stage: str, path: Path) -> str:
    name = path.name.lower()
    if stage in {'Stage02', 'Stage06', 'Stage09A'}:
        return '2. Study Areas and Data'
    if 'domain' in name:
        return '4.2 Geographic domain signatures'
    if stage == 'Stage04':
        return '4.6 Few-shot recovery'
    if stage == 'Stage05':
        return '4.3-4.4 Transfer asymmetry and representation mismatch'
    if stage == 'Stage07':
        return '4.1-4.4 Multi-city performance and mismatch'
    if stage == 'Stage07B':
        return '4.5 Robustness and decomposition'
    if stage == 'Stage08':
        return '4.7-4.8 Risk estimation and multi-source generalization'
    if stage == 'Stage09B':
        return '4.9 External validation'
    return 'Supplementary methods/results'
MAIN_TABLES = {'dataset_summary.csv', 'multicity_dataset_summary.csv', 'stage09a_external_dataset_summary.csv', 'stage07_domain_classifier.csv', 'stage07_pair_mechanism.csv', 'stage07_source_transferability.csv', 'stage07_target_difficulty.csv', 'stage07b_qap_results.csv', 'stage07b_leave_one_city_out.csv', 'stage07b_within_target_ranking.csv', 'stage07b_source_selection_hits.csv', 'fewshot_summary.csv', 'stage08_risk_model_metrics.csv', 'stage08_multisource_comparison.csv', 'stage09b_external_risk_validation.csv', 'stage09b_external_summary.csv'}
SUPPLEMENT_TABLES = {'baseline_summary.csv', 'domain_classifier_summary.csv', 'domain_yearly_audit.csv', 'domain_per_class_audit.csv', 'temporal_feature_contribution.csv', 'fewshot_recovery.csv', 'stage07_same_city_runs.csv', 'stage07_cross_city_runs.csv', 'stage07_directed_support_distance.csv', 'stage07_target_normalized_gap.csv', 'stage07_transfer_matrix_macro_f1.csv', 'stage07_transfer_matrix_expansion_f1.csv', 'stage07b_centered_correlations.csv', 'stage07b_fixed_effect_models.csv', 'stage07b_pair_asymmetry.csv', 'stage07b_source_representation_diversity.csv', 'stage07b_within_source_target_difficulty.csv', 'stage08_expansion_risk_metrics.csv', 'stage08_fold_ranking.csv', 'stage08_high_risk_classification.csv', 'stage08_label_free_pair_features.csv', 'stage08_multisource_summary.csv', 'stage08_proxy_validation.csv', 'stage09b_external_pair_results.csv', 'stage09b_external_single_source.csv', 'stage09b_external_same_city.csv', 'stage09b_external_high_risk.csv', 'stage09b_external_multisource.csv', 'stage09b_external_ensemble.csv', 'stage09b_external_split_audit.csv', 'directed_support_distance.csv', 'support_error_analysis.csv', 'transfer_mechanism_summary.csv', 'yearly_support_asymmetry.csv', 'representation_diversity.csv', 'domain_discrepancy.csv'}
MAIN_FIGURE_NUMBERS = {9, 10, 11, 12, 19, 20, 21, 22, 25, 26, 27, 33, 36, 40, 42}
DO_NOT_USE_FIGURE_NUMBERS = {4, 5, 6}

def assignment(path: Path) -> tuple[str, str]:
    kind = artifact_type(path)
    name = path.name.lower()
    if kind in {'log', 'dataset', 'prediction_dataset', 'manifest'}:
        return ('PROCESS_ONLY', 'Reproducibility or audit artifact; not a paper display item')
    if kind == 'figure':
        number = int(name[:2]) if name[:2].isdigit() else -1
        if number in MAIN_FIGURE_NUMBERS:
            return ('MAIN', 'Source panel for a proposed main-text figure')
        if number in DO_NOT_USE_FIGURE_NUMBERS:
            return ('DO_NOT_USE', 'Superseded or threshold-saturated evidence')
        return ('SUPPLEMENT', 'Secondary, detailed, sensitivity, or exploratory figure')
    if name in MAIN_TABLES:
        return ('MAIN', 'Primary source for a proposed main-text table or claim')
    if name in SUPPLEMENT_TABLES:
        return ('SUPPLEMENT', 'Detailed or secondary result suitable for Supplementary')
    if any((token in name for token in ('all_runs', 'spatial_split', 'pair_seed', 'risk_oof', 'multisource_runs', 'block_splits', 'calibrators', 'manifest', 'norm_summary', 'temporal_summary'))):
        return ('PROCESS_ONLY', 'Run-level, split, calibration, or audit support')
    return ('SUPPLEMENT', 'Existing result artifact retained for traceability')

def build_manifest() -> pd.DataFrame:
    roots = [TABLES, FIGURES, LOGS, FROZEN, PROCESSED]
    paths = sorted({path for root in roots for path in root.rglob('*') if path.is_file() and path.resolve() != REPORT.resolve()})
    rows: list[dict[str, Any]] = []
    for path in paths:
        stage = infer_stage(path)
        use, rationale = assignment(path)
        rows.append({'stage': stage, 'experiment': EXPERIMENTS[stage], 'artifact_type': artifact_type(path), 'filename': path.name, 'relative_path': rel(path), 'file_size_bytes': path.stat().st_size, 'sha256': sha256(path), 'exists': True, 'status': 'FROZEN', 'development_or_external': 'external' if stage in {'Stage09A', 'Stage09B'} else 'development', 'main_or_supplement': use, 'paper_relevance': rationale, 'paper_section': paper_section(stage, path), 'core_claim': CLAIMS[stage], 'notes': 'No Stage10 modification to frozen artifact'})
    output = pd.DataFrame(rows)
    output['_order'] = output.stage.map(STAGE_ORDER)
    return output.sort_values(['_order', 'artifact_type', 'relative_path']).drop(columns='_order').reset_index(drop=True)

def core_row(section: str, result_id: str, entity: str, metric: str, value: float | int | None, value_text: str, unit: str, judgment: str, source: Path, source_filter: str, notes: str='') -> dict[str, Any]:
    return {'section': section, 'result_id': result_id, 'entity': entity, 'metric': metric, 'value': value, 'value_text': value_text, 'unit': unit, 'judgment': judgment, 'source_path': rel(source), 'source_filter': source_filter, 'notes': notes}

def extract_stage07_association(report_text: str, heading: str) -> dict[str, float]:
    block_match = re.search(f'{re.escape(heading)}.*?Spearman rho=([-+0-9.eE]+), p=([-+0-9.eE]+), pair-bootstrap 95% CI=\\[([-+0-9.eE]+), ([-+0-9.eE]+)\\].*?Pearson r=([-+0-9.eE]+), p=([-+0-9.eE]+), pair-bootstrap 95% CI=\\[([-+0-9.eE]+), ([-+0-9.eE]+)\\]', report_text, flags=re.S)
    if block_match is None:
        raise RuntimeError(f'Could not extract {heading} from Stage07 report')
    keys = ['spearman_rho', 'spearman_p', 'spearman_ci_low', 'spearman_ci_high', 'pearson_r', 'pearson_p', 'pearson_ci_low', 'pearson_ci_high']
    return dict(zip(keys, map(float, block_match.groups())))

def build_core_results() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    development = pd.read_parquet(PROCESSED / 'FiveCity_AEF_195D.parquet', columns=['sample_id', 'city', 'class'], engine='pyarrow')
    city_counts = development.city.value_counts()
    class_counts = development['class'].value_counts()
    rows.extend([core_row('A Development dataset', 'A01', 'Development', 'cities', development.city.nunique(), '', 'count', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'unique city'), core_row('A Development dataset', 'A02', 'Development', 'samples_per_city', int(city_counts.min()), '', 'samples', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'city value_counts; all equal'), core_row('A Development dataset', 'A03', 'Development', 'total_samples', len(development), '', 'samples', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'row count'), core_row('A Development dataset', 'A04', 'Class 0', 'class_total', int(class_counts[0]), '', 'samples', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'class == 0'), core_row('A Development dataset', 'A05', 'Class 1', 'class_total', int(class_counts[1]), '', 'samples', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'class == 1'), core_row('A Development dataset', 'A06', 'Class 2', 'class_total', int(class_counts[2]), '', 'samples', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'class == 2'), core_row('A Development dataset', 'A07', 'AEF', 'main_dimensions', 192, '', 'dimensions', 'FROZEN', PROCESSED / 'FiveCity_AEF_195D.parquet', 'A00..A63 for 2020/2022/2024', 'Temporal cosine fields excluded from the main representation')])
    domain_path = TABLES / 'stage07_domain_classifier.csv'
    domain = pd.read_csv(domain_path)
    rows.extend([core_row('B Domain signature', 'B01', 'Five-city classifier', 'accuracy_mean', domain.accuracy.mean(), '', 'proportion', 'STRONG GEOGRAPHIC/DOMAIN SIGNATURE EVIDENCE', domain_path, 'mean across five seeds'), core_row('B Domain signature', 'B02', 'Five-city classifier', 'macro_f1_mean', domain.macro_f1.mean(), '', 'proportion', 'STRONG GEOGRAPHIC/DOMAIN SIGNATURE EVIDENCE', domain_path, 'mean across five seeds')])
    same_path = TABLES / 'stage07_same_city_runs.csv'
    same = pd.read_csv(same_path)
    same = same.loc[(same.model == 'XGBoost') & (same.feature_set == 'AEF-192')]
    for city, group in same.groupby('source_city'):
        rows.append(core_row('C Same-city performance', f'C_{city}_M', city, 'same_city_macro_f1_mean', group.macro_f1.mean(), '', 'F1', 'FROZEN', same_path, f'source_city={city}; XGBoost; AEF-192; mean 5 seeds'))
        rows.append(core_row('C Same-city performance', f'C_{city}_E', city, 'same_city_expansion_f1_mean', group.expansion_f1.mean(), '', 'F1', 'FROZEN', same_path, f'source_city={city}; XGBoost; AEF-192; mean 5 seeds'))
    mechanism_path = TABLES / 'stage07_pair_mechanism.csv'
    mechanism = pd.read_csv(mechanism_path)
    for metric, prefix in [('cross_macro_f1_mean', 'Macro-F1'), ('cross_expansion_f1_mean', 'Expansion-F1')]:
        best = mechanism.loc[mechanism[metric].idxmax()]
        worst = mechanism.loc[mechanism[metric].idxmin()]
        rows.extend([core_row('D 20-direction transfer', f'D_{prefix}_MIN', '20 development pairs', f'{prefix}_min', mechanism[metric].min(), '', 'F1', 'FROZEN', mechanism_path, f'min({metric})', f'Worst pair {worst.direction}'), core_row('D 20-direction transfer', f'D_{prefix}_MAX', '20 development pairs', f'{prefix}_max', mechanism[metric].max(), '', 'F1', 'FROZEN', mechanism_path, f'max({metric})', f'Best pair {best.direction}'), core_row('D 20-direction transfer', f'D_{prefix}_BEST', 'Best pair', f'{prefix}_best_pair', None, str(best.direction), 'direction', 'FROZEN', mechanism_path, f'argmax({metric})'), core_row('D 20-direction transfer', f'D_{prefix}_WORST', 'Worst pair', f'{prefix}_worst_pair', None, str(worst.direction), 'direction', 'FROZEN', mechanism_path, f'argmin({metric})')])
    source_path = TABLES / 'stage07_source_transferability.csv'
    source = pd.read_csv(source_path).sort_values('source_rank_macro_f1')
    rows.append(core_row('D 20-direction transfer', 'D_SOURCE_RANK', 'Sources', 'transferability_ranking', None, ' > '.join(source.source_city), 'ranking', 'FROZEN', source_path, 'sort source_rank_macro_f1 ascending'))
    target_path = TABLES / 'stage07_target_difficulty.csv'
    target = pd.read_csv(target_path).sort_values('target_difficulty_rank_macro_gap')
    rows.append(core_row('D 20-direction transfer', 'D_TARGET_RANK', 'Targets', 'difficulty_ranking', None, ' > '.join(target.target_city), 'ranking hardest to easiest', 'FROZEN', target_path, 'sort target_difficulty_rank_macro_gap ascending'))
    stage07_report = LOGS / 'stage07_multicity_transfer_report.txt'
    report_text = stage07_report.read_text(encoding='utf-8')
    h1 = extract_stage07_association(report_text, 'Primary H1 association')
    h2 = extract_stage07_association(report_text, 'Primary H2 association')
    for label, values, entity in [('Macro', h1, 'Support distance vs Macro gap'), ('Expansion', h2, 'Class2 distance vs Expansion gap')]:
        for metric, value in values.items():
            rows.append(core_row('E Representation mismatch', f'E_{label}_{metric}', entity, metric, value, '', 'statistic', 'SUPPORTED', stage07_report, f'{label} primary association'))
    qap_path = TABLES / 'stage07b_qap_results.csv'
    qap = pd.read_csv(qap_path)
    for label, distance, outcome in [('Macro', 'support_distance_mean', 'macro_f1_gap_mean'), ('Expansion', 'class2_support_distance_mean', 'expansion_f1_gap_mean')]:
        row = qap.loc[(qap.test_type == 'association QAP') & (qap.distance_column == distance) & (qap.outcome_column == outcome)].iloc[0]
        for metric in ['observed_statistic', 'exact_qap_one_sided_p', 'exact_qap_two_sided_p']:
            rows.append(core_row('F QAP robustness', f'F_{label}_{metric}', f'{label} QAP', metric, float(row[metric]), '', 'statistic', 'ROBUST TO EXACT NODE-LABEL QAP', qap_path, f'distance={distance}; outcome={outcome}'))
    loco_path = TABLES / 'stage07b_leave_one_city_out.csv'
    loco = pd.read_csv(loco_path)
    rows.extend([core_row('F QAP robustness', 'F_LOCO_MACRO_POS', 'LOCO', 'positive_macro_rho', int((loco.macro_spearman_rho > 0).sum()), '', 'cities / 5', 'ROBUST', loco_path, 'count macro_spearman_rho > 0'), core_row('F QAP robustness', 'F_LOCO_EXP_POS', 'LOCO', 'positive_expansion_rho', int((loco.expansion_spearman_rho > 0).sum()), '', 'cities / 5', 'ROBUST', loco_path, 'count expansion_spearman_rho > 0'), core_row('F QAP robustness', 'F_LOCO_REMOVE_KM', 'LOCO remove Kunming', 'macro_spearman_rho', float(loco.loc[loco.removed_city == 'Kunming', 'macro_spearman_rho'].iloc[0]), '', 'rho', 'ROBUST', loco_path, 'removed_city=Kunming')])
    within_path = TABLES / 'stage07b_within_target_ranking.csv'
    within = pd.read_csv(within_path)
    hits_path = TABLES / 'stage07b_source_selection_hits.csv'
    hits = pd.read_csv(hits_path)
    for label, rho_col, top1_col, top2_col in [('Macro', 'macro_spearman_rho', 'macro_top1_hit', 'macro_top2_hit'), ('Expansion', 'expansion_spearman_rho', 'expansion_top1_hit', 'expansion_top2_hit')]:
        rows.extend([core_row('G Within-target source selection', f'G_{label}_MEDIAN', label, 'median_within_target_rho', float(within[rho_col].median()), '', 'rho', 'PARTIALLY SUPPORTED', within_path, f'median({rho_col})'), core_row('G Within-target source selection', f'G_{label}_POS', label, 'positive_targets', int((within[rho_col] > 0).sum()), '', 'targets / 5', 'PARTIALLY SUPPORTED', within_path, f'count {rho_col} > 0'), core_row('G Within-target source selection', f'G_{label}_TOP1', label, 'top1_hits', int(hits[top1_col].sum()), '', 'targets / 5', 'PARTIALLY SUPPORTED', hits_path, f'sum({top1_col})'), core_row('G Within-target source selection', f'G_{label}_TOP2', label, 'top2_hits', int(hits[top2_col].sum()), '', 'targets / 5', 'PARTIALLY SUPPORTED', hits_path, f'sum({top2_col})')])
    rows.append(core_row('G Within-target source selection', 'G_INTERPRETATION', 'Source selection', 'final_interpretation', None, 'PARTIALLY SUPPORTED; not a reliable standalone single-source selector', 'text', 'FROZEN', within_path, 'Stage07B predefined interpretation'))
    fewshot_path = TABLES / 'fewshot_summary.csv'
    fewshot = pd.read_csv(fewshot_path)
    for direction in ['Shenzhen -> Kunming', 'Kunming -> Shenzhen']:
        for percent in [0, 1, 5, 10, 25]:
            strategy = 'Source-only' if percent == 0 else 'Source+Target'
            selected = fewshot.loc[(fewshot.direction == direction) & (fewshot.model == 'XGBoost') & (fewshot.strategy == strategy) & (fewshot.target_label_percent == percent)]
            if len(selected) != 1:
                raise RuntimeError(f'Few-shot row missing/duplicated: {direction}, {strategy}, {percent}')
            item = selected.iloc[0]
            for metric in ['macro_f1_mean', 'expansion_f1_mean']:
                rows.append(core_row('H Few-shot adaptation', f'H_{direction}_{percent}_{metric}', f'{direction} {percent}%', metric, float(item[metric]), '', 'F1', 'FROZEN', fewshot_path, f'direction={direction}; model=XGBoost; strategy={strategy}; percent={percent}'))
    risk_path = TABLES / 'stage08_risk_model_metrics.csv'
    risk = pd.read_csv(risk_path).set_index('model')
    high_path = TABLES / 'stage08_high_risk_classification.csv'
    high = pd.read_csv(high_path).set_index('model')
    for model in ['R1', 'R4']:
        item = risk.loc[model]
        metrics = ['mae', 'rmse', 'oof_r_squared', 'spearman_rho', 'pearson_r', 'relative_mae_improvement_vs_R0']
        for metric in metrics:
            rows.append(core_row('I Label-free risk development', f'I_{model}_{metric}', model, metric, float(item[metric]), '', 'statistic', 'POST-HOC DEVELOPMENT CANDIDATE' if model == 'R4' else 'PARTIALLY SUPPORTED', risk_path, f'model={model}', 'R4 was identified post hoc during Stage08' if model == 'R4' else ''))
        if model == 'R1':
            rows.append(core_row('I Label-free risk development', 'I_R1_AUROC', 'R1', 'high_risk_auroc', float(high.loc['R1', 'auroc']), '', 'AUROC', 'PARTIALLY SUPPORTED', high_path, 'model=R1'))
    ext_risk_path = TABLES / 'stage09b_external_risk_validation.csv'
    ext_risk = pd.read_csv(ext_risk_path).set_index('risk_model')
    for model in ['R1', 'R4']:
        item = ext_risk.loc[model]
        for metric in ['mae', 'rmse', 'spearman_rho', 'pearson_r', 'relative_mae_improvement_vs_R0', 'high_risk_auroc']:
            rows.append(core_row('J Label-free risk external', f'J_{model}_{metric}', model, metric, float(item[metric]), '', 'statistic', str(item.external_judgment), ext_risk_path, f'risk_model={model}', 'R4 was identified post hoc in development and frozen before external reveal' if model == 'R4' else ''))
        rows.append(core_row('J Label-free risk external', f'J_{model}_JUDGMENT', model, 'external_judgment', None, str(item.external_judgment), 'text', str(item.external_judgment), ext_risk_path, f'risk_model={model}'))
    multi_path = TABLES / 'stage08_multisource_comparison.csv'
    multi = pd.read_csv(multi_path)
    for item in multi.itertuples(index=False):
        for metric in ['pooled_macro_f1', 'mean_single_source_macro_f1', 'pooled_minus_mean_single_macro_f1']:
            rows.append(core_row('K Multi-source development', f'K_{item.target_city}_{metric}', item.target_city, metric, float(getattr(item, metric)), '', 'F1', 'SUPPORTED', multi_path, f'target_city={item.target_city}'))
    rows.extend([core_row('K Multi-source development', 'K_IMPROVED', 'Development targets', 'improved_targets', int(multi.targets_improved_over_mean_single.iloc[0]), '', 'targets / 5', 'SUPPORTED', multi_path, 'frozen summary field'), core_row('K Multi-source development', 'K_MEAN_IMPROVE', 'Development targets', 'mean_improvement', float(multi.mean_target_improvement.iloc[0]), '', 'Macro-F1', 'SUPPORTED', multi_path, 'frozen summary field')])
    external_path = TABLES / 'stage09b_external_summary.csv'
    external = pd.read_csv(external_path)
    for item in external.itertuples(index=False):
        for metric in ['same_city_macro_f1', 'mean_single_source_macro_f1', 'oracle_best_single_macro_f1', 'pooled_macro_f1', 'ensemble_macro_f1', 'pooled_minus_mean_single_macro_f1', 'pooled_expansion_f1', 'pooled_minus_mean_single_expansion_f1']:
            rows.append(core_row('L Multi-source external', f'L_{item.target_city}_{metric}', item.target_city, metric, float(getattr(item, metric)), '', 'F1', 'STRONG EXTERNAL REPLICATION', external_path, f'target_city={item.target_city}'))
    rows.extend([core_row('L Multi-source external', 'L_IMPROVED', 'External targets', 'improved_targets', int(external.pooled_targets_improved.iloc[0]), '', 'targets / 2', 'STRONG EXTERNAL REPLICATION', external_path, 'frozen summary field'), core_row('L Multi-source external', 'L_MEAN_IMPROVE', 'External targets', 'mean_improvement', float(external.pooled_mean_target_improvement.iloc[0]), '', 'Macro-F1', 'STRONG EXTERNAL REPLICATION', external_path, 'frozen summary field'), core_row('L Multi-source external', 'L_JUDGMENT', 'External targets', 'external_judgment', None, str(external.external_pooled_judgment.iloc[0]), 'text', 'STRONG EXTERNAL REPLICATION', external_path, 'frozen summary field')])
    return pd.DataFrame(rows)

def consistency_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    tolerance = 1e-09
    stage03_path = TABLES / 'baseline_summary.csv'
    stage07_path = TABLES / 'stage07_pair_mechanism.csv'
    stage03 = pd.read_csv(stage03_path)
    stage03 = stage03.loc[(stage03.model == 'XGBoost') & (stage03.feature_set == 'AEF-192')]
    stage07 = pd.read_csv(stage07_path)
    for source, target in [('Shenzhen', 'Kunming'), ('Kunming', 'Shenzhen')]:
        first = stage03.loc[(stage03.train_city == source) & (stage03.test_city == target)].iloc[0]
        second = stage07.loc[(stage07.source_city == source) & (stage07.target_city == target)].iloc[0]
        for label, field03, field07 in [('Macro-F1', 'macro_f1_mean', 'cross_macro_f1_mean'), ('Expansion-F1', 'expansion_f1_mean', 'cross_expansion_f1_mean')]:
            value03, value07 = (float(first[field03]), float(second[field07]))
            checks.append({'check': f'Stage03 vs Stage07 {source}->{target} {label}', 'status': 'PASS' if abs(value03 - value07) <= tolerance else 'CONFLICT', 'source_a': rel(stage03_path), 'value_a': value03, 'source_b': rel(stage07_path), 'value_b': value07, 'difference': value03 - value07, 'notes': 'Repeated direction summary expected to match; Stage07 agrees with Stage03B frozen target-normalized table, not Stage03 baseline summary'})
    mechanism = stage07
    qap_path = TABLES / 'stage07b_qap_results.csv'
    qap = pd.read_csv(qap_path)
    for label, x_col, y_col in [('Macro', 'support_distance_mean', 'macro_f1_gap_mean'), ('Expansion', 'class2_support_distance_mean', 'expansion_f1_gap_mean')]:
        calculated = float(spearmanr(mechanism[x_col], mechanism[y_col]).statistic)
        frozen = float(qap.loc[(qap.test_type == 'association QAP') & (qap.distance_column == x_col) & (qap.outcome_column == y_col), 'observed_statistic'].iloc[0])
        checks.append({'check': f'Stage07 vs Stage07B primary {label} Spearman', 'status': 'PASS' if abs(calculated - frozen) <= tolerance else 'CONFLICT', 'source_a': rel(stage07_path), 'value_a': calculated, 'source_b': rel(qap_path), 'value_b': frozen, 'difference': calculated - frozen, 'notes': 'Same 20 directed development pairs'})
    stage08_path = TABLES / 'stage08_label_free_pair_features.csv'
    calibration_path = TABLES / 'stage09b_frozen_risk_calibrators.csv'
    calibrators = pd.read_csv(calibration_path)
    current = sha256(stage08_path)
    for model in ['R1', 'R4']:
        expected = str(calibrators.loc[calibrators.risk_model == model, 'development_table_sha256'].iloc[0]).upper()
        checks.append({'check': f'Stage08 development table hash vs Stage09B {model} calibrator', 'status': 'PASS' if current == expected else 'CONFLICT', 'source_a': rel(stage08_path), 'value_a': current, 'source_b': rel(calibration_path), 'value_b': expected, 'difference': '', 'notes': 'Calibration source must remain byte-identical'})
    manifest09a_path = TABLES / 'stage09_external_manifest.csv'
    manifest09a = pd.read_csv(manifest09a_path).set_index('city')
    phase_a_path = FROZEN / 'stage09b_phaseA_manifest.txt'
    phase_a = json.loads(phase_a_path.read_text(encoding='utf-8'))
    for city in ['Chengdu', 'Hangzhou']:
        external_path = PROCESSED / 'external' / f'{city}_External_AEF_195D.parquet'
        actual = sha256(external_path)
        stage09a_hash = str(manifest09a.loc[city, 'sha256']).upper()
        stage09b_hash = str(phase_a['files'][rel(external_path)]).upper()
        passed = actual == stage09a_hash == stage09b_hash
        checks.append({'check': f'Stage09A vs Stage09B external Parquet hash: {city}', 'status': 'PASS' if passed else 'CONFLICT', 'source_a': rel(manifest09a_path), 'value_a': stage09a_hash, 'source_b': rel(phase_a_path), 'value_b': stage09b_hash, 'difference': '', 'notes': f'Actual file hash={actual}'})
    development_path = PROCESSED / 'FiveCity_AEF_195D.parquet'
    actual_development = sha256(development_path)
    frozen_development = str(phase_a['files'][rel(development_path)]).upper()
    checks.append({'check': 'FiveCity development Parquet hash vs Stage09B Phase A', 'status': 'PASS' if actual_development == frozen_development else 'CONFLICT', 'source_a': rel(development_path), 'value_a': actual_development, 'source_b': rel(phase_a_path), 'value_b': frozen_development, 'difference': '', 'notes': 'Frozen development input'})
    return checks

def build_figure_inventory() -> pd.DataFrame:
    rows = [['Figure 1', 'Overall framework and frozen experimental design', 'Stage02–Stage09B', '', 'MAIN', 'Connect data, spatial splits, transfer, risk, pooling, and external validation', 'NEEDS_NEW_SCHEMATIC', 'No suitable existing framework figure'], ['Figure 2', 'Study cities and dataset roles', 'Stage02/06/09A', '', 'MAIN', 'Show five development and two external validation cities plus label/sample construction', 'NEEDS_NEW_MAP', 'No geographic map exists'], ['Figure 3', 'Geographic domain signatures', 'Stage07', 'outputs/figures/25_five_city_domain_confusion_matrix.png', 'MAIN', 'Show near-perfect five-city separability', 'NO', 'PCA details remain supplementary'], ['Figure 4', 'Five-city directed transfer performance', 'Stage07', 'outputs/figures/19_multicity_macro_f1_matrix.png; outputs/figures/20_multicity_expansion_f1_matrix.png', 'MAIN', 'Show asymmetric Macro-F1 and Expansion-F1 transfer matrices', 'YES', 'Combine two existing panels with shared styling'], ['Figure 5', 'Representation mismatch and transfer degradation', 'Stage07', 'outputs/figures/21_support_distance_vs_macro_gap.png; outputs/figures/22_class2_distance_vs_expansion_gap.png', 'MAIN', 'Show primary mechanism associations and uncertainty', 'YES', 'Combine Macro and Class-2 panels'], ['Figure 6', 'Robustness and decomposition', 'Stage07B', 'outputs/figures/26_within_target_source_ranking.png; outputs/figures/27_leave_one_city_out_robustness.png', 'MAIN', 'Separate source selection from target difficulty and show LOCO stability', 'YES', 'Compact composite; QAP null can remain supplementary'], ['Figure 7', 'Few-shot recovery of difficult transfer', 'Stage04', 'outputs/figures/09_fewshot_SZ_to_KM_macro_f1.png; outputs/figures/10_fewshot_SZ_to_KM_expansion_f1.png; outputs/figures/11_fewshot_KM_to_SZ_macro_f1.png; outputs/figures/12_fewshot_KM_to_SZ_expansion_f1.png', 'MAIN', 'Show recovery at 1/5/10/25% target labels', 'YES', 'Prioritize Shenzhen to Kunming; keep reverse direction compact'], ['Figure 8', 'Label-free transfer-risk validation', 'Stage08/09B', 'outputs/figures/33_oof_predicted_vs_actual_transfer_gap.png; outputs/figures/40_external_predicted_vs_actual_gap.png', 'MAIN', 'Distinguish development OOF and frozen external validation', 'YES', 'Explicitly label R4 as post-hoc development candidate'], ['Figure 9', 'Multi-source generalization', 'Stage08/09B', 'outputs/figures/36_targetwise_multisource_improvement.png; outputs/figures/42_external_pooled_vs_single.png', 'MAIN', 'Compare pooled training with mean single-source transfer in development and external targets', 'YES', 'Do not imply universal oracle superiority'], ['Figure S1', 'Two-city baseline transfer', 'Stage03', 'outputs/figures/01_same_vs_cross_macro_f1.png; outputs/figures/02_same_vs_cross_expansion_f1.png', 'SUPPLEMENT', 'Historical two-city baseline', 'NO', 'Stage07 is the main multi-city evidence'], ['Figure S2', 'AEF-195 temporal-feature ablation', 'Stage03', 'outputs/figures/03_feature_ablation.png', 'SUPPLEMENT', 'Show temporal cosine features are compatibility/ablation only', 'NO', 'Not a headline result'], ['Figure S3', 'Single-year and per-class domain audits', 'Stage03B', 'outputs/figures/07_domain_PCA_by_city.png; outputs/figures/08_domain_PCA_by_city_and_class.png', 'SUPPLEMENT', 'Detail robustness of geographic signatures', 'NO', 'Two-city domain AUC/confusions are superseded'], ['Figure S4', 'Two-city directed-support diagnostics', 'Stage05', 'outputs/figures/13_directed_support_distance.png; outputs/figures/16_support_distance_error_curve_SZ_to_KM.png; outputs/figures/17_support_distance_error_curve_KM_to_SZ.png; outputs/figures/18_yearly_support_asymmetry.png', 'SUPPLEMENT', 'Mechanism detail before five-city generalization', 'NO', 'Use only if space permits'], ['Figure S5', 'Support coverage saturation', 'Stage05', 'outputs/figures/14_support_coverage.png', 'SUPPLEMENT', 'Document threshold saturation', 'NO', 'Secondary; do not use as headline evidence'], ['Figure S6', 'Source representation diversity', 'Stage05/07B', 'outputs/figures/15_representation_diversity.png; outputs/figures/31_source_representation_diversity.png', 'SUPPLEMENT', 'Exploratory diversity statistics', 'NO', 'n=5 sources; exploratory only'], ['Figure S7', 'Source transferability and target difficulty', 'Stage07', 'outputs/figures/23_source_transferability.png; outputs/figures/24_target_difficulty.png', 'SUPPLEMENT', 'Show rank summaries behind decomposition', 'YES', 'Potential combined panel'], ['Figure S8', 'Exact QAP null distribution', 'Stage07B', 'outputs/figures/28_qap_null_distribution_macro.png', 'SUPPLEMENT', 'Show node-label permutation inference', 'NO', 'Inferential support'], ['Figure S9', 'Directional asymmetry', 'Stage07B', 'outputs/figures/29_pairwise_directional_asymmetry.png', 'SUPPLEMENT', 'Show pairwise asymmetry detail', 'NO', 'Binomial p is not significant'], ['Figure S10', 'Fixed-effect distance relationship', 'Stage07B', 'outputs/figures/30_fixed_effect_distance_relationship.png', 'SUPPLEMENT', 'Show source/target adjusted association', 'NO', 'Beta-QAP p did not cross 0.05'], ['Figure S11', 'Label-free proxy validation', 'Stage08', 'outputs/figures/32_label_free_proxy_vs_trueclass_distance.png', 'SUPPLEMENT', 'Validate PCD against true-class geometry', 'NO', 'Mechanism-to-deployment bridge'], ['Figure S12', 'Development high-risk classification', 'Stage08', 'outputs/figures/34_high_risk_transfer_calibration.png', 'SUPPLEMENT', 'Fixed-threshold diagnostic', 'NO', 'Continuous estimation is primary'], ['Figure S13', 'Development pooled and Kunming details', 'Stage08', 'outputs/figures/35_multisource_vs_single_source.png; outputs/figures/37_kunming_multisource_comparison.png', 'SUPPLEMENT', 'Detailed multi-source comparisons', 'NO', 'Main Figure 9 uses compact targetwise evidence'], ['Figure S14', 'Expansion risk and uniform ensemble', 'Stage08', 'outputs/figures/38_expansion_label_free_risk.png; outputs/figures/39_pooled_vs_uniform_ensemble.png', 'SUPPLEMENT', 'Secondary risk outcome and ensemble comparator', 'NO', 'Expansion risk was not supported'], ['Figure S15', 'External single-source transfer', 'Stage09B', 'outputs/figures/41_external_single_source_transfer.png', 'SUPPLEMENT', 'All ten external directions', 'NO', 'Retain poor directions'], ['Figure S16', 'External city-specific comparisons', 'Stage09B', 'outputs/figures/43_external_chengdu_comparison.png; outputs/figures/44_external_hangzhou_comparison.png', 'SUPPLEMENT', 'Target-specific pooled and ensemble detail', 'NO', 'Supports Table 5'], ['Figure S17', 'External high-risk classification', 'Stage09B', 'outputs/figures/45_external_risk_classification.png', 'SUPPLEMENT', 'Fixed-threshold diagnostic', 'NO', 'Only one actual high-risk pair'], ['Figure S18', 'Seed-level stability', 'Stage03–Stage09B', '', 'SUPPLEMENT', 'Show selected seed-level uncertainty where required', 'NEEDS_GENERATION', 'Generate only during final figure preparation from existing frozen tables']]
    columns = ['figure_no', 'proposed_title', 'source_stage', 'source_file', 'main_or_supplement', 'scientific_purpose', 'needs_redraw', 'notes']
    return pd.DataFrame(rows, columns=columns)

def build_table_inventory() -> pd.DataFrame:
    rows = [['Table 1', 'Datasets, cities, samples, and experimental roles', 'Stage02/06/09A', 'outputs/tables/multicity_dataset_summary.csv; outputs/tables/stage09a_external_dataset_summary.csv', 'MAIN', 'Define five development and two external cities, years, classes, and samples', 'YES', 'Merge existing summaries; no new analysis'], ['Table 2', 'Same-city and cross-city performance summary', 'Stage07/09B', 'outputs/tables/stage07_same_city_runs.csv; outputs/tables/stage07_pair_mechanism.csv; outputs/tables/stage09b_external_summary.csv', 'MAIN', 'Summarize same-city strength and directed transfer range', 'YES', 'Keep full 20-pair table in Supplementary'], ['Table 3', 'Representation-distance association and robustness', 'Stage07/07B', 'outputs/tables/stage07_pair_mechanism.csv; outputs/tables/stage07b_qap_results.csv; outputs/tables/stage07b_leave_one_city_out.csv', 'MAIN', 'Report Spearman, Pearson, bootstrap, QAP, and LOCO', 'YES', 'Distinguish association from causality'], ['Table 4', 'Label-free transfer-risk estimation', 'Stage08/09B', 'outputs/tables/stage08_risk_model_metrics.csv; outputs/tables/stage09b_external_risk_validation.csv', 'MAIN', 'Compare R1 and post-hoc R4 in development and external validation', 'YES', 'Disclose R4 post-hoc status'], ['Table 5', 'Multi-source development and external results', 'Stage08/09B', 'outputs/tables/stage08_multisource_comparison.csv; outputs/tables/stage09b_external_summary.csv', 'MAIN', 'Compare pooled, mean single, oracle, and ensemble performance', 'YES', 'Do not claim universal optimality'], ['Table S1', 'All 20 directed development transfer pairs', 'Stage07', 'outputs/tables/stage07_pair_mechanism.csv', 'SUPPLEMENT', 'Full direction-level performance and gaps', 'NO', 'Primary detail table'], ['Table S2', 'Five-seed same-city and cross-city runs', 'Stage07', 'outputs/tables/stage07_same_city_runs.csv; outputs/tables/stage07_cross_city_runs.csv', 'SUPPLEMENT', 'Seed-level stability and uncertainty', 'NO', 'Large table'], ['Table S3', 'Full few-shot adaptation results', 'Stage04', 'outputs/tables/fewshot_summary.csv; outputs/tables/fewshot_recovery.csv', 'SUPPLEMENT', 'All strategies, fractions, models, and recovery ratios', 'NO', 'Main text uses selected difficult-direction results'], ['Table S4', 'Directed representation support distances', 'Stage07', 'outputs/tables/stage07_directed_support_distance.csv', 'SUPPLEMENT', 'All class scopes and seeds', 'NO', 'Mechanism detail'], ['Table S5', 'Within-target and within-source rankings', 'Stage07B', 'outputs/tables/stage07b_within_target_ranking.csv; outputs/tables/stage07b_within_source_target_difficulty.csv; outputs/tables/stage07b_source_selection_hits.csv', 'SUPPLEMENT', 'Source selection versus target-difficulty decomposition', 'NO', 'Small-n permutation resolution disclosed'], ['Table S6', 'Fixed-effect models', 'Stage07B', 'outputs/tables/stage07b_fixed_effect_models.csv', 'SUPPLEMENT', 'Source/target adjusted association', 'NO', 'Beta-QAP p did not cross 0.05'], ['Table S7', 'QAP permutation results', 'Stage07B', 'outputs/tables/stage07b_qap_results.csv', 'SUPPLEMENT', 'Exact node-label inference', 'NO', 'Includes association and fixed-effect beta QAP'], ['Table S8', 'Source representation diversity', 'Stage07B', 'outputs/tables/stage07b_source_representation_diversity.csv', 'SUPPLEMENT', 'Exploratory source geometry', 'NO', 'n=5; exploratory'], ['Table S9', 'Complete R0-R4 development risk models', 'Stage08', 'outputs/tables/stage08_risk_model_metrics.csv', 'SUPPLEMENT', 'All prespecified and exploratory risk models', 'NO', 'R4 must be labelled post hoc in narrative'], ['Table S10', 'All ten external pair outcomes', 'Stage09B', 'outputs/tables/stage09b_external_pair_results.csv', 'SUPPLEMENT', 'Frozen predictions and actual external gaps', 'NO', 'All pairs retained'], ['Table S11', 'External split class distributions', 'Stage09B', 'outputs/tables/stage09b_external_split_audit.csv', 'SUPPLEMENT', 'Post-reveal split audit', 'NO', 'Diagnostic only; no resplitting'], ['Table S12', 'Secondary model and feature audits', 'Stage03/03B', 'outputs/tables/baseline_summary.csv; outputs/tables/domain_yearly_audit.csv; outputs/tables/domain_per_class_audit.csv; outputs/tables/temporal_feature_contribution.csv', 'SUPPLEMENT', 'LR, single-year, per-class, and AEF-195 checks', 'YES', 'Not central claims']]
    columns = ['table_no', 'proposed_title', 'source_stage', 'source_file', 'main_or_supplement', 'scientific_purpose', 'needs_generation', 'notes']
    return pd.DataFrame(rows, columns=columns)

def main() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    save_csv(manifest, MANIFEST_CSV)
    json_payload = {'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), 'artifact_count': len(manifest), 'artifacts': manifest.to_dict(orient='records')}
    MANIFEST_JSON.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    core = build_core_results()
    save_csv(core, CORE_RESULTS)
    figures = build_figure_inventory()
    tables = build_table_inventory()
    save_csv(figures, FIGURE_INVENTORY)
    save_csv(tables, TABLE_INVENTORY)
    main_supplement = manifest[['stage', 'artifact_type', 'filename', 'relative_path', 'main_or_supplement', 'paper_section', 'core_claim', 'paper_relevance']].copy()
    main_supplement = main_supplement.rename(columns={'main_or_supplement': 'assignment', 'paper_relevance': 'rationale'})
    save_csv(main_supplement, MAIN_SUPPLEMENT)
    checks = consistency_checks()
    conflicts = [item for item in checks if item['status'] == 'CONFLICT']
    stages = sorted(manifest.stage.unique(), key=lambda value: STAGE_ORDER[value])
    required_docs = [ROOT / 'docs' / 'CLAIM_EVIDENCE_MATRIX.md', ROOT / 'docs' / 'PAPER_STORY.md', ROOT / 'docs' / 'PAPER_OUTLINE.md', ROOT / 'docs' / 'TITLE_CANDIDATES.md', ROOT / 'docs' / 'TERMINOLOGY.md', ROOT / 'docs' / 'CLAIM_LANGUAGE_GUIDE.md', ROOT / 'docs' / 'REPRODUCIBILITY_MAP.md', ROOT / 'docs' / 'PAPER_NUMBERS.md']
    missing_docs = [rel(path) for path in required_docs if not path.is_file()]
    final_status = 'NEEDS_REVIEW' if conflicts or missing_docs else 'SUCCESS'
    main_figure_count = int((figures.main_or_supplement == 'MAIN').sum())
    supplementary_figure_count = int((figures.main_or_supplement == 'SUPPLEMENT').sum())
    main_table_count = int((tables.main_or_supplement == 'MAIN').sum())
    supplementary_table_count = int((tables.main_or_supplement == 'SUPPLEMENT').sum())
    process_only = manifest.loc[manifest.main_or_supplement == 'PROCESS_ONLY', 'relative_path'].tolist()
    missing_figures = figures.loc[figures.needs_redraw.str.startswith('NEEDS_NEW'), ['figure_no', 'proposed_title', 'needs_redraw']]
    missing_tables = tables.loc[tables.needs_generation == 'YES', ['table_no', 'proposed_title']]
    claims = ['C1 AEF contains strong geographic domain signatures.', 'C2 Cross-city transfer is directionally asymmetric.', 'C3 Greater directed representation mismatch is associated with larger transfer degradation.', 'C4 The mismatch-gap association is robust to exact node-label QAP and LOCO analyses.', 'C5 Distance is more useful for relative target difficulty than standalone source selection.', 'C6 Small target-label fractions can substantially repair difficult transfers.', 'C7 Predictive entropy provides a promising label-free transfer-risk signal.', 'C8 The post-hoc entropy-risk relationship reproduced under frozen external validation.', 'C9 Multi-source pooling improves robustness relative to mean single-source transfer.', 'C10 Multi-source improvement reproduced on both external targets.']
    lines = ['Stage 10 — Final Experiment Consolidation and Paper Evidence Mapping', '=' * 80, '', f'1. Experiment artifacts inventoried: {len(manifest)}', '', f"2. Stages detected: {', '.join(stages)}", '', '3. Hash and consistency checks']
    for check in checks:
        lines.append(f"- {check['status']}: {check['check']} | A={check['value_a']} ({check['source_a']}) | B={check['value_b']} ({check['source_b']}) | difference={check['difference']} | {check['notes']}")
    lines.extend(['', f'4. Frozen core result count: {len(core)}', '', f'5. Unresolved numerical conflicts: {len(conflicts)}'])
    lines.extend([f"- {item['check']}: {item['value_a']} vs {item['value_b']} (difference {item['difference']})" for item in conflicts] or ['- None'])
    lines.extend(['', '6. Final claims list', *[f'- {claim}' for claim in claims], ''])
    lines.extend([f'7. Main figure count: {main_figure_count}', f'8. Supplementary figure count: {supplementary_figure_count}', f'9. Main table count: {main_table_count}', f'10. Supplementary table count: {supplementary_table_count}', '11. Recommended working title: Geographic Domain Shift in Geospatial Foundation Embeddings: Cross-City Transfer Risk and Multi-Source Urban Expansion Mapping', '12. Final paper story: Geospatial foundation embeddings -> geographic domain signatures -> asymmetric cross-city transfer -> representation mismatch and transfer degradation -> label-free transfer-risk signal -> multi-source robustness -> frozen external validation.', f'13. Experiments/artifacts marked process-only: {len(process_only)}', *[f'- {item}' for item in process_only], '14. Missing figures requiring later generation', missing_figures.to_string(index=False), '15. Missing tables requiring later generation', missing_tables.to_string(index=False), '16. Documentation generated', *[f"- {('PRESENT' if path.is_file() else 'MISSING')}: {rel(path)}" for path in required_docs], '17. Warnings', '- Stage03 and Stage07 two-city XGBoost summaries conflict for both directions and both F1 metrics. Stage07 matches the Stage03B target-normalized table; no value was silently selected and no experiment was rerun.', '- R4 remains a POST-HOC DEVELOPMENT CANDIDATE WITH FROZEN EXTERNAL VALIDATION.', '- External high-risk classification has one positive pair; continuous gap estimation is the more defensible result.', '- Only seven Chinese cities are represented, with five development and two external validation cities.', f'18. Final status: {final_status}', '- NO FURTHER MODEL DEVELOPMENT PLANNED.', ''])
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(f'STAGE10_STATUS={final_status}')
    print(f'ARTIFACTS={len(manifest)} CORE_RESULTS={len(core)} CONFLICTS={len(conflicts)}')
    print(f'REPORT={REPORT}')
if __name__ == '__main__':
    main()
