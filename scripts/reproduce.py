"""Recheck released aggregates with the executed scientific functions.

No fitting, model inference, sampling, risk calibration or data download occurs.
Outputs are new reproduction checks; frozen released CSVs remain unchanged.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import argparse,ast,csv,hashlib,itertools,json,math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,pearsonr,t as student_t
ROOT=Path(__file__).resolve().parents[1]
CITIES=['Shenzhen','Kunming','Wuhan','Xian','Beijing']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest():
    with (ROOT/'provenance/result_manifest.csv').open(encoding='utf-8') as handle:return list(csv.DictReader(handle))
def result(name):
    rows=[r for r in manifest() if Path(r['original_path']).name==name]
    if not rows:raise FileNotFoundError(name)
    return ROOT/rows[0]['packaged_path']
def scientific_functions(relative,names=None,extra=None):
    """Compile function definitions only; exclude historical import/main effects."""
    p=ROOT/'scripts/research'/relative;tree=ast.parse(p.read_text(encoding='utf-8'))
    body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and (names is None or n.name in names)]
    ns={'np':np,'pd':pd,'math':math,'itertools':itertools,'Any':Any,'CITIES':CITIES,'spearmanr':spearmanr,'pearsonr':pearsonr,'student_t':student_t,'Path':Path}
    ns.update(extra or {})
    mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*body],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),str(p),'exec'),ns)
    return ns
def verify_inputs():
    counts={};seen=set()
    for r in manifest():
        p=ROOT/r['packaged_path'];assert sha(p)==r['sha256'],str(p)
        if p not in seen:
            df=pd.read_csv(p);counts[r['packaged_path']]=len(df);seen.add(p)
            assert not any(c.lower() in ['sample_id','src_id','display_id'] for c in df.columns),str(p)
            if any(c.lower() in ['longitude','latitude'] for c in df.columns):
                assert len(df)==7 and 'Point definition' in df.columns and df['Point definition'].str.contains('Coordinate-wise median',regex=False).all(),str(p)
    cfg=json.loads((ROOT/'configs/study.json').read_text())
    assert cfg['features']==[f'A{i:02d}_{y}' for y in [2020,2022,2024] for i in range(64)]
    assert cfg['seeds']==list(range(20261008,20261013)) and cfg['class_order']==[0,1,2]
    return {'unique_csv_files':len(seen),'all_sha256_pass':True,'rows_by_file':counts,'features':192,'sample_level_labels_or_coordinates_distributed':False,'locator_coordinates':'Seven already-public city medians only; no sample points'}
def e1():
    cm=pd.read_csv(result('E1_CONFUSION_MATRICES_ALL_GROUPS_BOTH_VERSIONS.csv'),dtype={'row_reference_class':str,'column_original_consensus_class':str,'group':str})
    stats=pd.read_csv(result('E1_STATISTICS_ALL_GROUPS_BOTH_VERSIONS.csv'),dtype={'group':str})
    for r in stats.itertuples(index=False):
        g=cm[(cm.version==r.version)&(cm.group_type==r.group_type)&(cm['group']==r.group)]
        n=int(g['count'].sum());u=int(g.loc[g.row_reference_class=='UNRESOLVED','count'].sum())
        match=int(g.loc[g.row_reference_class==g.column_original_consensus_class,'count'].sum())
        assert n==r.n_selected and n-u==r.state_assessable_D and match==r.matching_A
        assert abs(match/(n-u)-r.state_agreement_A_over_D)<1e-12
    overall=stats[stats.group_type=='overall']
    assert list(overall.matching_A)==[387,393] and list(overall.state_assessable_D)==[416,416]
    ns=scientific_functions('outputs/ijde_revision/e1_final_author_revision_20261125_v1/scripts/01_apply_author_revision_and_summarize.py',['ref','evaluate'],{'BN':{'BUILT','NON_BUILT'}})
    assert ns['evaluate'](2,['NON_BUILT','UNCERTAIN','BUILT'])=='MATCH'
    assert ns['evaluate'](0,['NON_BUILT','UNCERTAIN','NON_BUILT'])=='UNRESOLVED_REQUIRED_YEAR'
    assert ns['evaluate'](1,['BUILT']*3)=='MATCH'
    return {'groups_rechecked':len(stats),'first_pass':'387/416','post_unblinding_amended':'393/416','full_sample_denominator':420,'individual_readings_rechecked':False,'scope':'Aggregate arithmetic and original class rules; imagery qualification is not inferred'}
def e2():
    ns=scientific_functions('outputs/ijde_revision/stage21b/E2_REPRODUCE.py',['safe_div','metrics','matrix','scenario_priors','reweight'],{'CM_COLS':[f'cm_{i}{j}' for i in range(3) for j in range(3)]})
    cross=pd.read_csv(result('stage07_cross_city_runs.csv'));same=pd.read_csv(result('stage07_same_city_runs.csv'))
    expected=pd.read_csv(result('E2_PRIOR_SCENARIO_RESULTS.csv'))
    keys=['target_city','seed','model','feature_set'];lookup=same.set_index(keys,verify_integrity=True)
    ix=expected.set_index(['source_city',*keys,'scenario_id'],verify_integrity=True)
    cfg=json.loads((ROOT/'configs/e2_prior_scenarios.json').read_text());errors=[];cells=0
    for _,source in cross.iterrows():
        target=lookup.loc[tuple(source[k] for k in keys)]
        sm=ns['matrix'](source);tm=ns['matrix'](target)
        assert np.array_equal(sm.sum(axis=1),tm.sum(axis=1))
        for scenario,kind,prior in ns['scenario_priors'](cfg,tm):
            ss=ns['metrics'](ns['reweight'](sm,prior));tt=ns['metrics'](ns['reweight'](tm,prior))
            row=ix.loc[(source.source_city,*tuple(source[k] for k in keys),scenario)]
            vals={'source_macro_f1':ss['macro_f1'],'target_reference_macro_f1':tt['macro_f1'],'target_normalized_macro_gap':tt['macro_f1']-ss['macro_f1'],'source_expansion_f1':ss['expansion_f1'],'target_reference_expansion_f1':tt['expansion_f1'],'target_normalized_expansion_gap':tt['expansion_f1']-ss['expansion_f1']}
            for c in range(3):
                for metric in ['precision','recall','f1']:
                    vals[f'source_class{c}_{metric}']=ss[metric][c];vals[f'target_reference_class{c}_{metric}']=tt[metric][c]
            errors.extend(abs(float(row[k])-v) for k,v in vals.items());cells+=1
    assert cells==len(expected)==3200 and max(errors)<1e-9
    return {'scenario_rows':cells,'metric_cells_compared':len(errors),'max_absolute_error':max(errors),'tolerance':1e-9,'original_functions_used':True,'scenario_kind':'Hypothetical, not actual city prevalence'}
def qap():
    ns=scientific_functions('scripts/07b_transfer_decomposition.py')
    pair=pd.read_csv(result('stage07_pair_mechanism.csv'));expected=pd.read_csv(result('stage07b_qap_results.csv'));records=[]
    for row in expected.itertuples(index=False):
        if row.test_type=='association QAP':
            rec,_=ns['qap_association'](pair,row.distance_column,row.outcome_column,row.expected_direction,row.test)
        else:rec,_=ns['qap_fixed_effect_beta'](pair,row.outcome_column,row.distance_column,row.test)
        for field in ['observed_statistic','exact_qap_one_sided_p','exact_qap_two_sided_p']:
            assert abs(rec[field]-getattr(row,field))<1e-9,(row.test,field)
        records.append({k:rec[k] for k in ['test','permutations','observed_statistic','exact_qap_one_sided_p']})
    return {'tests':records,'unchanged_original_functions':True}
def e3():
    runs=pd.read_csv(result('E3_ALL_300_RESULTS.csv'));expected=pd.read_csv(result('E3_ALLOCATION_SUMMARY.csv'));checks=[]
    assert len(runs)==300 and not runs.duplicated(['replicate_id','run_id']).any()
    for r in expected.itertuples(index=False):
        g=runs[runs.replicate_id==r.replicate_id];assert len(g)==100
        means=g.groupby(['target_city','seed'])[['delta_ba_macro_f1','delta_ba_expansion_f1']].mean().groupby('target_city').mean()
        for metric in ['macro_f1','expansion_f1']:
            delta=g['b_'+metric]-g['a_'+metric]
            assert np.max(np.abs(delta-g['delta_ba_'+metric]))<2e-11
            assert abs(means['delta_ba_'+metric].mean()-getattr(r,'delta_ba_'+metric))<2e-11
        assert means.loc['Beijing','delta_ba_macro_f1']<0
        checks.append({'allocation':int(r.replicate_id),'macro_gain':float(means.delta_ba_macro_f1.mean()),'expansion_gain':float(means.delta_ba_expansion_f1.mean()),'negative_macro_anchors':int((g.delta_ba_macro_f1<0).sum()),'negative_expansion_anchors':int((g.delta_ba_expansion_f1<0).sum()),'beijing_macro_gain':float(means.loc['Beijing','delta_ba_macro_f1'])})
    return {'runs':300,'independent_development_targets':5,'allocations':checks,'new_training':False}
def risk():
    directions=pd.read_csv(result('FOREIGN_RISK_DIRECTIONS.csv'));expected=pd.read_csv(result('FROZEN_RISK_VALIDATION.csv'));out=[]
    for (city,model,weighting),g in directions[directions.status=='EXECUTED'].groupby(['city','risk_model','weighting']):
        assert len(g)==5
        actual=g.actual_mean_macro_gap.to_numpy();pred=g.frozen_predicted_macro_gap.to_numpy();error=pred-actual
        values={'MAE':float(np.abs(error).mean()),'RMSE':float(np.sqrt((error**2).mean())),'Spearman_rho':float(spearmanr(actual,pred).statistic)}
        er=expected[(expected.city_scope==city)&(expected.risk_model==model)&(expected.weighting==weighting)].iloc[0]
        for k,v in values.items():assert abs(v-float(er[k]))<1e-8,(city,model,k)
        out.append({'target':city,'risk_model':model,'weighting':weighting,**values,'source_directions':5,'independent_targets_in_comparison':1})
    return {'comparisons':out,'Johannesburg_R1':'NOT_EXECUTED','calibrators_refitted':False,'sample_predictions_recomputed':False}
def reconstruction():
    r=pd.read_csv(result('R3_MODEL_RECONSTRUCTION_RESULTS.csv'))
    assert len(r)==25 and (r.status=='PASS').all() and (r.probability_max_abs_error==0).all() and (r.probability_mean_abs_error==0).all() and (r.class_agreement==1).all()
    p=pd.read_csv(result('POOLED5_ALL5_SEED_EQUIVALENCE_SUMMARY.csv'))
    assert len(p)==5 and (p.status=='PASS').all() and (p.probability_components==p.identical_probability_components).all() and int(p.probability_components.sum())==80283 and (p.reload_status=='PASS').all()
    return {'single_source_models':25,'pooled_models':5,'pooled_historical_probability_components':80283,'probability_errors_in_saved_audits':0,'models_retrained_or_loaded_now':False,'scope':'Read/check run-level historical equivalence summaries; requires withheld models and archived predictions for a new replay'}
def confusion_metrics():
    ns=scientific_functions('outputs/ijde_revision/stage21b/E2_REPRODUCE.py',['safe_div','metrics'])
    fields=[f'cm_{i}{j}' for i in range(3) for j in range(3)];seen=set();count=0;errors=[]
    for row in manifest():
        p=ROOT/row['packaged_path']
        if p in seen:continue
        seen.add(p);frame=pd.read_csv(p)
        if not set(fields+['macro_f1','expansion_f1'])<=set(frame):continue
        for _,r in frame.iterrows():
            if r[fields].isna().any():
                assert 'method' in r and 'mean' in str(r['method']).lower()
                continue
            m=ns['metrics'](r[fields].to_numpy(float).reshape(3,3))
            for field in ['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','class0_f1','class1_f1','expansion_f1']:
                if field in r and pd.notna(r[field]):errors.append(abs(float(r[field])-m[field]))
            for cls in range(3):
                for name in ['precision','recall','f1']:
                    field=f'class{cls}_{name}'
                    if field in r and pd.notna(r[field]):errors.append(abs(float(r[field])-m[name][cls]))
            count+=1
    assert count>=350 and max(errors)<1e-9
    return {'frozen_confusion_matrices_checked':count,'metric_cells_checked':len(errors),'max_abs_error':max(errors),'probabilities_not_reconstructed':True}
def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tests={}
    for name,fn in [('inputs',verify_inputs),('e1',e1),('e2',e2),('qap',qap),('e3',e3),('frozen_confusion_metrics',confusion_metrics),('foreign_risk',risk),('reconstruction_summaries',reconstruction)]:tests[name]=fn();print('PASS',name,flush=True)
    path=output/'reproduction_checks.json';path.write_text(json.dumps({'status':'AGGREGATE_REPRODUCTION_PASS','scope':'No end-to-end retraining or imagery validation','checks':tests},indent=2),encoding='utf-8');return tests
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='generated/checks');run(parser.parse_args().output)
