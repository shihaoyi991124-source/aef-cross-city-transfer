"""Author-authorized post-outcome R1 diagnostic; no fitting or model inference."""
from pathlib import Path
from datetime import datetime, timezone
import argparse,ast,gc,hashlib,json,math,platform,time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr,pearsonr
from threadpoolctl import threadpool_limits

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();root=args.project_root;out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'R1_FINAL_MANIFEST.json').exists(),'Completed version must not be overwritten'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    arrsha=lambda a:hashlib.sha256(a.tobytes(order='C')).hexdigest()
    old=root/'outputs/ijde_revision/stage21c_e4_johannesburg_scheme_b_v1'
    cfg=load(old/'JOHANNESBURG_TEST_CONFIG_FROZEN.json')
    features=[f'A{i:02d}_{y}' for y in [2020,2022,2024] for i in range(64)]
    assert cfg['model_feature_columns']==features
    ids=load(old/'MODEL_INPUT_ROW_ORDER.json');assert len(ids)==len(set(ids))==18000
    matrix=old/'Johannesburg_AEF192_MODEL_INPUT_FLOAT32.npy'
    predfile=root/'outputs/ijde_revision/stage21c_e4_johannesburg_frozen_inference_v1/ALL_SAMPLE_PREDICTIONS.parquet'
    sourcefile=root/'data/processed/FiveCity_AEF_195D.parquet'
    splitfile=root/'outputs/tables/stage07_spatial_splits.csv'
    calibrator=root/'outputs/tables/stage09b_frozen_risk_calibrators.csv'
    helperfile=root/'scripts/09b_phaseA_freeze_external_predictions.py'
    references=root/'outputs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1/CHINESE_SOURCE_TRAIN_REFERENCE_MANIFEST.json'
    frozen_refs=load(references)
    initial=load(root/'outputs/ijde_revision/stage23c/final_merged/audit/PROTECTED_INPUTS.json')
    for p in [matrix,predfile,sourcefile,splitfile,calibrator,helperfile,references,old/'MODEL_INPUT_ROW_ORDER.json',old/'JOHANNESBURG_TEST_CONFIG_FROZEN.json']:initial[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in initial.items())
    x=np.load(matrix,mmap_mode='r');assert x.shape==(18000,192) and x.dtype==np.float32
    cols=['sample_id','source_city','seed','input_row_index','native_equal_weight','prob_class0','prob_class1','prob_class2']
    pred=pd.read_parquet(predfile,columns=cols)
    assert 'true_class' not in pred and 'class' not in pred
    splits=pd.read_csv(splitfile,dtype={'block_id':str})
    ast_tree=ast.parse(helperfile.read_text(encoding='utf-8'))
    fns=[next(n for n in ast_tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in ['l2_normalize_rows','exact_mean_cosine_knn']]
    ns={'np':np,'K':5};exec(compile(ast.Module(body=fns,type_ignores=[]),'FROZEN_R1_NUMERIC_HELPERS','exec'),ns)
    helpers={n.name:hashlib.sha256(ast.dump(n).encode()).hexdigest() for n in fns}
    c=pd.read_csv(calibrator,dtype=str).set_index('risk_model').loc['R1']
    assert c.predictor=='PCD_5NN' and c.external_outcomes_used=='False'
    contract={'status':'R1_CALCULATION_STARTED','started_at_utc':datetime.now(timezone.utc).isoformat(),'requested_analysis':'R1 added after actual Johannesburg gaps and R4 errors were known','target_labels_used_in_predictor':False,'model_fit_calls_allowed':0,'model_prediction_calls_allowed':0,'calibrator_refit_calls_allowed':0,'source_train_classes_used':True,'predictor':'seed-specific predicted-class 5-nearest-source-training cosine distance; float32 L2 normalization; original batch256','aggregation':'test-point mean within seed, unweighted mean of five seeds within source direction','calibrator':c.to_dict(),'high_risk_threshold':.05,'code_sha256':sha(__file__),'helper_AST_sha256':helpers,'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'protected_input_sha256':initial}
    (out/'R1_CONTRACT_POST_OUTCOME.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    rows=[];point_files=[]
    with threadpool_limits(limits=4):
        for city in cfg['sources']:
            parts=[]
            for batch in pq.ParquetFile(sourcefile).iter_batches(batch_size=1024,columns=['sample_id','city','class','block_id']+features,use_threads=False):
                f=batch.to_pandas(use_threads=False);m=f.city.eq(city)
                if m.any():parts.append(f.loc[m].copy())
            source=pd.concat(parts,ignore_index=True);sx=source[features].to_numpy(np.float32);sy=source['class'].to_numpy(np.int64)
            assert len(source)==18000
            for seed in cfg['seeds']:
                blocks=set(splits.loc[(splits.city==city)&(splits.seed==seed)&splits.split.eq('train'),'block_id'])
                ix=np.flatnonzero(source.block_id.astype(str).isin(blocks).to_numpy())
                ref=next(r for r in frozen_refs if r['source_city']==city and r['seed']==seed)
                assert arrsha(sx[ix])==ref['train_matrix_sha256'] and arrsha(sy[ix])==ref['KNOWN_CHINESE_source_class_sha256']
                assert arrsha(ix)==ref['row_indices_sha256']
                assert hashlib.sha256('\n'.join(source.iloc[ix].sample_id.astype(str)).encode()).hexdigest()==ref['ordered_train_ID_sha256']
                p=pred.loc[pred.source_city.eq(city)&pred.seed.eq(seed)].copy();idx=p.input_row_index.to_numpy(np.int64)
                assert idx.tolist()==cfg['test_indices_by_seed'][str(seed)]
                assert p.sample_id.astype(str).tolist()==[ids[i] for i in idx]
                probability=p[['prob_class0','prob_class1','prob_class2']].to_numpy(np.float64);labels=probability.argmax(axis=1)
                source_norm=ns['l2_normalize_rows'](sx[ix]);target_norm=ns['l2_normalize_rows'](x[idx])
                distance=np.empty(len(p),np.float64);t0=time.perf_counter()
                for k in [0,1,2]:
                    m=labels==k
                    if m.any():distance[m]=ns['exact_mean_cosine_knn'](source_norm[sy[ix]==k],target_norm[m])
                assert np.isfinite(distance).all() and np.all((distance>=0)&(distance<=2))
                output=out/f'PCD5NN_{city}_{seed}.parquet';assert not output.exists()
                pd.DataFrame({'sample_id':p.sample_id.to_numpy(),'source_city':city,'seed':seed,'predicted_class':labels,'PCD_5NN':distance}).to_parquet(output,index=False)
                rows.append({'source_city':city,'seed':seed,'test_samples':len(p),'source_train_samples':len(ix),'PCD_5NN':float(distance.mean()),'seconds':time.perf_counter()-t0,'target_labels_read':False})
                point_files.append(output);print('R1_PCD_SAVED',city,seed,len(p),flush=True)
            del source,sx,sy,parts;gc.collect()
    assert len(rows)==25
    pd.DataFrame(rows).to_csv(out/'R1_PCD_ALL_25_SOURCE_SEEDS.csv',index=False,float_format='%.17g')
    directions=pd.DataFrame(rows).groupby('source_city',sort=False,as_index=False).PCD_5NN.mean()
    directions['predicted_macro_gap']=float(c.intercept)+float(c.coefficient)*directions.PCD_5NN
    directions['timing']='POST_OUTCOME_EXPLORATORY'
    freeze={'predictions_generated_at_utc':datetime.now(timezone.utc).isoformat(),'result_timing':'AFTER_KNOWN_TARGET_OUTCOMES','calibrator_unchanged':True,'predictor_inputs_do_not_include_target_labels':True,'data':directions.to_dict(orient='records'),'contract_sha256':sha(out/'R1_CONTRACT_POST_OUTCOME.json')}
    (out/'R1_PREDICTIONS_POST_OUTCOME_FROZEN.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    # Outcomes are joined only here; this is computational separation, not a blind timeline.
    outcomes=pd.read_csv(root/'submission/ijde/stage23c_final_merged/supplementary_data/international_risk_predictions_and_gaps.csv')
    actual=outcomes.loc[outcomes.city.eq('Johannesburg')&outcomes.risk_model.eq('R4')&outcomes.weighting.eq('point_weight'),['source_city','actual_mean_macro_gap']]
    comparison=directions.merge(actual,on='source_city',validate='one_to_one');assert len(comparison)==5
    comparison['signed_error']=comparison.predicted_macro_gap-comparison.actual_mean_macro_gap;comparison['absolute_error']=comparison.signed_error.abs()
    comparison.to_csv(out/'R1_DIRECTION_COMPARISON_POST_OUTCOME.csv',index=False,float_format='%.17g')
    stats={'MAE':float(comparison.absolute_error.mean()),'RMSE':float(np.sqrt(np.mean(comparison.signed_error**2))),'Spearman_rho_descriptive':float(spearmanr(comparison.predicted_macro_gap,comparison.actual_mean_macro_gap).statistic),'Pearson_r_descriptive':float(pearsonr(comparison.predicted_macro_gap,comparison.actual_mean_macro_gap).statistic),'underpredicted_directions':int((comparison.signed_error<0).sum()),'directions':5,'independent_target_cities':1,'actual_high_risk':int((comparison.actual_mean_macro_gap>=.05).sum()),'AUROC':None,'AUROC_reason':'All five directions have the same actual risk class','risk_threshold':.05,'original_R4_or_other_results_changed':False,'execution_sequence':'Calculated from saved predictions during final revision'}
    (out/'R1_POST_OUTCOME_SUMMARY.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    assert all(sha(p)==h for p,h in initial.items())
    files=[p for p in out.iterdir() if p.is_file()]
    (out/'R1_FINAL_MANIFEST.json').write_text(json.dumps({'status':'R1_CALCULATION_COMPLETE','completed_at_utc':datetime.now(timezone.utc).isoformat(),'files':{p.name:sha(p) for p in files},'fit_calls':0,'model_predict_calls':0,'risk_calibration_fit_calls':0,'all_25_keys_complete':True,'original_files_unchanged':True,'timing':'post-outcome; not original frozen external validation'},indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2),flush=True)
if __name__=='__main__':main()
