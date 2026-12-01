"""Validate current risk-table contracts against saved source-direction results."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,pearsonr
ROOT=Path(__file__).resolve().parents[1]
def validate():
    base=ROOT/'results/final_figures'
    directions=pd.read_csv(base/'international_risk_predictions_and_gaps.csv')
    current=pd.read_csv(base/'international_risk_comparison_current.csv')
    summary=pd.read_csv(base/'external_risk_validation_summary.csv')
    key=['city','source_city','risk_model','weighting']
    assert len(directions)==30 and not directions.duplicated(key).any()
    assert len(current)==20 and not current.duplicated(key).any()
    assert directions.status.eq('EXECUTED').all() and current.status.eq('EXECUTED').all()
    for frame in [directions,current]:
        assert 'signed_error' not in frame
        numeric=['frozen_predicted_macro_gap','actual_mean_macro_gap','absolute_error','signed_error_pred_minus_actual']
        assert np.isfinite(frame[numeric].to_numpy()).all()
        delta=frame.frozen_predicted_macro_gap-frame.actual_mean_macro_gap
        np.testing.assert_allclose(frame.signed_error_pred_minus_actual,delta,rtol=0,atol=1e-12)
        np.testing.assert_allclose(frame.absolute_error,np.abs(delta),rtol=0,atol=1e-12)
    matched=current.merge(directions,on=key,suffixes=('_current','_all'),validate='one_to_one')
    for metric in ['frozen_predicted_macro_gap','actual_mean_macro_gap','absolute_error','signed_error_pred_minus_actual']:
        np.testing.assert_allclose(matched[metric+'_current'],matched[metric+'_all'],rtol=0,atol=1e-12)
    checks=[]
    for row in summary.loc[summary.city_scope.isin(['Johannesburg','FortWorth'])].itertuples(index=False):
        d=directions.loc[directions.city.eq(row.city_scope)&directions.risk_model.eq(row.risk_model)&directions.weighting.eq(row.weighting)]
        assert len(d)==5
        err=d.frozen_predicted_macro_gap-d.actual_mean_macro_gap
        values={'MAE':np.mean(np.abs(err)),'RMSE':np.sqrt(np.mean(err**2)),
                'Spearman_rho':spearmanr(d.frozen_predicted_macro_gap,d.actual_mean_macro_gap).statistic,
                'Pearson_r':pearsonr(d.frozen_predicted_macro_gap,d.actual_mean_macro_gap).statistic}
        for metric,value in values.items():np.testing.assert_allclose(getattr(row,metric),value,rtol=0,atol=1e-12)
        checks.append({'city':row.city_scope,'risk':row.risk_model,'weighting':row.weighting,'metrics':{k:float(v) for k,v in values.items()}})
    r1=pd.read_csv(base/'johannesburg_r1_results.csv')
    assert len(r1)==5 and r1.source_city.is_unique
    coefficients=json.loads((ROOT/'configs/frozen_risk_calibration.json').read_text())['R1']
    expected=float(coefficients['intercept'])+float(coefficients['coefficient'])*r1.PCD_5NN
    np.testing.assert_allclose(r1.predicted_macro_gap,expected,rtol=0,atol=1e-12)
    return {'status':'CURRENT_RESULTS_VALIDATION_PASS','direction_rows':30,'plot_rows':20,
            'single_signed_error_field':'signed_error_pred_minus_actual','international_summary_checks':checks,
            'fitting_calls':0,'model_inference_calls':0}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=validate();args.output.parent.mkdir(exist_ok=True,parents=True);args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result['status'])
