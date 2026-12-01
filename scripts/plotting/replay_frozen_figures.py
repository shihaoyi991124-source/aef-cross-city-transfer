"""Run existing figure programs on released frozen inputs in a new workspace."""
from pathlib import Path
import argparse,json,os,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_workspace import prepare
def main(destination):
    w=prepare(destination);env=dict(os.environ,MPLBACKEND='Agg',PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    env['PYTHONPATH']=str(w/'external_inputs/scripts')+os.pathsep+env.get('PYTHONPATH','')
    jobs=[('Original framework source','scripts/paper_figures/figure1_framework_stage17b_r.py',[]),('Main Figure 3','scripts/paper_figures/figure4_transfer_matrix_stage17b.py',[]),('Main Figure 5','scripts/paper_figures/figure5_mismatch_gap_stage17b.py',[]),('Main Figure 6','scripts/paper_figures/figure8_transfer_risk_stage17b.py',[]),('Main Figure 4','scripts/paper_figures/figure9_multisource_v2.py',[]),('Supplementary S21/S22','outputs/ijde_revision/stage21b/E2_POSTPROCESS.py',['final']),('Supplementary S23/S24','outputs/ijde_revision/stage21b_r1/E3_FIGURES.py',[])]
    logs=w/'reproduction_logs';logs.mkdir();results=[]
    for i,(label,script,args) in enumerate(jobs):
        r=subprocess.run([sys.executable,str(w/script),*args],cwd=w,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (logs/f'figure_job_{i+1}.txt').write_text(r.stdout+r.stderr,encoding='utf-8')
        results.append({'figure':label,'script':script,'returncode':r.returncode})
        print(label,r.returncode,flush=True)
    (w/'FIGURE_REPLAY_RESULTS.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    if any(r['returncode'] for r in results):raise SystemExit('Some figure replays failed; inspect logs, do not claim a pass')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);main(p.parse_args().workspace)
