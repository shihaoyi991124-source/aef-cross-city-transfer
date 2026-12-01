"""Materialize the documented historical layout in a new, empty workspace.

This command copies code and released aggregate inputs only. It never invokes
training, prediction, Earth Engine, network downloads or label reveal.
"""
from pathlib import Path
import argparse,csv,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(destination):
    destination=Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):raise ValueError('Destination must be new or empty')
    destination.mkdir(parents=True,exist_ok=True)
    for row in csv.DictReader((ROOT/'provenance/source_map.csv').open(encoding='utf-8')):
        p=ROOT/row['packaged_path'];assert sha(p)==row['packaged_sha256']
        out=destination/row['original_path'];assert out.resolve().is_relative_to(destination)
        out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for row in csv.DictReader((ROOT/'provenance/result_manifest.csv').open(encoding='utf-8')):
        rel=row['original_path'].removeprefix('GeoAI_AEF_PUBLIC/')
        out=destination/rel;p=ROOT/row['packaged_path'];assert sha(p)==row['sha256']
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():assert sha(out)==sha(p),str(out)
        else:shutil.copyfile(p,out)
    shutil.copyfile(ROOT/'configs/original_config.json',destination/'config.json')
    (destination/'outputs/paper/figures').mkdir(parents=True,exist_ok=True)
    vendor=ROOT/'third_party/scipilot_plot_helpers'
    for p in vendor.glob('*.py'):
        out=destination/'external_inputs/scripts'/p.name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    # The frozen postprocessor checks the scenario CSV hash, not a recreated fit.
    for name,target in [('e2_prior_scenarios.json','docs/ijde_revision/stage21b/E2_SCENARIOS.json'),('e2_run_manifest.json','outputs/ijde_revision/stage21b/E2_RUN_MANIFEST.json')]:
        if (ROOT/'configs'/name).exists():
            out=destination/target;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'configs'/name,out)
    (destination/'REPLAY_WORKSPACE.json').write_text(json.dumps({'scope':'Code and aggregate-input materialization only; no models executed','source_release_candidate':'1.1.0','missing_inputs':'See docs/REPRODUCTION_SCOPE.md'},indent=2),encoding='utf-8')
    return destination
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--destination',required=True)
    print(prepare(parser.parse_args().destination))
