"""Reproducible development cases; every case gets a fresh full physics forecast.

This is a small local regression suite, not a statistical benchmark success rate.
Failed candidates and exhausted searches stay archived. Nothing selects review clips.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from scipy.spatial.transform import Rotation as R
from hri_benchmark.scene import ROOT

CASES = {
    'reset_x_plus':dict(translation=[.003,0,0]),
    'reset_x_minus':dict(translation=[-.003,0,0]),
    'reset_y_plus':dict(translation=[0,.003,0]),
    'reset_yaw_plus':dict(yaw_degrees=2),
    'reset_yaw_minus':dict(yaw_degrees=-2),
    'human_stance_y_plus':dict(human_translation=[0,.005,0]),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    parser.add_argument('--definition',type=Path,default=ROOT/'tasks/fork_handover_anatomical.json')
    args=parser.parse_args()
    from fork_example import load_definition
    base=load_definition(args.definition)
    destination=ROOT/'evaluations'/('object_planning_'+str(time.time_ns()));destination.mkdir()
    results=[]
    for name in args.cases:
        spec=deepcopy(base);change=CASES[name];pose=spec['planning']['initial_object_pose']
        pose['position']=[a+b for a,b in zip(pose['position'],change.get('translation',[0,0,0]))]
        pose['quaternion_wxyz']=(R.from_euler('z',change.get('yaw_degrees',0),degrees=True)*R.from_quat(pose['quaternion_wxyz'],scalar_first=True)).as_quat(scalar_first=True).tolist()
        if change.get('human_translation'):
            receiver=json.loads((ROOT/spec['receiver_file']).read_text())
            receiver['human_origin']=[a+b for a,b in zip(receiver['human_origin'],change['human_translation'])]
            receiver_path=destination/(name+'_receiver.json');receiver_path.write_text(json.dumps(receiver,indent=2))
            spec['receiver_file']=str(receiver_path.relative_to(ROOT))
        definition=destination/(name+'.json');definition.write_text(json.dumps(spec,indent=2))
        log=destination/(name+'.log')
        with log.open('w') as stream:
            process=subprocess.run([sys.executable,str(ROOT/'scripts/fork_example.py'),'plan','--definition',str(definition),'--no-render'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
        text=log.read_text();plan=None
        # The final CLI payload contains the bound, independently verified plan.
        if process.returncode==0:
            try:plan=json.loads(text[text.rfind('\n{')+1:])['plan']
            except (KeyError,ValueError):pass
        results.append(dict(case=name,change=change,passed=process.returncode==0 and plan is not None,plan=plan,log=str(log.relative_to(ROOT))))
        result=dict(schema_version=1,cases=results,passed=sum(x['passed'] for x in results),attempted=len(results),scope='Local development perturbations; full forecast and action replay, no population or held-out success claim')
        (destination/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(results[-1]),flush=True)
    print(destination/'results.json')
    return 0 if all(x['passed'] for x in results) else 1


if __name__=='__main__':raise SystemExit(main())
