"""Build the longer H1-03 task and check its live observation/admission interface.

This entrypoint does not claim a composed cup-and-two-plate robot policy. The
inspect command advances one continuous physics instance using held commands;
its report is an interface diagnostic, never a successful task demonstration.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from hri_benchmark.scene import ROOT
from hri_benchmark.h103_bimanual_scene import build_bimanual_scene
from hri_benchmark.h103_shared_workspace import SharedDiningEnv
from hri_benchmark.clearing_observation import ClearingSession


def inspect(out,seconds=1.):
 out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
 spec=json.loads((ROOT/'configs/scenes/h103_long_horizon_v1.json').read_text());definition=json.loads((ROOT/'tasks/h103_long_horizon_v1.json').read_text())
 build_bimanual_scene(out/'scene.xml',spec);(out/'scene.json').write_text(json.dumps(spec,indent=2));(out/'task.json').write_text(json.dumps(definition,indent=2))
 env=SharedDiningEnv(out/'scene.xml',spec,audit=True,profile='faster',interpolate_ik=True);session=ClearingSession(env,definition);initial=session.observe();rows=[initial]
 # With no screened cup trajectory provided, every proposed pickup must be held.
 proposed={'right':{'joint_positions_rad':env.data.qpos[env.arm['right']['qa']].tolist()}}
 filters=[]
 for _ in range(round(seconds/.02)):
  if rows[-1]['task']['failure']:break
  row,filt=session.step(proposed);rows.append(row);filters.append(filt)
  if row['task']['failure']:break
 checks=dict(all_targets_initially_on_table=all(abs(x['position'][2]-.761)<.002 and 'fixture_cart_top'not in x['support_geoms']for x in initial['measurements']['objects'].values()),missing_path_holds_robot=all(x['held']and x['issued_action']=={}for x in filters),no_task_success=not any(x['task']['task_success']for x in rows),clock_advances=bool(np.allclose(np.diff([x['measurements']['time_s']for x in rows]),.02,atol=1e-9,rtol=0)),no_forbidden_contacts=not any(x['measurements']['forbidden_contacts']for x in rows),no_failure=not rows[-1]['task']['failure'])
 (out/'observations.json').write_text(json.dumps(rows,separators=(',',':')));(out/'command_filters.json').write_text(json.dumps(filters,separators=(',',':')))
 report=dict(scope='live long-task evaluator/admission smoke test; no manipulation success',passed=all(checks.values()),checks=checks,full_task_success=False,terminal_task=rows[-1]['task'],duration_s=float(env.data.time),artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest()for n in ('scene.xml','scene.json','task.json','observations.json','command_filters.json')})
 (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['inspect']);p.add_argument('out',type=Path);p.add_argument('--seconds',type=float,default=1.);a=p.parse_args()
 if not np.isfinite(a.seconds)or not .02<=a.seconds<=2:raise SystemExit('Diagnostic duration must be .02–2 seconds')
 raise SystemExit(0 if inspect(a.out,a.seconds)['passed']else 1)
