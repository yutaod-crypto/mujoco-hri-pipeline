"""Compare measured motion over equal-length episodes of the same exercise."""
import argparse,json
from pathlib import Path
from hri_benchmark.scene import ROOT
p=argparse.ArgumentParser();p.add_argument('smooth');p.add_argument('legacy');p.add_argument('delayed');a=p.parse_args()
records={k:json.loads((Path(getattr(a,k))/'report.json').read_text()) for k in ('smooth','legacy','delayed')}
s,b=records['smooth'],records['legacy']
assert s['execution']['human_config']==b['execution']['human_config'] and s['execution']['ready_reset']==b['execution']['ready_reset']
assert abs(s['duration']-b['duration'])<1e-9
assert s['sequence_completed'] and b['sequence_completed']
result=dict(selected_profile='smooth',same_path_same_human_same_budget=True,
    completion_time_reduction_percent=100*(1-s['completed_at']/b['completed_at']),
    peak_arm_jerk_reduction_percent=100*(1-s['motion_metrics']['arm_jerk_max']/b['motion_metrics']['arm_jerk_max']),
    arm_acceleration_rms_reduction_percent=100*(1-s['motion_metrics']['arm_acceleration_rms']/b['motion_metrics']['arm_acceleration_rms']),
    episodes={k:dict(path=str(getattr(a,k)),completed_at=r['completed_at'],motion_metrics=r['motion_metrics'],human_config=r['execution']['human_config']) for k,r in records.items()},
    limitations='Two smooth-controller timing conditions, one layout, ready-pose reset; no hardware safety certification or package transfer. Peak derivatives are finite-difference measurements.',human_review='pending')
(ROOT/'evaluations/motion_comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
