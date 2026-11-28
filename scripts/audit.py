"""Meaningful data/model checks independent of the robot solver's success labels."""
import hashlib
import json
from pathlib import Path
import h5py
import mujoco
import numpy as np
from hri_benchmark.scene import ROOT, build_scene, reset_config
from hri_benchmark.environment import Environment, Policy

def main():
    config=reset_config(200)
    path=build_scene(config,ROOT/'assets/generated/audit.xml')
    env=Environment(path,config);m=env.model
    assets=json.loads((ROOT/'assets/vendor/manifest.json').read_text())
    assets_ok=all(hashlib.sha256((ROOT/'assets/vendor'/name/file).read_bytes()).hexdigest()==digest for name,entry in assets.items() for file,digest in entry['files_sha256'].items())
    other=Environment(path,config)
    reset_equal=np.array_equal(env.data.qpos,other.data.qpos) and np.array_equal(env.data.mocap_pos,other.data.mocap_pos)
    obs=env.observation()
    private_fields={'condition','human_delay','blocked_slot','success','phase','schedule'}
    no_private_fields=not bool(private_fields & set(obs))
    # At a chosen target, an occupying hand must change the reactive decision.
    clear={**obs,'human_hand':np.array([.80,-.3,1.08])}
    occupied={**obs,'human_hand':np.array([.38,-.34,.985])}
    pa,pb=Policy('reactive'),Policy('reactive');pa.act(clear);pb.act(occupied)
    dependency=(pa.stage=='pregrasp' and pb.stage=='choose')
    records=[]
    for fpath in sorted((ROOT/'demonstrations').glob('*/episode.h5')):
        with h5py.File(fpath) as f:
            T=len(f['ctrl']);shapes_ok=all(len(f[key])==T for key in ['qpos','qvel','state','eq_active','eq_data','stage','contacts'])
            report=json.loads(f.attrs['metadata'])
            records.append({'run':fpath.parent.name,'frames':T,'aligned':shapes_ok,'finite':all(np.isfinite(f[key][:]).all() for key in ['qpos','qvel','ctrl']),
                            'review_pending':report['human_review']=='pending','full_task_not_claimed':not report['full_H1_01_success'],
                            'time_monotonic':bool(np.all(np.diff(f['state'][:,0])>0))})
    report={'compiled':True,'nq':m.nq,'nv':m.nv,'nu':m.nu,'expected_73_actuators':m.nu==73,'pinned_asset_hashes_match':assets_ok,
            'same_seed_reset_exact':reset_equal,'policy_private_fields_absent':no_private_fields,'human_state_changes_policy_decision':dependency,'recordings':records}
    (ROOT/'evaluations/audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='recordings'}));print(len(records),'recordings audited')
    assert assets_ok and reset_equal and no_private_fields and dependency and m.nu==73
    assert all(x['aligned'] and x['finite'] and x['review_pending'] and x['full_task_not_claimed'] for x in records)

if __name__=='__main__':main()
