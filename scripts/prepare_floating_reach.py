"""Prepare a separate unassisted G1 standing study from a downloaded scene.

This is a new reset, not a physical continuation of the anchored episode.
"""
import argparse
import json
from pathlib import Path
import shutil

import h5py
import mujoco
import numpy as np

from hri_benchmark.floating_base import floating_variant, DoubleSupportController
from replay_example import relocate, ROOT


def prepare(episode, output, request, budget):
    episode,output,request=map(Path,(episode,output,request))
    if budget<1 or budget>3:raise ValueError('Use an explicit small budget of 1 to 3 trials')
    output.mkdir(parents=True,exist_ok=False)
    relocation=relocate(episode/'scene.xml',output/'anchored_scene.xml')
    old=mujoco.MjModel.from_xml_path(str(output/'anchored_scene.xml'))
    m=floating_variant(output/'anchored_scene.xml',output/'scene.xml');d=mujoco.MjData(m)
    with h5py.File(episode/'trajectory.h5')as f:
        q=f['qpos'][0]
        for key in ('mocap_pos','mocap_quat'):
            value=f[key][:];getattr(d,key)[:]=value[0]if value.ndim==3 else value
    for j in range(old.njnt):
        size=7 if old.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 4 if old.jnt_type[j]==mujoco.mjtJoint.mjJNT_BALL else 1
        dst=m.joint(old.joint(j).name).qposadr[0];src=old.jnt_qposadr[j]
        d.qpos[dst:dst+size]=q[src:src+size]
    for side in ('left','right'):
        for name,v in [('hip_pitch',-.15),('knee',.3),('ankle_pitch',-.15)]:
            d.qpos[m.joint(side+'_'+name+'_joint').qposadr[0]]=v
    base=m.joint('robot_floating_base').qposadr[0];d.qpos[base+1]-=.03
    mujoco.mj_forward(m,d)
    feet=[g for g in range(m.ngeom)if m.body(int(m.geom_bodyid[g])).name in ('left_ankle_roll_link','right_ankle_roll_link')
          and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and (m.geom_contype[g]or m.geom_conaffinity[g])]
    d.qpos[base+2]-=min(d.geom_xpos[g,2]-m.geom_size[g,0]for g in feet)+.00005
    mujoco.mj_forward(m,d)
    controller=DoubleSupportController(m,d);ctrl,diagnostic=controller.command(d,d.qpos.copy())
    np.savez(output/'initial_standing.npz',qpos=d.qpos,qvel=d.qvel,mocap_pos=d.mocap_pos,mocap_quat=d.mocap_quat,ctrl=ctrl)
    shutil.copyfile(request,output/'wrist_probe.json')
    shutil.copyfile(episode/'turn_plan.json',output/'turn_plan.json')
    study=dict(scope='Isolated free-base in-place reach; no pickup, moving-human interaction or walking',
               physical_trial_budget=budget,physical_attempts=[],geometry_candidate_budget=6,
               reset_changes=dict(base_y_m=-.03,knees_rad=.3,zero_initial_velocity=True,
                   reason='Crouch and 3 cm table clearance before simulation; not a continuation of the anchored model'),
               evaluation=dict(maximum_foot_slip_m=.015,maximum_pelvis_tilt_deg=10,
                   minimum_support_margin_m=.005,minimum_each_foot_load_n=20,maximum_palm_tracking_error_m=.025),
               static_qp_residual=diagnostic['dynamics_residual'],physical_admission=False)
    (output/'study.json').write_text(json.dumps(study,indent=2))
    (output/'relocation.json').write_text(json.dumps(relocation,indent=2))
    print('Prepared new reset; run design_floating_reach.py before a bounded physical trial:',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--request',type=Path,default=ROOT/'examples/floating_reach_v1/request.json')
    p.add_argument('--budget',type=int,default=3)
    a=p.parse_args();prepare(a.episode,a.output,a.request,a.budget)
