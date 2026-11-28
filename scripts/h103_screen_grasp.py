"""Cheap geometry rejection before spending a physical-trial budget.

Sets joint poses only in a fresh, non-running geometry model. A screen pass is
never a grasp-success claim; force retention and the complete path still need
independent physics execution.
"""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from hri_benchmark.h103_practice import PracticeEnv,initialize
from hri_benchmark.dining_scene import DiningHumans
from hri_benchmark.scene import ROOT
from hri_benchmark.convex_clearance import ConvexClearance


def screen(candidate):
    e=PracticeEnv(ROOT/'evaluations/h103_scene/scene.xml',human=DiningHumans(),ready_reset=False,target='returned_'+candidate['kind']);m,d=e.model,e.data;a=e.arm['right'];h=e.hand['right']
    initialize(e,candidate,dict(kind=candidate['kind'],place=False))
    d.qpos[a['qa']]=candidate['arm_q'];d.qpos[a['qa']]=e.ik('right',candidate['palm'],candidate['quaternion_wxyz']);d.qpos[h.qa]=h.clip(candidate['closed']);mujoco.mj_forward(m,d)
    clearance=ConvexClearance(m);contacts=[]
    for finger,normal,target in zip(('thumb','index','middle'),candidate['outward_normals'],candidate['contact_targets']):
        g=m.geom('right_'+finger+'_elastomer').id;n=np.asarray(normal);n/=np.linalg.norm(n);vertices=clearance.world_vertices(d,g);projection=vertices@(-n);weights=np.exp((projection-projection.max())/.001);point=np.sum(vertices*weights[:,None],axis=0)/weights.sum();error=point-target;gap=float(error@n)
        contacts.append(dict(finger=finger,point=point.tolist(),surface_target=target,normal_error_m=gap,tangential_error_m=float(np.linalg.norm(error-gap*n))))
    collisions=[]
    for c in d.contact:
        names=[m.geom(g).name or '' for g in (c.geom1,c.geom2)]
        if any(n.startswith('right_') for n in names) and any(n.startswith(('dish_','fixture_','human_')) for n in names) and c.dist<-.0005:
            collisions.append(dict(geoms=names,penetration_m=-float(c.dist)))
    checks=dict(reachable=e.last_ik['right']['position_error_m']<.003 and e.last_ik['right']['orientation_error_rad']<.03,selected_pad_regions=max(abs(c['normal_error_m']) for c in contacts)<.004 and max(c['tangential_error_m'] for c in contacts)<.02,closed_pose_clearance=not collisions)
    return dict(candidate_id=candidate['id'],scope='geometry_rejection_only',reset='Same declared component reset as h103_action; cup staged on cart for plate practice',physical_grasp_verified=False,checks=checks,eligible_for_physical_trial=all(checks.values()),contacts=contacts,collisions=collisions,ik=e.last_ik['right'],note='Local conservative proposal screen. A pass still requires open-preshape/swept-path checks and physical retention; archived physical evidence is evaluated separately.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidates');p.add_argument('--index',type=int,default=0);p.add_argument('--out',required=True);a=p.parse_args();values=json.loads(Path(a.candidates).read_text());candidate=values[a.index] if isinstance(values,list) else values
    result=screen(candidate)
    with Path(a.out).open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
