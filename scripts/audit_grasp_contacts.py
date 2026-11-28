"""Summarize the actual receiving fingers during final retention; no success override."""
import argparse,gzip,hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np
from hri_benchmark.scene import ROOT


def audit(episode):
    episode=Path(episode);m=mujoco.MjModel.from_xml_path(str(episode/'scene.xml'))
    cfg=json.loads((episode/'execution.json').read_text());fingers=cfg['receiver'].get('grasp_fingers',[1,2]);obj=m.body('fork').id
    with h5py.File(episode/'trajectory.h5') as f:terminal=float(f['terminal_time'][()])
    rows=[]
    with gzip.open(episode/'oracle_observations.jsonl.gz','rt') as stream:
        for line in stream:
            obs=json.loads(line)
            if obs['time']<terminal-2.-1e-7:continue
            forces={str(f):0. for f in fingers};up=0.;robot=0.;points={str(f):[] for f in fingers}
            for c in obs['contacts']:
                ids=[int(m.geom_bodyid[g]) for g in c['geom_ids']]
                if obj not in ids:continue
                k=ids.index(obj);name=m.body(ids[1-k]).name;normal=max(0.,float(c['wrench_contact_frame'][0]))
                if name.startswith('right_'):robot+=normal
                for f in fingers:
                    if name.startswith(f'human_finger{f}-') and name.endswith('.L'):
                        forces[str(f)]+=normal;up+=c['force_world'][2]*(1 if k==1 else -1)
                        if normal>.05:points[str(f)].append(c['position_world'])
            rows.append(dict(time_s=obs['time'],normal_force_n=forces,human_upward_force_n=up,robot_normal_force_n=robot,contact_positions_world_m=points))
    summary={str(f):dict(min_n=min(r['normal_force_n'][str(f)] for r in rows),mean_n=float(np.mean([r['normal_force_n'][str(f)] for r in rows])),max_n=max(r['normal_force_n'][str(f)] for r in rows)) for f in fingers}
    result=dict(schema_version=1,episode=episode.name,window='Final two seconds before terminal state',samples=len(rows),receiving_finger_names={str(f):{1:'thumb',2:'index',3:'middle'}[f] for f in fingers},normal_force_summary=summary,object_weight_n=float(m.body_mass[obj])*9.81,human_upward_force_min_n=min(r['human_upward_force_n'] for r in rows),robot_normal_force_max_n=max(r['robot_normal_force_n'] for r in rows),all_declared_fingers_in_contact=all(v['min_n']>.05 for v in summary.values()),rows=rows,artifact_sha256={name:hashlib.sha256((episode/name).read_bytes()).hexdigest() for name in ['scene.xml','execution.json','trajectory.h5','oracle_observations.jsonl.gz']},limitation='Simulation contact forces; not calibrated human tissue forces. Independent handover_checks.json determines success.')
    out=ROOT/'docs/evidence'/(episode.name+'_grasp_contacts.json');out.write_text(json.dumps(result,indent=2)+'\n');return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');print(audit(p.parse_args().episode))
