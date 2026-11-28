"""Propose a nearby reference repair from a measured full checkpoint.

The original endpoint and all samples beyond the blend interval are retained.
This proposal is deliberately NOT executable admission: geometry, current human
clearance, balance and joins must be checked before a separately budgeted trial.
"""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from hri_benchmark.floating_reference import reanchor_suffix, sha


def readjust(study, reference, checkpoint, output, blend_s):
    study,reference,checkpoint,output=map(Path,(study,reference,checkpoint,output))
    state=np.load(checkpoint);ref=np.load(reference)
    if str(state['scene_sha256'])!=sha(study/'scene.xml'):
        raise ValueError('Checkpoint belongs to a different scene')
    m=mujoco.MjModel.from_xml_path(str(study/'scene.xml'));d=mujoco.MjData(m)
    mujoco.mj_setState(m,d,state['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    if not np.array_equal(d.qpos,state['qpos']) or not np.array_equal(d.qvel,state['qvel']):
        raise ValueError('Checkpoint state metadata mismatch')
    index=int(np.argmin(abs(ref['time']-d.time)))
    if abs(ref['time'][index]-d.time)>1e-7:raise ValueError('Checkpoint must align with a reference sample')
    times=ref['time'][index:];q=ref['qpos'][index:]
    new=reanchor_suffix(m,times,q,d.qpos,d.qvel,blend_s=blend_s)
    output.mkdir(parents=True,exist_ok=False)
    np.savez(output/'reference.npz',time=times-times[0],qpos=new)
    report=dict(scope='Local reference correction only',geometry_passed=False,physical_admission=False,
                starts_at_simulation_time_s=float(d.time),blend_s=blend_s,
                endpoint_unchanged=bool(np.array_equal(q[-1],new[-1])),
                checkpoint_sha256=sha(checkpoint),source_reference_sha256=sha(reference),
                scene_sha256=sha(study/'scene.xml'),
                note='Reuse full checkpoint when admitted. Do not reset from qpos or replay the old prefix.')
    (output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','reference','checkpoint','output'):p.add_argument(name,type=Path)
    p.add_argument('--blend-s',type=float,default=1.)
    a=p.parse_args();readjust(a.study,a.reference,a.checkpoint,a.output,a.blend_s)
