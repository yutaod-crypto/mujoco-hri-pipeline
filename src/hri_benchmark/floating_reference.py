"""Offline local repairs for floating references; never write a running state."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_reference(study, reference):
    study = Path(study)
    return dict(scene_sha256=sha(study/'scene.xml'),
                initial_sha256=sha(study/'initial_standing.npz'), reference_sha256=sha(reference))


def require_reference(study, reference, duration):
    """Check a geometry certificate before spending a physical attempt."""
    if not np.isfinite(duration) or duration <= .3:
        raise ValueError('Finite duration longer than support settling required')
    if reference is None:
        return
    reference = Path(reference)
    report = json.loads((reference.parent/'report.json').read_text())
    if not report.get('geometry_passed') or report.get('bindings') != bind_reference(study, reference):
        raise ValueError('Missing, failed or stale geometry certificate')
    with np.load(reference) as f:
        time, q = f['time'], f['qpos']
        if (time.ndim != 1 or len(time)<3 or len(q)!=len(time) or
                not np.isfinite(time).all() or not np.isfinite(q).all() or
                np.any(np.diff(time)<=0) or time[0]>0 or time[-1]<duration-1e-9):
            raise ValueError('Finite reference must cover the requested duration')


def reanchor_suffix(model, times, qpos, current_qpos, current_qvel, *, blend_s):
    """Repair a nearby suffix, retaining the original goal and later samples.

    The caller crops the reference at the current time first. A quintic correction
    matches measured position/velocity and decays to zero. This is a bounded local
    proposal, not collision/balance admission or a physical reset. Quaternion
    differences use MuJoCo tangent coordinates. Recheck the entire repaired sweep
    and its join before execution; large changes need a new local IK route.
    """
    t = np.asarray(times, float); q = np.asarray(qpos, float)
    current_qpos, current_qvel = np.asarray(current_qpos,float), np.asarray(current_qvel,float)
    if (t.ndim!=1 or len(t)<3 or q.shape!=(len(t),model.nq) or
            current_qpos.shape!=(model.nq,) or current_qvel.shape!=(model.nv,) or
            not np.isfinite(np.r_[t,q.ravel(),current_qpos,current_qvel,blend_s]).all() or
            np.any(np.diff(t)<=0) or blend_s<=0 or blend_s>t[-1]-t[0]):
        raise ValueError('Finite state, increasing reference times and an available blend interval required')
    delta = np.zeros(model.nv); velocity = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model,delta,1.,q[0],current_qpos)
    mujoco.mj_differentiatePos(model,velocity,float(t[1]-t[0]),q[0],q[1])
    dv = current_qvel-velocity
    # Small-angle local approximation for quaternion velocity; preserve measured
    # qvel separately in the physical checkpoint, then validate the proposed join.
    result = q.copy()
    for i, elapsed in enumerate(t-t[0]):
        if elapsed>=blend_s: continue
        s=elapsed/blend_s
        position_basis=1-10*s**3+15*s**4-6*s**5
        velocity_basis=s-6*s**3+8*s**4-3*s**5
        offset=position_basis*delta+blend_s*velocity_basis*dv
        mujoco.mj_integratePos(model,result[i],offset,1.)
    result[0]=current_qpos
    return result
