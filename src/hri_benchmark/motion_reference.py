"""Task-independent timed MuJoCo references and offline state-based repair.

Works with anchored and floating models; no robot names or object/task semantics.
These functions propose targets, never reset or actuate a live simulator.
"""
import mujoco
import numpy as np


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


def reference_derivatives(model, times, qpos, initial_velocity, terminal_velocity=None):
    """Differentiate a repaired path without replacing its measured start velocity.

    Setting the first velocity to zero after a velocity-matched repair creates a
    spurious first acceleration. A stopped phase endpoint is the default; callers
    joining a moving segment can supply its terminal velocity explicitly.
    """
    t=np.asarray(times,float);q=np.asarray(qpos,float);v0=np.asarray(initial_velocity,float)
    vn=np.zeros(model.nv) if terminal_velocity is None else np.asarray(terminal_velocity,float)
    if (t.ndim!=1 or len(t)<3 or q.shape!=(len(t),model.nq) or
            v0.shape!=(model.nv,) or vn.shape!=(model.nv,) or
            not np.isfinite(np.r_[t,q.ravel(),v0,vn]).all() or np.any(np.diff(t)<=0)):
        raise ValueError('Finite increasing reference and matching endpoint velocities required')
    v=np.zeros((len(t),model.nv));v[0]=v0;v[-1]=vn
    for i in range(1,len(t)-1):
        mujoco.mj_differentiatePos(model,v[i],float(t[i+1]-t[i-1]),q[i-1],q[i+1])
    return v,np.gradient(v,t,axis=0)


def reference_rate_check(model, times, qpos, dof_limits):
    """Check timed tangent-space motion before a local correction can amplify it.

    Limits are caller-declared engineering rates, not a naturalness certificate.
    In particular, a long phase label cannot hide an almost instantaneous move
    followed by a hold. Quaternion rates use MuJoCo's position difference.
    """
    t=np.asarray(times,float);q=np.asarray(qpos,float)
    if (t.ndim!=1 or len(t)<2 or q.shape!=(len(t),model.nq) or
            not np.isfinite(np.r_[t,q.ravel()]).all() or np.any(np.diff(t)<=0)):
        raise ValueError('Finite increasing timed reference required')
    if not dof_limits or any(not isinstance(k,(int,np.integer)) or not 0<=k<model.nv or
                            not np.isfinite(v) or v<=0 for k,v in dof_limits.items()):
        raise ValueError('Finite positive limits for valid velocity DOFs required')
    peak=np.zeros(model.nv);rate=np.zeros(model.nv);violations=[]
    for i,dt in enumerate(np.diff(t)):
        mujoco.mj_differentiatePos(model,rate,float(dt),q[i],q[i+1])
        peak=np.maximum(peak,abs(rate))
    for dof,limit in dof_limits.items():
        if peak[dof]>limit+1e-9:
            violations.append(dict(dof=int(dof),peak_rate=float(peak[dof]),limit=float(limit)))
    return dict(passed=not violations,violations=violations,
                peak_rates={str(k):float(peak[k]) for k in dof_limits})
