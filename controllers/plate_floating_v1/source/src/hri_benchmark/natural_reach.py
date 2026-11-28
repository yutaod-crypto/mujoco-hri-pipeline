"""Intent-first, bounded free-arm trajectory design (experimental).

These are engineering priors, not learned human motion or a safety certificate.
The caller supplies task-space hand AND elbow routes before optimization. A path
that cannot satisfy them is rejected; short palm travel alone cannot pass.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ReachIntent:
    palm_route: np.ndarray
    elbow_route: np.ndarray  # torso-frame shoulder-to-elbow vector, in metres
    palm_rotations: np.ndarray
    wrist_indices: tuple = (5, 6)
    preferred_wrist_deg: float = 45.
    minimum_elbow_bend_deg: float = 20.
    maximum_upper_arm_elevation_deg: float = 100.
    palm_corridor_m: float = .065
    elbow_corridor_m: float = .035
    max_evaluations: int = 250
    g1_elbow_index: int | None = None
    weights: dict = field(default_factory=lambda: dict(
        palm=.65, elbow=.35, orientation=.003, wrist=.006,
        bend=.012, elevation=.012, velocity=.025, acceleration=.8,
        reference=.0003, step=.5))


def posture_terms(features, q, intent):
    """Separate hand position from the redundant arm posture used to reach it."""
    return np.r_[
        intent.weights['wrist'] * np.maximum(
            np.abs(q[list(intent.wrist_indices)])-np.radians(intent.preferred_wrist_deg), 0.),
        intent.weights['bend'] * max(np.radians(intent.minimum_elbow_bend_deg)-features['bend_rad'], 0.),
        intent.weights['elevation'] * max(features['elevation_rad']-np.radians(intent.maximum_upper_arm_elevation_deg), 0.)]


def endpoint_constraints(reference, features, intent):
    """Reject incompatible endpoint choices before spending a trajectory solve.

    The optional elbow-encoder sweep is specific to this G1 linkage: its geometric
    shoulder/elbow/wrist-pitch bend depends on elbow angle, not shoulder rotation.
    Other robot adapters must not assume this kinematic property.
    """
    ref=np.asarray(reference);endpoints=[features(ref[i],i)for i in (0,len(ref)-1)]
    checks=dict(endpoint_elbow_bend=all(np.degrees(f['bend_rad'])>=intent.minimum_elbow_bend_deg for f in endpoints),
                endpoint_upper_arm_elevation=all(np.degrees(f['elevation_rad'])<=intent.maximum_upper_arm_elevation_deg for f in endpoints))
    if intent.g1_elbow_index is not None:
        index=intent.g1_elbow_index
        if not 0<=index<ref.shape[1]:raise ValueError('Invalid G1 elbow index')
        bends=[]
        for angle in np.linspace(ref[0,index],ref[-1,index],241):
            q=ref[0].copy();q[index]=angle;bends.append(np.degrees(features(q,0)['bend_rad']))
        checks['compatible_g1_elbow_branch']=min(bends)>=intent.minimum_elbow_bend_deg
    return checks


def design_reach(reference, lower, upper, features, intent):
    """Jointly design a complete path with fixed, already validated endpoints.

    `features(q, sample_index)` returns palm, rotation, elbow_offset, bend_rad and
    elevation_rad in declared frames. It must use a private kinematic state.
    Joint bounds are hard; task/posture corridors are soft during optimization and
    mandatory in the returned candidate result. Collision/physics admission is
    separately required; `candidate_eligible` does not mean executable or natural.
    """
    ref=np.asarray(reference,float);lo=np.asarray(lower,float);hi=np.asarray(upper,float)
    if ref.ndim!=2 or len(ref)<4 or not np.isfinite(ref).all():
        raise ValueError('Need at least four finite joint samples')
    n,k=ref.shape
    for values,shape in ((intent.palm_route,(n,3)),(intent.elbow_route,(n,3)),(intent.palm_rotations,(n,3,3))):
        if np.shape(values)!=shape or not np.isfinite(values).all():raise ValueError('Incomplete finite motion intent')
    if lo.shape!=(k,) or hi.shape!=(k,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo>=hi):raise ValueError('Invalid joint bounds')
    if np.any(ref[[0,-1]]<lo) or np.any(ref[[0,-1]]>hi):raise ValueError('Endpoint violates joint bounds; redesign posture before trajectory')
    if intent.palm_corridor_m<=0 or intent.elbow_corridor_m<=0 or intent.max_evaluations<1:raise ValueError('Invalid corridor or compute budget')
    endpoint_checks=endpoint_constraints(ref,features,intent)
    if not all(endpoint_checks.values()):
        return ref.copy(),dict(candidate_eligible=False,checks=endpoint_checks,
            reason='Redesign the start/goal posture before generating a connecting trajectory',
            evaluations=0,physical_admission=False,human_naturalness_acceptance=False)
    def full(x):return np.vstack([ref[0],x.reshape(n-2,k),ref[-1]])
    def residual(x):
        q=full(x);parts=[];w=intent.weights
        for i in range(1,n-1):
            f=features(q[i],i);velocity=q[i]-q[i-1]
            rotation_error=Rotation.from_matrix(intent.palm_rotations[i]@f['rotation'].T).as_rotvec()
            parts.append(np.r_[w['palm']*(f['palm']-intent.palm_route[i]),
                w['elbow']*(f['elbow_offset']-intent.elbow_route[i]),
                w['orientation']*rotation_error,posture_terms(f,q[i],intent),
                w['reference']*(q[i]-ref[i]),w['velocity']*velocity,
                w['acceleration']*(q[i+1]-2*q[i]+q[i-1]),
                w['step']*np.maximum(abs(velocity)-.08,0.)])
        return np.concatenate(parts)
    width=len(residual(ref[1:-1].ravel()))//(n-2)
    sparse=lil_matrix((width*(n-2),k*(n-2)),dtype=int)
    for i in range(n-2):sparse[i*width:(i+1)*width,max(0,i-1)*k:min(n-2,i+2)*k]=1
    fit=least_squares(residual,np.clip(ref[1:-1],lo+1e-9,hi-1e-9).ravel(),
        bounds=(np.tile(lo,n-2),np.tile(hi,n-2)),jac_sparsity=sparse.tocsr(),
        max_nfev=intent.max_evaluations,ftol=2e-5,gtol=1e-7,xtol=1e-6)
    q=full(fit.x);fs=[features(row,i)for i,row in enumerate(q)]
    palm=np.array([f['palm']for f in fs]);elbow=np.array([f['elbow_offset']for f in fs])
    palm_error=float(np.linalg.norm(palm-intent.palm_route,axis=1).max())
    elbow_error=float(np.linalg.norm(elbow-intent.elbow_route,axis=1).max())
    minimum_bend=float(np.degrees(min(f['bend_rad']for f in fs)))
    maximum_elevation=float(np.degrees(max(f['elevation_rad']for f in fs)))
    checks=dict(solver_converged=bool(fit.success),palm_corridor=palm_error<=intent.palm_corridor_m,
                elbow_bend=minimum_bend>=intent.minimum_elbow_bend_deg,
                upper_arm_elevation=maximum_elevation<=intent.maximum_upper_arm_elevation_deg,
                elbow_corridor=elbow_error<=intent.elbow_corridor_m,
                endpoints_preserved=bool(np.array_equal(q[[0,-1]],ref[[0,-1]])))
    return q,dict(candidate_eligible=all(checks.values()),checks=checks,
        max_palm_route_error_m=palm_error,max_elbow_route_error_m=elbow_error,
        minimum_elbow_bend_deg=float(np.degrees(min(f['bend_rad']for f in fs))),
        maximum_upper_arm_elevation_deg=float(np.degrees(max(f['elevation_rad']for f in fs))),
        maximum_wrist_deg=float(np.degrees(abs(q[:,list(intent.wrist_indices)]).max())),
        evaluations=fit.nfev,physical_admission=False,human_naturalness_acceptance=False)


def validate_motion_design(source, plan):
    """Require hash-bound intent/posture evidence before spending a physics trial."""
    import hashlib,json
    from pathlib import Path
    if not plan.get('motion_design',{}).get('required'):return
    source=Path(source);report=json.loads((source/'design_report.json').read_text())
    phases=report.get('phases',[])
    expected=plan['motion_design']['phase_sides']
    actual=[[r['phase'],r['side']]for r in phases]
    required={'solver_converged','palm_corridor','elbow_corridor','elbow_bend','upper_arm_elevation','endpoints_preserved'}
    if not phases or not expected or actual!=expected or not report.get('candidate_eligible') or not all(
        r.get('candidate_eligible') and required<=set(r.get('checks',{})) and all(r['checks'].values()) for r in phases):
        raise ValueError('Motion design rejected: redesign posture or route before execution')
    hashes=report.get('artifact_sha256',{})
    if not {'scene.xml','turn_plan.json','motion_intents.json'}<=set(hashes):
        raise ValueError('Motion design lacks bound scene, plan and intent')
    for name,expected_hash in hashes.items():
        path=source/name
        if path.resolve().parent!=source.resolve() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Stale motion design: '+name)


def validate_admission_scope(admission, stop_phase=None):
    """A geometry certificate for a local prefix cannot admit a complete run."""
    required_stop=admission.get('allowed_stop_phase')
    if required_stop is not None and stop_phase!=required_stop:
        raise ValueError('Admission is limited to stop phase '+required_stop)
