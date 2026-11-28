import numpy as np
import pytest
from hri_benchmark.natural_reach import ReachIntent,design_reach,posture_terms


def scenario():
    u=np.linspace(0,1,21);ref=np.zeros((21,7));ref[:,0]=u*.2
    # Same hand path but an unnecessary outward elbow sweep and wrist bend.
    ref[:,1]=.4*np.sin(np.pi*u);ref[:,5]=.7*np.sin(np.pi*u)
    ref[[0,-1],1:]=0
    palm=np.c_[ref[:,0],np.zeros((21,2))]
    intent=ReachIntent(palm,np.tile([.05,0,-.05],(21,1)),np.tile(np.eye(3),(21,1,1)),preferred_wrist_deg=10)
    def features(q,i):
        return dict(palm=np.array([q[0],0,0]),elbow_offset=np.array([.05,q[1],-.05]),rotation=np.eye(3),bend_rad=1.,elevation_rad=.8)
    return ref,intent,features


def test_design_resolves_elbow_swing_even_when_hand_path_is_already_direct():
    ref,intent,features=scenario();original=ref.copy()
    q,report=design_reach(ref,np.full(7,-2.),np.full(7,2.),features,intent)
    assert report['candidate_eligible']
    assert np.max(abs(q[:,1]))<.02
    assert np.max(abs(q[:,5]))<.25
    assert np.array_equal(q[[0,-1]],ref[[0,-1]])
    assert np.array_equal(ref,original)
    assert not report['physical_admission']
    assert not report['human_naturalness_acceptance']


def test_bad_endpoint_requires_posture_redesign_instead_of_clipping():
    ref,intent,features=scenario();ref[-1,0]=3.
    with pytest.raises(ValueError,match='Endpoint violates'):
        design_reach(ref,np.full(7,-2.),np.full(7,2.),features,intent)


def test_posture_objective_distinguishes_same_hand_pose():
    ref,intent,features=scenario();q=np.zeros(7);f=features(q,0)
    comfortable=posture_terms(f,q,intent)
    q[5]=1.1;f.update(bend_rad=.01,elevation_rad=2.4)
    awkward=posture_terms(f,q,intent)
    assert np.linalg.norm(awkward)>np.linalg.norm(comfortable)
    assert np.all(awkward>=comfortable)


def test_short_hand_route_cannot_hide_straight_elbow():
    ref,intent,features=scenario()
    def straight(q,i):
        f=features(q,i);f['bend_rad']=.01;return f
    _,report=design_reach(ref,np.full(7,-2.),np.full(7,2.),straight,intent)
    assert report['evaluations']==0
    assert not report['checks']['endpoint_elbow_bend']
    assert not report['candidate_eligible']


def test_design_admission_rejects_failed_or_changed_plan(tmp_path):
    import json,hashlib
    from hri_benchmark.natural_reach import validate_motion_design
    p=dict(motion_design=dict(required=True,phase_sides=[['reach','left']]))
    (tmp_path/'turn_plan.json').write_text(json.dumps(p))
    (tmp_path/'scene.xml').write_text('synthetic fixture')
    (tmp_path/'motion_intents.json').write_text('{}')
    hashes={n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest()for n in ('scene.xml','turn_plan.json','motion_intents.json')}
    checks={n:True for n in ('solver_converged','palm_corridor','elbow_corridor','elbow_bend','upper_arm_elevation','endpoints_preserved')}
    report=dict(candidate_eligible=False,phases=[dict(phase='reach',side='left',candidate_eligible=True,checks=checks)],artifact_sha256=hashes)
    path=tmp_path/'design_report.json';path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='Motion design rejected'):validate_motion_design(tmp_path,p)
    report['candidate_eligible']=True;path.write_text(json.dumps(report));validate_motion_design(tmp_path,p)
    (tmp_path/'turn_plan.json').write_text('changed')
    with pytest.raises(ValueError,match='Stale motion design'):validate_motion_design(tmp_path,p)


def test_incompatible_g1_elbow_branch_is_rejected_before_optimization(monkeypatch):
    from dataclasses import replace
    import hri_benchmark.natural_reach as planner
    ref,intent,features=scenario();ref[:,3]=np.linspace(0,2.1,len(ref))
    intent=replace(intent,g1_elbow_index=3)
    def linkage(q,i):
        f=features(q,i);f['bend_rad']=abs(q[3]-1.3);return f
    def forbidden_solve(*args,**kwargs):raise AssertionError('Do not optimize an incompatible endpoint pair')
    monkeypatch.setattr(planner,'least_squares',forbidden_solve)
    q,report=design_reach(ref,np.full(7,-3.),np.full(7,3.),linkage,intent)
    assert report['checks']['endpoint_elbow_bend']
    assert not report['checks']['compatible_g1_elbow_branch']
    assert report['evaluations']==0
    assert np.array_equal(q,ref)


def test_empty_motion_design_cannot_admit_execution(tmp_path):
    import json
    from hri_benchmark.natural_reach import validate_motion_design
    (tmp_path/'design_report.json').write_text(json.dumps(dict(candidate_eligible=True,phases=[])))
    with pytest.raises(ValueError,match='Motion design rejected'):
        validate_motion_design(tmp_path,dict(motion_design=dict(required=True,phase_sides=[])))


def test_local_admission_cannot_authorize_a_full_or_longer_trial():
    from hri_benchmark.natural_reach import validate_admission_scope
    certificate=dict(allowed_stop_phase='left_carry')
    validate_admission_scope(certificate,'left_carry')
    for stop in (None,'right_carry','completed'):
        with pytest.raises(ValueError,match='limited to stop phase'):
            validate_admission_scope(certificate,stop)
