import json,sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from hri_benchmark.human import HumanRig
from hri_benchmark.human_arm import AnatomicalArm,turn
from hri_benchmark.scene import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
from audit_human_motion import decode,audit
from receiving_hand import ReceivingHand


def test_forearm_rotation_does_not_bend_elbow_or_spin_wrist_joint():
    h=HumanRig(fingers=True,twist_bones=True)
    arm=AnatomicalArm(h);q=np.deg2rad([20,15,-20,70,0,10,5])
    p0,r0=h.fk(arm.angles(q));q[4]=np.deg2rad(60);p1,r1=h.fk(arm.angles(q))
    for n in ('lowerarm01.L','lowerarm02.L','wrist.L'):
        np.testing.assert_allclose(p0[n],p1[n],atol=1e-12)
    np.testing.assert_allclose(r0['lowerarm02.L'].T@r0['wrist.L'],r1['lowerarm02.L'].T@r1['wrist.L'],atol=1e-12)
    assert R.from_matrix(r1['wrist.L']@r0['wrist.L'].T).magnitude()==pytest.approx(np.deg2rad(60))


def test_recorded_rotation_audit_detects_twisted_elbow_and_wrist():
    h=HumanRig(fingers=True,twist_bones=True);arm=AnatomicalArm(h)
    q=np.deg2rad([20,15,-20,70,-30,10,5]);_,rs=h.fk(arm.angles(q))
    recovered,errors=decode(arm,rs);np.testing.assert_allclose(recovered,q,atol=1e-12)
    assert max(errors.values())<1e-12
    rs['lowerarm01.L']=rs['lowerarm01.L']@turn(arm.forearm,.3)
    assert decode(arm,rs)[1]['elbow_off_axis_rad']>.1
    _,rs=h.fk(arm.angles(q));rs['wrist.L']=rs['wrist.L']@turn(np.cross(arm.wrist_bend,arm.palm),.7)
    assert decode(arm,rs)[1]['wrist_forbidden_rotation_rad']>.1


def test_active_receiver_has_connected_bounded_reach_and_no_wrist_spin():
    h=ReceivingHand(json.loads((ROOT/'configs/fork_receiver_anatomical.json').read_text()))
    assert len(h.names)==58
    for t in np.linspace(0,3,61):
        p,r=h.pose(t)
        for side,arm in [('L',h.arm_model),('R',h.other_arm_model)]:
            q,errors=decode(arm,r);arm.validate(q)
            wp,wr=arm.forward(q)
            np.testing.assert_allclose(p['wrist.'+side],wp,atol=1e-10)
            np.testing.assert_allclose(r['wrist.'+side],wr,atol=1e-10)
            assert max(errors.values())<1e-10


def test_invalid_arm_commands_and_unreachable_targets_fail_closed():
    arm=AnatomicalArm(HumanRig(fingers=True,twist_bones=True))
    with pytest.raises(ValueError,match='limits'):arm.validate(np.deg2rad([10,10,0,-15,0,0,0]))
    with pytest.raises(ValueError,match='limits'):arm.validate(np.deg2rad([10,10,0,45,0,170,0]))
    with pytest.raises(ValueError,match='infeasible'):arm.solve([5,5,5],np.eye(3))


def test_previous_twisted_receiver_is_not_anatomically_verified():
    episode=ROOT/'demonstrations/fork_handover_20261126_022211_406070'
    if not episode.exists():
        pytest.skip('Historical rejected recording is excluded from the public release; synthetic anatomical limit tests remain active')
    assert audit(episode)['passed'] is False


def test_tracking_preserves_segment_velocity_and_local_acceleration_bounds():
    from hri_benchmark.human_arm import track_receiver,receiver_coordinates
    h=ReceivingHand(json.loads((ROOT/'configs/fork_receiver_anatomical.json').read_text()))
    q=h.arm_q.copy();p,r=h.arm_model.forward(q);dt=.02;previous_velocity=np.zeros(7)
    for i in range(40):
        t=4+i*dt;before=receiver_coordinates(h,t)
        goal=p+np.array([.002*np.sin(i/15),0,.001*np.sin(i/15)])
        track_receiver(h,goal,r,t,dt)
        np.testing.assert_allclose(receiver_coordinates(h,t),before,atol=1e-12)
        eps=1e-6
        start_velocity=(receiver_coordinates(h,t+eps)-before)/eps
        end_velocity=(receiver_coordinates(h,t+dt)-receiver_coordinates(h,t+dt-eps))/eps
        np.testing.assert_allclose(start_velocity,previous_velocity,atol=2e-5)
        assert np.max(np.abs(end_velocity-previous_velocity))/dt<3.01
        assert np.max(np.abs(end_velocity))<.801
        for u in np.linspace(0,1,5):h.arm_model.validate(receiver_coordinates(h,t+dt*u))
        previous_velocity=np.asarray(h.alignment_path['velocity_after'])


def test_curved_alignment_is_retimed_from_peak_derivatives_not_total_travel():
    from hri_benchmark.human_arm import move_receiver,receiver_coordinates
    h=ReceivingHand(json.loads((ROOT/'configs/fork_receiver_anatomical.json').read_text()))
    move_receiver(h,h.wrist_position,h.goal_R@h.fit['wrist_rotation'],4.,.8,arch=.04)
    times=np.linspace(4,4+h.alignment_duration,2001)
    qs=np.array([receiver_coordinates(h,t) for t in times]);dt=times[1]-times[0]
    assert np.max(abs(np.diff(qs,axis=0)/dt))<1.26
    assert np.max(abs(np.diff(qs,n=2,axis=0)/dt**2))<8.2
    assert np.all(qs>=h.arm_model.low-1e-10) and np.all(qs<=h.arm_model.high+1e-10)
