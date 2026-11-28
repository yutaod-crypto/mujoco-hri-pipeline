import numpy as np
from hri_benchmark.rendezvous import TransferProtocol,HeldReachHuman,HeldReachClock

def flags(**changes):
    values=dict(receiver_ready=True,robot_arrived=True,robot_holds=True,human_supports=False,robot_released=False,human_retains=False)
    return dict(values,**changes)

def test_waiting_human_pose_does_not_retract_on_a_timer():
    human=HeldReachHuman();clock=HeldReachClock()
    a,ra=human.pose(clock.sample(3.)[0]);b,rb=human.pose(clock.sample(100.)[0])
    for name in a:
        np.testing.assert_array_equal(a[name],b[name]);np.testing.assert_array_equal(ra[name],rb[name])
    assert clock.sample(100.)[1]=='hold_receiving_pose'

def test_no_human_support_means_no_release_even_after_arrival():
    p=TransferProtocol()
    for t in np.arange(0,10,.02):p.update(float(t),**flags())
    assert p.phase=='wait_human_support'
    assert not any(e['after']=='release' for e in p.events)

def test_takeover_requires_shared_support_then_release_then_retention():
    p=TransferProtocol()
    for t in np.arange(0,1,.02):p.update(float(t),**flags())
    for t in np.arange(1,1.5,.02):p.update(float(t),**flags(human_supports=True))
    assert p.phase=='release'
    for t in np.arange(1.5,2,.02):p.update(float(t),**flags(human_supports=True,robot_holds=False,robot_released=True))
    assert p.phase=='verify_takeover'
    for t in np.arange(2,2.4,.02):p.update(float(t),**flags(robot_holds=False,human_supports=True,robot_released=True,human_retains=True))
    assert p.phase=='verify_takeover'
    for t in np.arange(2.4,2.8,.02):p.update(float(t),**flags(robot_holds=False,human_supports=True,robot_released=True,human_retains=True))
    assert p.phase=='retreat'

def test_missing_robot_grasp_prevents_takeover_even_in_receiving_area():
    p=TransferProtocol()
    for t in np.arange(0,10,.02):p.update(float(t),**flags(robot_holds=False,human_supports=True))
    assert p.phase=='approach'

def test_loss_of_support_cancels_release():
    p=TransferProtocol();p.phase='release'
    assert p.update(1.,**flags(human_supports=False))=='abort_lost_support'


def test_receiver_or_robot_moving_out_of_position_blocks_release():
    for changes in (dict(receiver_ready=False),dict(robot_arrived=False)):
        p=TransferProtocol();p.phase='wait_human_support'
        for t in np.arange(0,2,.02):p.update(float(t),**flags(human_supports=True,**changes))
        assert p.phase=='wait_human_support'


def test_sparse_support_samples_cannot_accumulate_release_dwell():
    p=TransferProtocol();p.phase='wait_human_support'
    for t in np.arange(0,2,.1):p.update(float(t),**flags(human_supports=True))
    assert p.phase=='wait_human_support'
