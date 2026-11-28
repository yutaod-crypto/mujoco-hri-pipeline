from copy import deepcopy
from hri_benchmark.bimanual_plate import receiver_support_ready,SustainedEvidence


def sample():
    return dict(hands={s:dict(finger_force_n=dict(thumb=.5,index=.3,middle=.3,ring=0.,pinky=0.),upward_force_n=.5) for s in ('left','right')},support_geoms=[],tilt_deg=1.)


def test_contact_without_load_does_not_release_giver():
    row=sample();assert receiver_support_ready(row)
    row['hands']['right']['upward_force_n']=0.
    assert not receiver_support_ready(row)
    row['hands']['right']['upward_force_n']=-1.
    assert not receiver_support_ready(row)


def test_receiver_needs_opposition_and_no_table_support():
    for modification in ('thumb','fingers','table','tilt','giver'):
        row=sample()
        if modification=='thumb':row['hands']['right']['finger_force_n']['thumb']=0.
        if modification=='fingers':row['hands']['right']['finger_force_n'].update(index=0.,middle=0.)
        if modification=='table':row['support_geoms']=['fixture_dining_top']
        if modification=='tilt':row['tilt_deg']=30.
        if modification=='giver':row['hands']['left']['finger_force_n']['thumb']=0.
        assert not receiver_support_ready(row),modification


def test_support_timer_resets_on_loss_or_missing_sample():
    evidence=SustainedEvidence(.15)
    for t in (0,.02,.04,.06,.08,.10,.12,.14):assert not evidence.update(True,t)
    assert evidence.update(True,.16)
    assert not evidence.update(False,.18)
    assert not evidence.update(True,.20)
    assert not evidence.update(True,.40)
    for t in (.42,.44,.46,.48,.50,.52,.54):assert not evidence.update(True,t)
    assert evidence.update(True,.56)
    assert not evidence.update(True,.56)
    assert not evidence.update(True,.50)


def test_motion_fraction_is_clamped_before_slerp():
    import numpy as np
    from hri_benchmark.bimanual_plate import interpolate_pose
    start=dict(position=[0.,0.,0.],quaternion_wxyz=[1.,0.,0.,0.],normals=[[0.,0.,1.]])
    end=dict(position=[1.,2.,3.],quaternion_wxyz=[0.,0.,0.,1.],normals=[[0.,0.,1.]])
    for fraction in (1.,1.+1e-15,1.+1e-8):
        actual=interpolate_pose(start,end,fraction)
        np.testing.assert_allclose(actual['position'],end['position'])
        np.testing.assert_allclose(actual['quaternion_wxyz'],end['quaternion_wxyz'],atol=1e-14)
    np.testing.assert_allclose(interpolate_pose(start,end,-1e-15)['position'],start['position'])
