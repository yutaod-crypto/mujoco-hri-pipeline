"""Joint/waist commands must remain finite, bounded actuator inputs."""
import json
import numpy as np
import pytest
from hri_benchmark.scene import ROOT
from hri_benchmark.h103_shared_workspace import SharedDiningEnv

@pytest.fixture(scope='module')
def env():
    source=ROOT/'assets/generated/templates/plate_verified'
    return SharedDiningEnv(source/'scene.xml',json.loads((source/'scene.json').read_text()),profile='faster',interpolate_ik=True)

@pytest.mark.parametrize('action',[
    {'waist_yaw_rad':float('nan')},
    {'waist_yaw_rad':10.},
    {'left':{'joint_positions_rad':[99.]*7}},
    {'left':{'joint_positions_rad':[0.]*6}},
    {'left':{'joint_positions_rad':[0.]*7,'position':[0.,0.,0.]}},
])
def test_invalid_joint_requests_do_not_step_physics(env,action):
    before=env.data.qpos.copy();time=env.data.time
    with pytest.raises(ValueError):env.step(action)
    assert env.data.time==time
    np.testing.assert_array_equal(env.data.qpos,before)


def test_joint_command_is_rate_limited_physics_not_pose_playback(env):
    side='left';a=env.arm[side];before=env.data.qpos[a['qa']].copy();target=before.copy();target[0]+=.1
    t=env.data.time;env.step({side:{'joint_positions_rad':target.tolist()},'waist_yaw_rad':-.1})
    assert env.data.time==pytest.approx(t+.02)
    assert np.max(abs(env.data.qpos[a['qa']]-before))<.01
    assert not np.allclose(env.data.qpos[a['qa']],target)
    assert abs(env.data.ctrl[env.model.actuator('waist_yaw_joint').id])<.001
