import importlib.util
from pathlib import Path
import mujoco
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('check_motion_reference',
    Path(__file__).resolve().parents[1]/'scripts/check_motion_reference.py')
cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)


def test_generic_checker_rejects_timing_spike_on_a_different_robot(tmp_path):
    model = tmp_path/'robot.xml'
    model.write_text('<mujoco><worldbody><body><joint name="tool_axis"/>'
                     '<geom size=".1"/></body></worldbody></mujoco>')
    reference = tmp_path/'motion.npz'
    np.savez(reference, time=[0, .01, 2], qpos=[[0], [.2], [.2]])
    bad = cli.check(model, reference, {'tool_axis': 1.})
    assert not bad['passed'] and bad['violations'][0]['peak_rate'] == pytest.approx(20)
    np.savez(reference, time=[0, 1, 2], qpos=[[0], [.1], [.2]])
    good = cli.check(model, reference, {'tool_axis': 1.})
    assert good['passed'] and not good['physical_admission']


def test_free_joint_uses_six_tangent_rates_and_quaternion_sign_equivalence(tmp_path):
    model = tmp_path/'free.xml'
    model.write_text('<mujoco><worldbody><body><freejoint name="mobile_root"/>'
                     '<geom size=".1"/></body></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_path(str(model)); q = np.tile(m.qpos0, (3, 1))
    q[1, 3:] *= -1  # Same physical orientation, not a discontinuous rotation.
    reference = tmp_path/'motion.npz'; np.savez(reference, time=[0, 1, 2], qpos=q)
    assert cli.check(model, reference, {'mobile_root': [1]*6})['passed']
    with pytest.raises(ValueError, match='6 tangent'):
        cli.check(model, reference, {'mobile_root': 1.})
