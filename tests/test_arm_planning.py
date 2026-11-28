import json
from pathlib import Path
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from hri_benchmark.arm_planning import ArmKinematics, plan_arm, sample_joint_plan

ROOT = Path(__file__).resolve().parents[1]


def request():
    r = json.loads((ROOT/'examples/arm_requests/reach.json').read_text())
    r['model'] = str(ROOT/'tests/fixtures/arm_planning.xml')
    return r


@pytest.mark.parametrize('intent', ['reach', 'retreat'])
def test_same_api_plans_two_different_free_arm_actions(intent):
    r = request(); r['intent'] = intent
    if intent == 'retreat':
        r['start_joints_rad'], r['goal']['joints_rad'] = r['goal']['joints_rad'], r['start_joints_rad']
    plan, report = plan_arm(r, ROOT)
    json.dumps(plan, allow_nan=False); json.dumps(report, allow_nan=False)
    assert report['geometry_candidate_passed']
    assert not report['physical_admission'] and not report['moving_humans_checked']
    assert np.allclose(list(sample_joint_plan(plan, 0).values()), r['start_joints_rad'])
    assert np.allclose(list(sample_joint_plan(plan, plan['duration_s']).values()), r['goal']['joints_rad'])


def test_model_joint_names_are_not_hardcoded(tmp_path):
    r = request(); xml = Path(r['model']).read_text()
    for role, old in r['arm']['joints'].items():
        new = 'different_robot_'+old
        xml = xml.replace('name="'+old+'"', 'name="'+new+'"')
        r['arm']['joints'][role] = new
    target = tmp_path/'different.xml'; target.write_text(xml); r['model'] = str(target)
    plan, report = plan_arm(r, ROOT)
    assert report['geometry_candidate_passed']
    assert all(name.startswith('different_robot_') for name in plan['joint_names'])


@pytest.mark.parametrize('required_fraction,expected', [(.5, True), (2., False)])
def test_lowering_request_checks_measured_motion(required_fraction, expected):
    r = request(); r['intent'] = 'retreat'
    r['start_joints_rad'], r['goal']['joints_rad'] = r['goal']['joints_rad'], r['start_joints_rad']
    arm = ArmKinematics(mujoco.MjModel.from_xml_path(r['model']), r['arm'])
    before = arm.forward(r['start_joints_rad'])[0]
    after = arm.forward(r['goal']['joints_rad'])[0]
    distance = np.linalg.norm(before-after); axis = (before-after)/distance
    r['lowered_pose'] = dict(maximum_height_m=float(after@axis+.01),
                            minimum_drop_m=float(required_fraction*distance), upward_axis=axis.tolist())
    _, report = plan_arm(r, ROOT)
    assert report['checks']['lowered_pose'] == expected
    assert report['geometry_candidate_passed'] == expected


def test_isolated_flip_does_not_move_shoulder_or_elbow():
    r = request(); r['intent'] = 'palm_flip'
    start = np.array(r['start_joints_rad']); start[4] = -.7
    r['start_joints_rad'] = start.tolist()
    arm = ArmKinematics(mujoco.MjModel.from_xml_path(r['model']), r['arm'])
    goal = start.copy(); goal[4] = .7
    r['goal'] = dict(quaternion_wxyz=Rotation.from_matrix(arm.forward(goal)[1]).as_quat(scalar_first=True).tolist())
    plan, report = plan_arm(r, ROOT); q = np.array(plan['joint_positions_rad'])
    assert report['geometry_candidate_passed']
    assert np.all(q[:, [0, 1, 2, 3, 5, 6]] == start[[0, 1, 2, 3, 5, 6]])


def test_unreachable_pose_is_rejected_without_releasing_frozen_joints():
    r = request(); r['goal'] = dict(position_world_m=[5, 0, 1], quaternion_wxyz=[1, 0, 0, 0])
    r['posture_reference_rad'] = r['start_joints_rad']; r['active_joint_roles'] = ['wrist_roll']
    plan, report = plan_arm(r, ROOT)
    assert not report['checks']['task_frame']
    assert not report['geometry_candidate_passed']
    assert np.all(np.array(plan['joint_positions_rad'])[:, :4] == r['start_joints_rad'][:4])


def test_elbow_stretch_is_rejected_even_if_endpoint_angles_are_valid():
    r = request(); r['start_joints_rad'][3] = .8; r['goal']['joints_rad'][3] = -.8
    _, report = plan_arm(r, ROOT)
    assert not report['checks']['elbow_bend']
    assert not report['geometry_candidate_passed']


def test_obstacle_inside_hand_path_is_not_a_success(tmp_path):
    r = request(); model = mujoco.MjModel.from_xml_path(r['model']); arm = ArmKinematics(model, r['arm'])
    point = arm.forward(np.array(r['start_joints_rad']))[0]
    xml = Path(r['model']).read_text().replace('pos="2 0 1"', 'pos="'+' '.join(map(str, point))+'"')
    path = tmp_path/'blocked.xml'; path.write_text(xml); r['model'] = str(path)
    _, report = plan_arm(r, ROOT)
    assert report['contacts']
    assert not report['checks']['no_sampled_static_contacts']


def test_full_hand_subtree_checks_an_unused_finger(tmp_path):
    r = request()
    xml = Path(r['model']).read_text().replace(
        '<geom name="hand" type="sphere" size=".03"/>',
        '<geom name="hand" type="sphere" size=".03"/>'
        '<body name="unused_digit" pos=".15 0 0"><geom name="unused_tip" size=".02"/></body>')
    path = tmp_path/'finger.xml'; path.write_text(xml); r['model'] = str(path)
    model = mujoco.MjModel.from_xml_path(str(path)); arm = ArmKinematics(model, r['arm'])
    arm.forward(np.array(r['start_joints_rad']))
    point = arm.data.xpos[model.body('unused_digit').id]
    path.write_text(xml.replace('pos="2 0 1"', 'pos="'+' '.join(map(str, point))+'"'))
    r['collision_screen']['moving_subtrees'] = ['palm']
    _, report = plan_arm(r, ROOT)
    assert not report['geometry_candidate_passed']
    assert any('unused_tip' in contact['geoms'] for contact in report['contacts'])
    assert not report['geometry_candidate_passed']


def test_schema_rejects_wrong_roles_and_unsupported_loaded_transport():
    r = request(); r['intent'] = 'carry_loaded_object'
    with pytest.raises(ValueError, match='free reach'):
        plan_arm(r, ROOT)
    r = request(); r['arm']['joints']['wrist_roll'] = r['arm']['joints']['elbow']
    with pytest.raises(ValueError, match='different joint'):
        plan_arm(r, ROOT)


def test_distance_screen_cannot_be_bypassed_by_collision_masks(tmp_path):
    r = request(); arm = ArmKinematics(mujoco.MjModel.from_xml_path(r['model']), r['arm'])
    point = arm.forward(np.array(r['start_joints_rad']))[0]
    xml = Path(r['model']).read_text().replace('name="obstacle"', 'name="obstacle" contype="2" conaffinity="2"')
    xml = xml.replace('pos="2 0 1"', 'pos="'+' '.join(map(str, point))+'"')
    path = tmp_path/'masked.xml'; path.write_text(xml); r['model'] = str(path)
    _, report = plan_arm(r, ROOT)
    assert not report['geometry_candidate_passed'] and report['contacts']


def test_finger_targets_are_sampled_and_retimed_with_arm(tmp_path):
    r = request(); xml = Path(r['model']).read_text().replace(
        '</worldbody>', '<body name="finger" pos="3 0 1"><joint name="finger_joint"/>'
        '<geom type="sphere" size=".01"/></body></worldbody>')
    path = tmp_path/'finger.xml'; path.write_text(xml); r['model'] = str(path)
    base, _ = plan_arm(r, ROOT)
    r['finger_preshape'] = {'finger_joint': [-2, 2]}
    plan, report = plan_arm(r, ROOT)
    assert report['geometry_candidate_passed'] and plan['duration_s'] > base['duration_s']
    assert sample_joint_plan(plan, 0)['finger_joint'] == -2
    assert sample_joint_plan(plan, plan['duration_s'])['finger_joint'] == 2


def test_scene_snapshot_and_unnamed_collision_body_selector(tmp_path):
    r = request(); xml = Path(r['model']).read_text().replace('name="hand" ', '')
    path = tmp_path/'unnamed.xml'; path.write_text(xml); r['model'] = str(path)
    r['collision_screen']['moving_geoms'] = ['upper', 'lower']
    r['collision_screen']['moving_bodies'] = ['palm']
    model = mujoco.MjModel.from_xml_path(str(path)); data = mujoco.MjData(model)
    r['scene_state'] = dict(qpos=data.qpos.tolist(), mocap_pos=[], mocap_quat=[])
    _, report = plan_arm(r, ROOT)
    assert report['geometry_candidate_passed']
    assert len(report['screened_geom_ids']['moving']) == 3


def test_invalid_posture_constraints_fail_before_acceptance():
    r = request(); r['posture_limits']['minimum_elbow_bend_deg'] = float('nan')
    with pytest.raises(ValueError, match='posture limits'):
        plan_arm(r, ROOT)


def test_reachable_cartesian_goal_keeps_selected_joint_group():
    r = request(); arm = ArmKinematics(mujoco.MjModel.from_xml_path(r['model']), r['arm'])
    target = np.array(r['start_joints_rad']); target[0] -= .1
    position, rotation = arm.forward(target)
    r['goal'] = dict(position_world_m=position.tolist(), quaternion_wxyz=Rotation.from_matrix(rotation).as_quat(scalar_first=True).tolist())
    r['posture_reference_rad'] = target.tolist(); r['active_joint_roles'] = ['shoulder_pitch']
    plan, report = plan_arm(r, ROOT)
    assert report['geometry_candidate_passed']
    assert np.all(np.array(plan['joint_positions_rad'])[:, 1:] == np.array(r['start_joints_rad'])[1:])


def test_wrist_bend_limit_does_not_ban_axial_roll():
    r = request(); r['posture_limits']['maximum_wrist_bend_deg'] = 5
    _, report = plan_arm(r, ROOT)
    assert not report['checks']['wrist_bend']
    r['goal']['joints_rad'][5:] = [0, 0]
    _, report = plan_arm(r, ROOT)
    assert report['checks']['wrist_bend'] and report['geometry_candidate_passed']


def test_retreat_retracts_elbow_earlier_than_forward_reach():
    r = request(); forward, _ = plan_arm(r, ROOT)
    r['intent'] = 'retreat'
    r['start_joints_rad'], r['goal']['joints_rad'] = r['goal']['joints_rad'], r['start_joints_rad']
    reverse, _ = plan_arm(r, ROOT)
    assert np.allclose(reverse['joint_positions_rad'], np.array(forward['joint_positions_rad'])[::-1])
