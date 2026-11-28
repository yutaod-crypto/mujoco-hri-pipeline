import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hri_benchmark.floating_base import (floating_variant, DoubleSupportController,
                                         robot_bodies, joint_friction_forces,
                                         measured_object_load)
from hri_benchmark.floating_reference import reanchor_suffix, bind_reference, require_reference
from hri_benchmark.floating_reference import reference_rate_check
from hri_benchmark.joint_roles import fit_pose_frame


def test_wrist_can_align_without_unnecessary_upper_arm_twist():
    def redundant_arm(q):
        return np.array([q[0],0,0]), Rotation.from_euler('z',q[2]+q[6]).as_matrix()
    args = (np.array([.2,0,0]), Rotation.from_euler('z',1.).as_matrix(),
            np.zeros(7), np.zeros(7), np.full(7,-2.), np.full(7,2.), redundant_arm)
    equal,_=fit_pose_frame(*args,active_indices=range(7))
    weights=[1,1,1,1,.067,.067,.067]
    wrist,report=fit_pose_frame(*args,active_indices=range(7),posture_weights=weights,continuity_weights=weights)
    assert report['kinematic_passed']
    assert abs(wrist[2]) < .01 < abs(equal[2])
    assert wrist[6] > .98
    frozen,_=fit_pose_frame(*args,active_indices=[0,6],posture_weights=weights)
    assert np.array_equal(frozen[1:6],np.zeros(5))
    with pytest.raises(ValueError,match='weights'):
        fit_pose_frame(*args,active_indices=range(7),posture_weights=[-1]*7)


def test_long_phase_does_not_hide_instant_motion_then_hold():
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
    t=np.linspace(0,1.5,151);q=np.full((len(t),m.nq),.3);q[0]=0
    abrupt=reference_rate_check(m,t,q,{0:3.})
    assert not abrupt['passed'] and abrupt['violations'][0]['peak_rate']==pytest.approx(30.)
    q[:,0]=.3*(10*(t/1.5)**3-15*(t/1.5)**4+6*(t/1.5)**5)
    assert reference_rate_check(m,t,q,{0:3.})['passed']
    with pytest.raises(ValueError,match='positive limits'):
        reference_rate_check(m,t,q,{m.nv:3.})


@pytest.fixture
def floating_g1(tmp_path):
    source=Path(__file__).resolve().parents[1]/'assets/vendor/g1/unitree_g1/g1.xml'
    tree=ET.parse(source);root=tree.getroot()
    root.find('compiler').set('meshdir',str(source.parent/'assets'))
    root.remove(root.find('keyframe'))
    pelvis=root.find("worldbody/body[@name='pelvis']")
    pelvis.remove(pelvis.find('freejoint'))
    for b in pelvis.iter('body'):b.set('gravcomp','1')
    ET.SubElement(root.find('worldbody'),'geom',name='floor',type='plane',size='0 0 .1')
    original=tmp_path/'anchored.xml';tree.write(original)
    old=mujoco.MjModel.from_xml_path(str(original))
    model=floating_variant(original,tmp_path/'relocated/float.xml')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return old,model,data


def test_variant_preserves_physical_properties_and_unactuated_root(floating_g1):
    old,m,d=floating_g1
    assert m.nv==old.nv+6 and m.nu==old.nu
    for key in ('body_mass','body_inertia','geom_friction','actuator_forcerange'):
        assert np.array_equal(getattr(old,key),getattr(m,key))
    assert not np.any(m.body_gravcomp[robot_bodies(m)])
    assert m.joint('robot_floating_base').id not in m.actuator_trnid[:,0]
    controller=DoubleSupportController(m,d)
    command,evidence=controller.command(d,d.qpos.copy())
    assert evidence['dynamics_residual']<1e-8
    assert np.all(command>=m.actuator_forcerange[:,0]-1e-8)
    assert np.all(command<=m.actuator_forcerange[:,1]+1e-8)
    loads=np.array(evidence['planned_contact_forces'])[:,2]
    weight=m.body_mass[robot_bodies(m)].sum()*abs(m.opt.gravity[2])
    assert loads.sum()==pytest.approx(weight,rel=.02)
    assert loads.min()>=-1e-8
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    d.xfrc_applied[m.body('pelvis').id,2]=10
    with pytest.raises(ValueError,match='support forces'):controller.command(d,d.qpos.copy())
    d.xfrc_applied[:]=0;m.body_gravcomp[m.body('pelvis').id]=1
    with pytest.raises(ValueError,match='gravity compensation'):DoubleSupportController(m,d)


def test_measured_joint_friction_does_not_include_contact_or_limits():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body pos="0 0 .09"><joint type="slide" axis="0 0 1" frictionloss=".3"/>
        <geom type="sphere" size=".1" mass="1"/>
      </body></worldbody></mujoco>''')
    d=mujoco.MjData(m);d.qvel[0]=-.1;mujoco.mj_forward(m,d)
    assert d.ncon>0
    selected=np.flatnonzero(d.efc_type==int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))
    assert len(selected)==1
    expected=np.array(d.efc_J).reshape(d.nefc,m.nv)[selected].T@d.efc_force[selected]
    actual=joint_friction_forces(m,d)
    assert np.allclose(actual,expected)
    assert np.max(abs(actual))<=.3+1e-8
    assert np.max(abs(d.qfrc_constraint-actual))>1.


def test_selected_bounded_effort_participates_in_floating_dynamics(floating_g1):
    _,m,d=floating_g1
    c=DoubleSupportController(m,d,compensate_joint_friction=True)
    aid=int(c.aids[-1]);command,evidence=c.command(d,d.qpos.copy(),actuator_efforts={aid:.1})
    assert command[aid]==pytest.approx(.1,abs=1e-7)
    assert evidence['dynamics_residual']<1e-8
    acceleration=np.zeros(m.nv)
    acceleration[m.jnt_dofadr[m.actuator_trnid[aid,0]]]=1e5
    other,_=c.command(d,d.qpos.copy(),reference_qacc=acceleration,
                      actuator_efforts={aid:.1})
    assert np.allclose(command,other,atol=1e-8)
    for invalid in ({-1:0.},{aid:float('nan')},{aid:1e10}):
        with pytest.raises(ValueError,match='motor effort'):
            c.command(d,d.qpos.copy(),actuator_efforts=invalid)


def test_payload_load_has_correct_sign_excludes_floor_and_is_read_only():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body name="robot" pos="0 0 .09"><freejoint/><geom size=".1" mass="1"/></body>
      <body name="payload" pos="0 0 .28"><freejoint/><geom size=".1" mass=".1"/></body>
      </worldbody></mujoco>''')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    before=d.qpos.copy();robot=m.body('robot').id;payload=m.body('payload').id
    force=measured_object_load(m,d,payload,[robot])
    assert force[2]<0 # The payload presses down on the robot, despite floor support.
    assert np.array_equal(force[6:],np.zeros(6))
    assert np.array_equal(d.qpos,before)
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    assert not np.any(measured_object_load(m,d,payload,[]))
    with pytest.raises(ValueError,match='disjoint'):
        measured_object_load(m,d,payload,[payload])


def test_local_repair_keeps_goal_matches_measured_state_and_rejoins():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/>
        <geom size=".1"/><body><joint name="hinge"/><geom pos=".2 0 0" size=".1"/></body>
        </body></worldbody></mujoco>''')
    t=np.linspace(3,5,2001);q=np.tile(m.qpos0,(len(t),1));q[:,7]=.2*(t-3)
    actual=q[0].copy();actual[0]+=.01;actual[7]+=.05
    actual[3:7]=Rotation.from_euler('z',.04).as_quat(scalar_first=True)
    velocity=np.zeros(m.nv);velocity[0]=.02;velocity[-1]=.1
    repaired=reanchor_suffix(m,t,q,actual,velocity,blend_s=.8)
    assert np.array_equal(repaired[0],actual)
    assert np.array_equal(repaired[t>=3.8],q[t>=3.8])
    measured=np.zeros(m.nv)
    mujoco.mj_differentiatePos(m,measured,t[1]-t[0],repaired[0],repaired[1])
    assert np.allclose(measured,velocity,atol=1e-4)
    assert np.allclose(np.linalg.norm(repaired[:,3:7],axis=1),1)
    with pytest.raises(ValueError,match='blend interval'):
        reanchor_suffix(m,t,q,actual,velocity,blend_s=3)


def test_reference_gate_rejects_stale_and_failed_proposals(tmp_path):
    (tmp_path/'scene.xml').write_text('scene')
    (tmp_path/'initial_standing.npz').write_bytes(b'reset')
    proposal=tmp_path/'reference.npz'
    np.savez(proposal,time=[0,1,2],qpos=np.zeros((3,2)))
    report=dict(geometry_passed=True,bindings=bind_reference(tmp_path,proposal))
    (tmp_path/'report.json').write_text(json.dumps(report))
    require_reference(tmp_path,proposal,2)
    with pytest.raises(ValueError,match='duration'):require_reference(tmp_path,proposal,3)
    (tmp_path/'scene.xml').write_text('modified')
    with pytest.raises(ValueError,match='stale'):require_reference(tmp_path,proposal,2)
def test_measured_descending_velocity_produces_upward_braking_acceleration():
    from hri_benchmark.floating_reference import reference_derivatives
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" axis="0 0 1"/><geom type="sphere" size=".02"/>
        </body></worldbody></mujoco>''')
    t=np.linspace(0,.2,21)
    # Known upward acceleration while initially descending toward an obstacle.
    q=(-.01*t+.1*t*t)[:,None]
    v,a=reference_derivatives(m,t,q,[-.01],[.03])
    np.testing.assert_allclose(v[:,0],-.01+.2*t,atol=1e-12)
    np.testing.assert_allclose(a[:,0],.2,atol=1e-12)
    assert a[0,0]>0
