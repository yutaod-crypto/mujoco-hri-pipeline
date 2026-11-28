import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hri_benchmark.floating_base import floating_variant, DoubleSupportController, robot_bodies
from hri_benchmark.floating_reference import reanchor_suffix, bind_reference, require_reference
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
