import xml.etree.ElementTree as E
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from hri_benchmark.dining_scene import tableware, OBJECTS
from hri_benchmark.dining_food import add_food, food_local_positions, FoodPresentation
from hri_benchmark.arm_posture import elbow_geometry, fitted_grasp_reference, grasp_pose, wrist_bounds


def test_food_tracks_relocated_rotated_plate_without_changing_mass():
    root=E.fromstring('<mujoco><asset/><worldbody/></mujoco>')
    spec=dict(OBJECTS['active_plate_guest2'],position=[.62,.34,.761])
    body=tableware(root,'active_plate_guest2',spec)
    before=mujoco.MjModel.from_xml_string(E.tostring(root).decode())
    add_food(body)
    model=mujoco.MjModel.from_xml_string(E.tostring(root).decode());data=mujoco.MjData(model)
    assert np.array_equal(model.body_mass,before.body_mass)
    assert np.array_equal(model.body_inertia,before.body_inertia)
    assert model.nq==before.nq and model.nv==before.nv
    position=np.array([.9,-.2,.85]);rotation=R.from_euler('xyz',[.12,-.08,1.2])
    data.qpos[:3]=position;data.qpos[3:7]=rotation.as_quat(scalar_first=True);mujoco.mj_forward(model,data)
    ids=[model.geom(f'dish_active_plate_guest2_food_{i}').id for i in range(5)]
    local=(data.geom_xpos[ids]-position)@rotation.as_matrix()
    assert np.allclose(local,food_local_positions(),atol=2e-7)
    assert np.allclose(local[:,:2].mean(0),0,atol=2e-7)
    assert np.max(np.linalg.norm(local[:,:2],axis=1))+.012<.053
    assert np.allclose(local[:,2]-.005,.0032)
    assert not np.any(model.geom_contype[ids]) and not np.any(model.geom_conaffinity[ids])
    assert not FoodPresentation(model).bindings


def legacy_food_model(contact=False):
    root=E.fromstring('<mujoco><worldbody><body name="dish_active_plate" pos=".62 .34 .761"><freejoint/><geom type="sphere" size=".05" mass=".1"/></body></worldbody></mujoco>')
    for i in range(5):E.SubElement(root.find('worldbody'),'geom',name=f'fixture_food_0_{i}',type='sphere',size='.005',pos=f'{i*.01} 0 .773',contype='1' if contact else '0',conaffinity='0')
    return mujoco.MjModel.from_xml_string(E.tostring(root).decode())


def test_legacy_render_correction_preserves_simulation_state_and_model():
    m=legacy_food_model();d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    qpos=d.qpos.copy();qvel=d.qvel.copy();mass=m.body_mass.copy();geompos=m.geom_pos.copy();forces=d.qfrc_constraint.copy();contact_count=d.ncon
    food=FoodPresentation(m);food.apply(d)
    assert np.array_equal(d.qpos,qpos) and np.array_equal(d.qvel,qvel)
    assert np.array_equal(m.body_mass,mass) and np.array_equal(m.geom_pos,geompos)
    assert np.array_equal(d.qfrc_constraint,forces) and d.ncon==contact_count
    ids=[b['geom_id'] for b in food.bindings]
    assert np.allclose(d.geom_xpos[ids].mean(0),[.62,.34,.7692])
    assert food.metadata()['mode']=='render_only'
    with pytest.raises(ValueError):FoodPresentation(legacy_food_model(contact=True))


def test_elbow_bend_is_geometric_and_swivel_degeneracy_is_explicit():
    points=np.array([[0,0,0],[1,0,0],[1,1,0]],float)
    a=elbow_geometry(*points);assert a['bend_rad']==pytest.approx(np.pi/2)
    rotation=R.from_euler('xyz',[.5,.2,-.3]).as_matrix()
    b=elbow_geometry(*(points@rotation.T+[.4,-1,.2]))
    assert b['bend_rad']==pytest.approx(a['bend_rad'])
    assert np.allclose(b['swivel_direction'],rotation@a['swivel_direction'])
    straight=elbow_geometry([0,0,0],[1,0,0],[2,0,0]);assert straight['swivel_direction'] is None
    with pytest.raises(ValueError):elbow_geometry([0,0,0],[0,0,0],[1,0,0])


def test_grasp_frame_round_trip_preserves_receiver_without_extra_mirror():
    fit=dict(bearing=192.,palm=[.71,-.1,.93],origin=[.48,-.12,.9],quaternion_wxyz=R.from_euler('xyz',[.4,-.2,1.8]).as_quat(scalar_first=True).tolist(),normals=[[.3,.4,.8],[-.1,.2,-.9]])
    ref=fitted_grasp_reference(fit);p,r=grasp_pose(ref,fit['origin'],fit['bearing'])
    assert np.allclose(p,fit['palm'])
    assert np.allclose(r,R.from_quat(fit['quaternion_wxyz'],scalar_first=True).as_matrix())
    z=R.from_euler('z',fit['bearing'],degrees=True).as_matrix()
    assert np.allclose(np.array(ref['normals'])@z.T,fit['normals'])
    lo,hi=wrist_bounds(np.full(7,-2.),np.full(7,2.))
    assert lo[4]==-2 and hi[4]==2
    assert np.allclose(hi[5:7],np.pi/4) and np.allclose(lo[5:7],-np.pi/4)
