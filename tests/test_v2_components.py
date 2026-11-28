import xml.etree.ElementTree as E
import numpy as np
import mujoco
from hri_benchmark.human import HumanRig
from hri_benchmark.human_profiles import PROFILES,ACTIONS,specification,HumanActionClock
from hri_benchmark.contact_metrics import HumanContactMeter


def test_mesh_collision_has_individual_finger_surfaces():
    root=E.fromstring('<mujoco><asset/><worldbody/></mujoco>')
    human=HumanRig(**specification());human.add_to_scene(root)
    model=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'))
    geoms=[g for g in range(model.ngeom) if model.geom(g).name.startswith('human_')]
    assert len(geoms)==54
    assert all(model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH for g in geoms)
    assert model.geom('human_finger2-3.L_collision').id>=0
    assert model.nmocap==54


def test_actions_hold_and_withdraw_at_distinct_times():
    poses={}
    for action in ACTIONS:
        h=HumanRig(**specification(action=action));clock=HumanActionClock(action)
        poses[action]=[h.pose(clock.sample(t)[0])[0]['wrist.L'] for t in (0,3,8,11)]
    np.testing.assert_allclose(poses['reach_hold'][1],poses['reach_hold'][3])
    assert np.linalg.norm(poses['reach_withdraw'][2]-poses['reach_hold'][2])>.05
    assert np.linalg.norm(poses['delayed_reach_hold'][1]-poses['reach_hold'][1])>.01
    assert np.linalg.norm(poses['withdraw_reenter'][2]-poses['withdraw_reenter'][3])>.05


def test_body_profiles_change_source_mesh_geometry():
    a=HumanRig(**specification('adult_155_slim'));b=HumanRig(**specification('adult_185_medium'))
    assert len(PROFILES)==6
    assert not np.allclose(a.vertices,b.vertices)
    assert b.height-a.height>.29


def test_measured_impulse_matches_integrated_force_and_direction():
    # Sphere impacts a human surface along +X; force on that surface is +X.
    model=mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".001" gravity="0 0 0"/><worldbody>
    <body name="human_forearm" mocap="true"><geom type="box" size=".02 .1 .1"/></body>
    <body name="package_probe" pos="-.10 0 0"><freejoint/><geom type="sphere" size=".02" mass=".06"/></body>
    </worldbody></mujoco>''')
    data=mujoco.MjData(model);data.qvel[0]=1.;meter=HumanContactMeter(model);force=[];direction=[]
    for _ in range(200):
        t=data.time;mujoco.mj_step(model,data);sample=meter.update(data,.001,t)
        force.append(sample['total_normal_force_n'])
        direction.extend(c['force_on_human_world_n'][0] for c in sample['contacts'])
    assert max(force)>0 and all(x>0 for x in direction)
    assert abs(meter.summary()['total_normal_impulse_ns']-sum(force)*.001)<1e-10
    assert 0<meter.summary()['active_duration_s']<=.2
