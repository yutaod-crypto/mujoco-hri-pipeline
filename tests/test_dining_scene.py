import json
import mujoco
import numpy as np
import pytest
from hri_benchmark.dining_scene import build_scene,OBJECTS
from hri_benchmark.dining_env import DiningEnv
from hri_benchmark.scene import ROOT


@pytest.fixture(scope='module')
def dining(tmp_path_factory):
    xml=tmp_path_factory.mktemp('h103')/'scene.xml'
    human=build_scene(xml,utensil_mode="free_contact")
    return DiningEnv(xml,human=human,ready_reset=False)


def test_h103_free_tableware_and_robot_sensors(dining):
    m=dining.model
    definition=json.loads((ROOT/'tasks/h1_03_table_clearing.json').read_text())
    for name,spec in OBJECTS.items():
        b=m.body('dish_'+name).id;j=m.joint('dish_'+name+'_free').id
        assert m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE
        assert m.body_mass[b]==pytest.approx(spec['mass'])
        assert definition['objects'][name]['mass_kg']==pytest.approx(spec['mass'])
        assert not any(int(x)==b for x in m.eq_obj1id)
        assert not any(int(x)==b for x in m.eq_obj2id)
        assert b not in set(m.jnt_bodyid[m.actuator_trnid[:,0]])
    sensor_names={'robot_head','left_wrist','right_wrist'}
    sensors=[c for c in dining.schema['cameras'] if c['role']=='robot_sensor']
    assert {c['name'] for c in sensors}==sensor_names
    assert all(c['parent_body']!='world' for c in sensors)
    assert definition['full_workflow_implemented'] is False
    assert definition['review']['successful_episode'] is None


def test_dining_oracle_names_current_regions_and_no_future_actor_state(dining):
    m,d=dining.model,dining.data;dining.previous=None
    before=dining.observe()
    assert before['task']['id']=='H1-03'
    assert before['task']['objects']['returned_cup']['currently_in_return_region']
    assert not before['task']['objects']['later_plate']['currently_in_return_region']
    assert before['task']['objects']['active_plate']['protected_while_in_use']
    assert all(before['bodies']['dish_'+n]['category']=='object' for n in OBJECTS)
    assert all(g['category']=='object' for g in dining.schema['geoms'] if g['body'].startswith('dish_'))
    qpos=d.qpos.copy();address=m.joint('dish_later_plate_free').qposadr[0]
    # Stage a separate oracle fixture; this is not a controller object-pose update.
    try:
        d.qpos[address:address+3]=[.50,-.28,.761];mujoco.mj_forward(m,d);dining.previous=None
        dining.human.events.append({'private_future_probe':'DO_NOT_EXPOSE'})
        after=dining.observe()
        assert after['task']['objects']['later_plate']['currently_in_return_region']
        assert 'DO_NOT_EXPOSE' not in json.dumps(after)
    finally:
        dining.human.events.pop();d.qpos[:]=qpos;mujoco.mj_forward(m,d);dining.previous=None


def test_photo_manifest_matches_scene_dimensions(dining):
    reference=json.loads((ROOT/'configs/scenes/h1_03_reference.json').read_text())
    assert reference['source']['kind']=='user_image'
    assert reference['source']['provided_in_conversation']
    assert not reference['fidelity']['metric_reconstruction']
    m,d=dining.model,dining.data;g=m.geom('fixture_dining_top').id;mid=m.geom_dataid[g]
    start=m.mesh_vertadr[mid];vertices=m.mesh_vert[start:start+m.mesh_vertnum[mid]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
    dim=reference['estimated_dimensions_m']
    assert np.max(vertices[:,2])==pytest.approx(dim['table_height'],abs=1e-5)
    assert np.ptp(vertices[:,0])==pytest.approx(dim['table_width'],abs=1e-5)
    assert np.ptp(vertices[:,1])==pytest.approx(dim['table_length'],abs=1e-5)


def test_two_distinct_clothed_actors_and_free_utensils(dining):
    m=dining.model;actors=dining.human.actors
    assert [a.phenotype for a in actors]==['male','female']
    assert np.linalg.norm(actors[0].source_vertices_raw-actors[1].source_vertices_raw)>1
    for i,a in enumerate(actors):
        assert len(a.garment_meshes)==4
        for garment in a.garment_meshes:
            assert np.isfinite(garment['vertices']).all()
            assert np.all(garment['weights']>=0)
            assert np.allclose(garment['weights'].sum(axis=1),1)
            assert m.skin(a.prefix+garment['name']).id>=0
        name=f'utensil_guest{i+1}';bid=m.body(name).id
        assert m.joint(name+'_free').type==mujoco.mjtJoint.mjJNT_FREE
        assert bid not in m.eq_obj1id and bid not in m.eq_obj2id
        assert m.body_mass[bid]==pytest.approx(.04)
        physical=[g for g in range(m.ngeom) if m.geom_bodyid[g]==bid and m.geom_contype[g]]
        assert all(np.allclose(m.geom_friction[g],[.8,.005,.0001]) for g in physical)
        assert m.opt.noslip_iterations==0
        # Dynamic hand surfaces carry real velocity, driven separately from utensils.
        wrist=m.body(a.prefix+'wrist.R').id
        assert m.body_mocapid[wrist]<0
        assert m.body(a.prefix+'wrist.R_target').mocapid[0]>=0
        assert m.equality(a.prefix+'wrist.R_tracking').obj2id[0]==wrist
    obs=dining.observe()
    assert len(obs['actors'])==2
    assert all(obs['bodies'][f'utensil_guest{i+1}']['category']=='object' for i in range(2))
    assert {s['actor_id'] for s in dining.schema['skins']}=={'guest_1','guest_2'}


def test_dining_motion_starts_at_rest_and_stays_bounded(dining):
    for a in dining.human.actors:
        samples=np.array([[a.coordinates(t)[s] for s in ('L','R')] for t in np.linspace(0,14,701)])
        for j,s in enumerate(('L','R')):
            assert np.all(samples[:,j]>=a.arms[s].low-1e-8)
            assert np.all(samples[:,j]<=a.arms[s].high+1e-8)
        assert np.max(abs(np.diff(samples,axis=0)/.02))<=1.5
        assert np.max(abs(np.diff(samples,n=2,axis=0)/.02**2))<=12
        assert np.allclose(samples[0],samples[1])
    assert not np.allclose(dining.human.actors[0].coordinates(5)['R'],dining.human.actors[1].coordinates(5)['R'])


def test_incidental_attachment_preserves_task_physics_and_oracle(tmp_path):
    from hri_benchmark.dining_utensils import validate_prop_mode
    for role,relevant in [('task_object',True),('incidental_human_prop',True),('robot_prop',False)]:
        with pytest.raises(ValueError):validate_prop_mode('attached_context',role,relevant)
    xml=tmp_path/'attached.xml';human=build_scene(xml)
    env=DiningEnv(xml,human=human,ready_reset=False,audit=True);m,d=env.model,env.data
    assert env.utensil_mode=='attached_context'
    assert all(m.joint('dish_'+n+'_free').type==mujoco.mjtJoint.mjJNT_FREE for n in OBJECTS)
    for i,a in enumerate(human.actors):
        b=m.body(f'utensil_guest{i+1}').id
        assert m.body_parentid[b]==m.body(a.prefix+'wrist.R').id
        assert m.body_jntnum[b]==0
        physical=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b and not m.geom(g).name.endswith('_marker')]
        assert len(physical)==7 and all(m.geom_contype[g] for g in physical)
        assert env.schema['bodies'][b]['kinematic']
    # Geometric oracle fixture: advance the script without changing task-object qpos.
    qpos=d.qpos.copy();human.apply(m,d,2.);d.time=2.;mujoco.mj_forward(m,d)
    before=env.observe();human.apply(m,d,2.02);d.time=2.02;mujoco.mj_forward(m,d)
    after=env.observe()
    assert np.array_equal(qpos,d.qpos)
    for i,a in enumerate(human.actors):
        name=f'utensil_guest{i+1}';b=m.body(name).id;w=m.body(a.prefix+'wrist.R').id
        assert np.allclose(d.xpos[b],d.xpos[w]+d.xmat[w].reshape(3,3)@a.grip['fork_position'])
        expected=(np.array(after['bodies'][name]['position'])-before['bodies'][name]['position'])/.02
        assert np.allclose(after['bodies'][name]['linear_velocity_world'],expected)
        assert after['task']['dining_utensils'][name]['grasp_retention_evaluated'] is False
        attachment=after['task']['dining_utensils'][name]['attachment']
        assert attachment['enabled'] and attachment['parent_body']==a.prefix+'wrist.R'
        assert np.allclose(attachment['position_parent_m'],a.grip['fork_position'])
    assert np.linalg.norm(after['bodies']['utensil_guest1']['linear_velocity_world'])>.001
    assert after['task']['cart']['observed_supported_bodies']==[]
    assert after['task']['cart']['collection_workflow_implemented'] is False

    # A separate collision probe verifies that attaching the prop did not disable
    # contact with a dynamic task object. This is never a recorded task episode.
    probe=mujoco.MjData(m);probe.qpos[:]=d.qpos;probe.mocap_pos[:]=d.mocap_pos;probe.mocap_quat[:]=d.mocap_quat
    qa=m.joint('dish_returned_cup_free').qposadr[0]
    probe.qpos[qa:qa+3]=d.geom_xpos[m.geom('utensil_guest1_handle').id]-[0,0,.0015]
    mujoco.mj_forward(m,probe)
    contacts=[]
    for i,c in enumerate(probe.contact):
        bodies={m.body(int(m.geom_bodyid[g])).name for g in (c.geom1,c.geom2)}
        if bodies=={'utensil_guest1','dish_returned_cup'}:
            force=np.zeros(6);mujoco.mj_contactForce(m,probe,i,force);contacts.append(force[0])
    assert contacts and max(contacts)>0
