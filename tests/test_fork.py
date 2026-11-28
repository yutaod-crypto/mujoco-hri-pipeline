import xml.etree.ElementTree as E
import numpy as np
import mujoco
from hri_benchmark.fork import add_fork,contact_regions,task_observation
from hri_benchmark.observations import observe,metadata


def model():
    root=E.fromstring('<mujoco><worldbody/></mujoco>')
    add_fork(root,rests=False)
    for name in ('right_thumb_tip','human_wrist.L','human_finger1-3.L','human_finger2-3.L','human_forearm.L'):
        b=E.SubElement(root.find('worldbody'),'body',name=name,pos='1 0 1',mocap='true')
        E.SubElement(b,'geom',name=name+'_geom',type='sphere',size='.01')
    m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    return m,d


def contact(m,other,x):
    return dict(geom_ids=[m.geom('fork_neck').id,m.geom(other+'_geom').id],wrench_contact_frame=[1,0,0,0,0,0],position_world=[.38+x,-.2,.874])


def test_real_free_fork_regions_and_oracle():
    m,d=model();o=observe(m,d)
    assert m.neq==0 and m.joint('fork_free').type==mujoco.mjtJoint.mjJNT_FREE
    assert abs(m.body_mass[m.body('fork').id]-.04)<1e-12
    assert o['task']['object_names']==['fork'] and o['bodies']['fork']['category']=='object'
    assert all(g['category']=='object' for g in metadata(m)['geoms'] if g['body']=='fork')
    p=o['task']['grasp_region_positions_world']
    assert p['tine_tip'][0]<p['robot_grasp'][0]<p['human_handle'][0]
    # Reference-controller availability is not an episode-success flag.
    assert o['task']['full_workflow_implemented']


def test_contact_on_tines_or_wrong_hand_cannot_authorize_support():
    m,d=model();o=observe(m,d);o['bodies']['human_wrist.L']['position']=[.8,-.2,.874]
    o['contacts']=[contact(m,'right_thumb_tip',.005),contact(m,'human_finger1-3.L',.09),contact(m,'human_finger2-3.L',.095)]
    f=contact_regions(m,o)
    assert f['robot_neck_contacts_only'] and f['human_handle_contacts_only'] and f['human_opposing_fingers'] and f['handle_points_to_receiver']
    o['contacts'].append(contact(m,'human_finger2-3.L',-.04))
    f=contact_regions(m,o);assert f['forbidden_fork_human_contact'] and not f['human_handle_contacts_only']
    o['contacts']=[contact(m,'human_forearm.L',.09)]
    assert contact_regions(m,o)['forbidden_fork_human_contact']


def test_palm_support_alone_and_handle_blockage_do_not_qualify():
    m,d=model();o=observe(m,d)
    o['contacts']=[contact(m,'human_wrist.L',.09),contact(m,'right_thumb_tip',.09)]
    f=contact_regions(m,o)
    assert not f['human_opposing_fingers'] and not f['robot_neck_contacts_only']
    o['bodies']['human_wrist.L']['position']=[0,-.2,.874]
    assert not contact_regions(m,o)['handle_points_to_receiver']


def test_fork_rest_reset_settles_without_attachments():
    root=E.fromstring('<mujoco><option timestep=".001"/><worldbody/></mujoco>');add_fork(root)
    m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    assert all(c.dist>=-1e-9 for c in d.contact)
    for _ in range(500):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    assert abs(d.xpos[m.body('fork').id,2]-.874)<.001
    assert np.linalg.norm(d.qvel)<.001
    assert m.neq==0


def test_human_proximity_uses_fork_handle_not_neck_origin():
    from types import SimpleNamespace
    from hri_benchmark.rendezvous import ContactTransferEvidence
    m,d=model();o=observe(m,d)
    o['bodies']['human_wrist.L']['position']=[.60,-.2,.874]
    o['bodies']['right_hand_C_MC']=dict(o['bodies']['human_wrist.L'])
    o['contacts']=[contact(m,'human_finger1-3.L',.09),contact(m,'human_finger2-3.L',.095)]
    for c in o['contacts']:c['force_world']=[0,0,-.2]
    hand=SimpleNamespace(model=m,qa=[0],preset=lambda name:np.array([o['qpos'][0]]))
    evidence=ContactTransferEvidence(o,hand,'fork')
    facts=evidence.measure(o)
    assert facts['human_supports']
    assert abs(facts['human_grasp_center_distance_m']-.125)<1e-9
    o['bodies']['human_wrist.L']['position']=[.9,-.2,.874]
    assert not evidence.measure(o)['human_supports']
