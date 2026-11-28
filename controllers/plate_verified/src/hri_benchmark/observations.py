"""Planning oracle and calibrated camera export. No future actor script leaks."""
import json
from pathlib import Path
import numpy as np
import mujoco

SCHEMA='hri.oracle.v1'

def category(name):
    if name.startswith('human_'):return 'human'
    if name.startswith('package_') or name=='fork' or name.startswith(('fork_','dish_','utensil_')):return 'object'
    if name.startswith(('fixture_','food_','jar_','plate_','caster_')) or name=='floor':return 'fixture'
    return 'robot'

def mocap_driven(m, body):
    """True for a mocap body and its rigid descendants, excluding jointed children."""
    while body:
        if m.body_mocapid[body] >= 0:return True
        if m.body_jntnum[body]:return False
        body=int(m.body_parentid[body])
    return False


def metadata(m):
    joints=[]
    for j in range(m.njnt):
        joints.append(dict(id=j,name=m.joint(j).name,type=int(m.jnt_type[j]),qpos_address=int(m.jnt_qposadr[j]),qvel_address=int(m.jnt_dofadr[j]),limited=bool(m.jnt_limited[j]),range=m.jnt_range[j].tolist(),axis_local=m.jnt_axis[j].tolist()))
    actuators=[dict(id=i,name=m.actuator(i).name,joint_id=int(m.actuator_trnid[i,0]),control_range=m.actuator_ctrlrange[i].tolist(),force_limited=bool(m.actuator_forcelimited[i]),force_range=m.actuator_forcerange[i].tolist()) for i in range(m.nu)]
    geoms=[]
    for i in range(m.ngeom):
        name=m.geom(i).name or f'geom_{i}';body=int(m.geom_bodyid[i]);bodyname=m.body(body).name or 'world'
        geoms.append(dict(id=i,name=name,body=bodyname,type=int(m.geom_type[i]),category=category(bodyname if body else name),size=m.geom_size[i].tolist(),local_position=m.geom_pos[i].tolist(),local_quaternion_wxyz=m.geom_quat[i].tolist(),mesh_id=int(m.geom_dataid[i]) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH else None,collision_enabled=bool(m.geom_contype[i] or m.geom_conaffinity[i]),contype=int(m.geom_contype[i]),conaffinity=int(m.geom_conaffinity[i]),friction=m.geom_friction[i].tolist(),visual_group=int(m.geom_group[i])))
    return dict(schema=SCHEMA,units=dict(length='m',time='s',angle='rad',force='N',torque='Nm'),world_axes='MuJoCo right-handed Z-up',quaternion_order='wxyz',timestep=float(m.opt.timestep),control_dt=.02,joints=joints,actuators=actuators,geoms=geoms,bodies=[dict(id=i,name=m.body(i).name,parent_id=int(m.body_parentid[i]),mass_kg=float(m.body_mass[i]),inertia_diagonal=m.body_inertia[i].tolist(),kinematic=mocap_driven(m,i)) for i in range(m.nbody)],skins=[dict(id=i,name=m.skin(i).name,category='human',collision_geometry='named human_*_collision mesh hulls or legacy capsules; inspect geom types') for i in range(m.nskin)],sites=[dict(id=i,name=m.site(i).name,body_id=int(m.site_bodyid[i]),category='diagnostic_frame_marker') for i in range(m.nsite)],cameras=[dict(id=i,name=m.camera(i).name,parent_body=m.body(int(m.cam_bodyid[i])).name or 'world',position_parent=m.cam_pos[i].tolist(),quaternion_parent_wxyz=m.cam_quat[i].tolist(),vertical_fov_deg=float(m.cam_fovy[i]),role='robot_sensor' if m.camera(i).name in ('robot_head','left_wrist','right_wrist') else 'external_diagnostic') for i in range(m.ncam)],fidelity=dict(robot_base='anchored',robot_gravity_compensation=True,human='kinematic articulated skinned actor',hand='physical actuators and contacts; no weld',oracle='perfect current simulator state; future human schedule excluded'))

def observe(m,d,previous=None):
    bodies={}
    for i in range(1,m.nbody):
        name=m.body(i).name;velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,i,velocity,0)
        # Kinematic mocap velocities are reconstructed from observed transforms.
        if mocap_driven(m,i) and previous and d.time>previous['time']:
            from scipy.spatial.transform import Rotation
            prev=previous['bodies'][name];dt=d.time-previous['time']
            velocity[3:]=(d.xpos[i]-prev['position'])/dt
            velocity[:3]=(Rotation.from_quat(d.xquat[i],scalar_first=True)*Rotation.from_quat(prev['quaternion_wxyz'],scalar_first=True).inv()).as_rotvec()/dt
        bodies[name]=dict(position=d.xpos[i].tolist(),quaternion_wxyz=d.xquat[i].tolist(),linear_velocity_world=velocity[3:].tolist(),angular_velocity_world=velocity[:3].tolist(),category=category(name))
    contacts=[]
    for ci,c in enumerate(d.contact):
        wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench)
        contacts.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],position_world=c.pos.tolist(),distance_m=float(c.dist),contact_frame_world=c.frame.reshape(3,3).tolist(),wrench_contact_frame=wrench.tolist(),force_world=(c.frame.reshape(3,3).T@wrench[:3]).tolist()))
    sites={m.site(i).name:dict(position=d.site_xpos[i].tolist(),rotation_world=d.site_xmat[i].reshape(3,3).tolist()) for i in range(m.nsite)}
    from .fork import task_observation
    task=task_observation(m,d) if 'fork' in bodies else dict(id='DEV-R2H-001',instruction='Archived package positioning diagnostic; no physical transfer.',object_names=['package_0','package_1'],full_workflow_implemented=False)
    return dict(schema=SCHEMA,time=float(d.time),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),actuator_control=d.ctrl.tolist(),actuator_force=d.actuator_force.tolist(),generalized_actuator_force=d.qfrc_actuator.tolist(),generalized_bias_force=d.qfrc_bias.tolist(),bodies=bodies,sites=sites,contacts=contacts,geometry_world=dict(position=d.geom_xpos.tolist(),rotation=d.geom_xmat.reshape(-1,3,3).tolist()),camera_poses={m.camera(i).name:dict(position_world=d.cam_xpos[i].tolist(),rotation_camera_gl_to_world=d.cam_xmat[i].reshape(3,3).tolist()) for i in range(m.ncam)},task=task)

def cameras(m,d,out,width=640,height=480,names=('robot_head','left_wrist','right_wrist'),pointcloud=True,renderer=None):
    """RGB, optical-axis depth metres, native MuJoCo segmentation and calibration.
    Skin pixels have mjOBJ_SKIN IDs, not geom IDs; metadata contains both maps.
    A supplied renderer must use this model, resolution and zero offscreen MSAA.
    """
    from PIL import Image
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Disable MSAA for exact integer ID colours (edge blending corrupts IDs).
    old_samples=int(m.vis.quality.offsamples);m.vis.quality.offsamples=0
    r=renderer if renderer is not None else mujoco.Renderer(m,width=width,height=height);option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[4]=0
    records={}
    try:
        for name in names:
            cid=m.camera(name).id;r.update_scene(d,camera=name,scene_option=option)
            rgb=r.render().copy();Image.fromarray(rgb).save(out/(name+'_rgb.png'))
            r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering();np.save(out/(name+'_depth_m.npy'),depth)
            # 3.9 skin/filtering may leave sparse segids beyond scene.ngeom.
            # Densify render IDs while retaining each geom's original objid/objtype.
            for gid,g in enumerate(r.scene.geoms[:r.scene.ngeom]):
                if g.segid>=0:g.segid=gid
            r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering();np.save(out/(name+'_segmentation.npy'),seg)
            f=.5*height/np.tan(np.deg2rad(m.cam_fovy[cid])/2);K=np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.]])
            glR=d.cam_xmat[cid].reshape(3,3);R=glR@np.diag([1,-1,-1]);T=np.eye(4);T[:3,:3]=R;T[:3,3]=d.cam_xpos[cid]
            records[name]=dict(parent_body=m.body(int(m.cam_bodyid[cid])).name or 'world',mount_position=m.cam_pos[cid].tolist(),mount_quaternion_wxyz=m.cam_quat[cid].tolist(),K=K.tolist(),T_world_from_camera_optical=T.tolist(),image_size=[width,height],depth_units='m',depth_definition='positive camera optical Z',pixel_coordinates='u right, v down; pixel centers',segmentation_channels=['MuJoCo object ID','MuJoCo object type'],time=float(d.time))
            if pointcloud:
                v,u=np.mgrid[0:height:4,0:width:4];z=depth[::4,::4];xyz=np.stack([(u-K[0,2])*z/f,(v-K[1,2])*z/f,z],-1);world=xyz@R.T+d.cam_xpos[cid]
                np.savez_compressed(out/(name+'_pointcloud.npz'),xyz_world=world.reshape(-1,3),rgb=rgb[::4,::4].reshape(-1,3),valid=(np.isfinite(z)&(z<10)).ravel())
    finally:
        if renderer is None:r.close()
        m.vis.quality.offsamples=old_samples
    (out/'calibration.json').write_text(json.dumps(records,indent=2));return records
