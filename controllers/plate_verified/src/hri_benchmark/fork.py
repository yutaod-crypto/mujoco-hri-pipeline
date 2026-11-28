"""Original metric fork geometry, explicit grasp zones and physical support rests.

Dimensions are local design choices, not a scan of a particular product.
Fork-local +X points from the neck toward the handle; tines point -X.
"""
from .scene import sub,numbers

FORK_SPEC = dict(length_m=.205,handle_width_m=.014,thickness_m=.003,mass_kg=.040,
    robot_grasp_zone_x_m=[-.005,.015],human_grasp_zone_x_m=[.055,.13],tine_zone_x_m=[-.065,-.020],
    orientation='local +X toward handle; local +Z normal to the fork plane',
    authored_geometry=True,object_attachment=False)


def add_fork(root, position=(.38,-.2,.874), quaternion=(1,0,0,0), rests=True):
    world=root.find('worldbody');body=sub(world,'body',name='fork',pos=numbers(position),quat=numbers(quaternion))
    sub(body,'freejoint',name='fork_free')
    pieces=[('neck',[.005,0,0],[.010,.006,.0015]),('handle',[.077,0,0],[.062,.007,.0015]),('head',[-.0125,0,0],[.0075,.014,.0015])]
    for i,y in enumerate([-.011,-.0037,.0037,.011]):pieces.append((f'tine_{i}',[-.0425,y,0],[.0225,.0015,.0015]))
    volumes=[8*s[0]*s[1]*s[2] for _,_,s in pieces];total=sum(volumes)
    for (name,pos,size),volume in zip(pieces,volumes):
        sub(body,'geom',name='fork_'+name,type='box',pos=numbers(pos),size=numbers(size),mass=.04*volume/total,
            rgba='.16 .20 .25 1',friction='.8 .005 .0001',condim='3')
    # Visible blue band on the receiving zone, without changing collision or mass.
    sub(body,'geom',name='fork_handle_marker',type='box',pos='.10 0 .00165',size='.018 .0071 .00015',rgba='.025 .15 .9 1',contype='0',conaffinity='0',mass='0')
    for name,pos,size,color in [('robot_grasp',[.005,0,0],[.01,.009,.004],'.9 .5 0 .25'),('human_handle',[.095,0,0],[.04,.009,.004],'0 .5 1 .25')]:
        sub(body,'site',name='fork_'+name,type='box',pos=numbers(pos),size=numbers(size),rgba=color,group='4')
    sub(body,'site',name='fork_tine_tip',pos='-.065 0 0',size='.002',rgba='1 0 0 1',group='4')
    if rests:
        # Two separate utensil rests leave the neck underside accessible to a pinch.
        # These are gravity supports, not attachments. Table top is .849 m.
        for i,x in enumerate([-.015,.115]):
            z=(position[2]-.0015+.849)/2
            sub(world,'geom',name=f'fixture_fork_rest_{i}',type='box',pos=numbers([position[0]+x,position[1],z]),size=numbers([.004,.020,(position[2]-.0015-.849)/2]),rgba='.10 .33 .36 1',friction='.8 .005 .0001')
    return body


def task_observation(model, data):
    """Public current geometry and task intent, without private actor schedules."""
    import numpy as np
    body=model.body('fork').id;R=data.xmat[body].reshape(3,3)
    positions={n:data.site_xpos[model.site('fork_'+n).id].tolist() for n in ('robot_grasp','human_handle','tine_tip')}
    return dict(id='DEV-FORK-R2H-001',instruction='Pick up the fork by its neck; offer the handle to the human with tines pointing away; release after measured human handle grip and support, then retreat.',
        object_names=['fork'],object_cues={'fork':{'color':'dark steel','handle_mark':'blue band'}},fork_spec=FORK_SPEC,
        grasp_region_positions_world=positions,handle_direction_world=R[:,0].tolist(),
        required_phases=['observe','neck_pinch','lift_and_retain','present_handle','human_handle_grip','shared_support','robot_release','human_retention','robot_retreat'],
        full_workflow_implemented=True)


def contact_regions(model, obs):
    """Region/orientation evidence only; does not establish pickup or force closure.

    All active contacts are checked; a wrong-region contact invalidates a grasp.
    The 2 mm coordinate tolerance and 30 degree approach cone are local design
    choices. Human support forces and temporal persistence are checked separately.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    body=model.body('fork').id;fork=obs['bodies']['fork']
    origin=np.array(fork['position']);R=Rotation.from_quat(fork['quaternion_wxyz'],scalar_first=True).as_matrix()
    receiver=np.array(obs['bodies']['human_wrist.L']['position']);direction=receiver-origin
    cosine=float(np.dot(R[:,0],direction)/max(np.linalg.norm(direction),1e-12))
    robot=[];human=[];human_fingers=set();bad_human=False
    for contact in obs['contacts']:
        ids=[int(model.geom_bodyid[g]) for g in contact['geom_ids']]
        if body not in ids or contact['wrench_contact_frame'][0]<=0:continue
        other=model.body(ids[1-ids.index(body)]).name
        p=R.T@(np.array(contact['position_world'])-origin)
        def in_region(key):
            lo,hi=FORK_SPEC[key]
            return bool(lo-.002<=p[0]<=hi+.002 and abs(p[1])<=.009 and abs(p[2])<=.0035)
        if other.startswith('right_'):
            robot.append(in_region('robot_grasp_zone_x_m'))
        if other.startswith('human_'):
            receiving=other=='human_wrist.L' or (other.startswith('human_finger') and other.endswith('.L'))
            valid=receiving and in_region('human_grasp_zone_x_m');human.append(valid);bad_human|=not valid
            if valid and other.startswith('human_finger'):human_fingers.add(other.split('-')[0])
    return dict(robot_neck_contacts_only=bool(robot and all(robot)),human_handle_contacts_only=bool(human and all(human)),
        human_opposing_fingers=bool('human_finger1' in human_fingers and len(human_fingers)>=2),
        forbidden_fork_human_contact=bool(bad_human),handle_points_to_receiver=bool(cosine>=np.cos(np.deg2rad(30.))),
        handle_receiver_alignment_cosine=cosine)
