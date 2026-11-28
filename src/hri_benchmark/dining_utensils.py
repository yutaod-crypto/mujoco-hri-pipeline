"""Dining forks: declared incidental attachments or optional physical contact grasps."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .scene import ROOT, numbers
from .fork import add_fork


def grip_definition(phenotype):
    path=ROOT/'configs/dining_grips'/f'{phenotype}.json'
    if path.exists():return json.loads(path.read_text())
    spec=json.loads((ROOT/'configs/fork_receiver_anatomical.json').read_text());fit=spec['fit']
    mirror=np.diag([1.,-1.,1.]);wr=np.array(fit['wrist_rotation'])
    return dict(parameters=fit['finger_parameters'][:9],fork_rotation=(mirror@wr.T@mirror).tolist(),fork_position=(mirror@wr.T@(np.array(fit['fork_origin'])-fit['wrist_position'])).tolist(),status='unfitted')


def finger_angles(h,parameters):
    # Axial vectors change sign under reflection; retarget to the morphed right hand.
    palm=h.arms['R'].palm
    axes={}
    for f in range(1,6):
        for j in range(1,4):
            n=f'finger{f}-{j}.R';v=h.tail[n]-h.head[n];axis=np.cross(v,palm);axes[n]=axis/np.linalg.norm(axis)
    mirror=np.diag([1.,-1.,1.]);x=np.asarray(parameters)
    a={'finger1-1.R':Rotation.from_matrix(mirror@Rotation.from_euler('xyz',x[:3]).as_matrix()@mirror).as_euler('xyz')}
    for n,u in [('finger1-2.R',x[3]),('finger1-3.R',x[4]),('finger2-1.R',x[5]),('finger2-2.R',x[7]),('finger2-3.R',x[8])]:a[n]=Rotation.from_rotvec(axes[n]*u).as_euler('xyz')
    a['finger2-1.R']=(Rotation.from_rotvec(-palm*x[6])*Rotation.from_euler('xyz',a['finger2-1.R'])).as_euler('xyz')
    for f in range(3,6):
        for j,u in enumerate([.7,.9,.65],1):a[f'finger{f}-{j}.R']=Rotation.from_rotvec(axes[f'finger{f}-{j}.R']*u).as_euler('xyz')
    if len(x)>=13:
        for j,u in enumerate(x[9:12],1):a[f'finger3-{j}.R']=Rotation.from_rotvec(axes[f'finger3-{j}.R']*u).as_euler('xyz')
        a['finger3-1.R']=(Rotation.from_rotvec(-palm*x[12])*Rotation.from_euler('xyz',a['finger3-1.R'])).as_euler('xyz')
    return a


UTENSIL_MODES = ('attached_context', 'free_contact')


def validate_prop_mode(mode, role, task_success_relevant):
    if mode not in UTENSIL_MODES:
        raise ValueError(f'Unknown utensil mode: {mode}')
    if mode == 'attached_context' and (role != 'incidental_human_prop' or task_success_relevant):
        raise ValueError('Attachments are allowed only for incidental human props outside manipulation success criteria')


def add_utensil(root,h,name,mode='attached_context',role='incidental_human_prop',task_success_relevant=False):
    validate_prop_mode(mode,role,task_success_relevant)
    pos,rot=h.pose(0);r=rot['wrist.R'];grip=h.grip
    for g in root.find('worldbody').iter('geom'):
        if g.get('name','').startswith(h.prefix+'finger'):
            g.set('solref','.007 1');g.set('solimp','.95 .99 .001')
    body=add_fork(root,pos['wrist.R']+r@np.array(grip['fork_position']),Rotation.from_matrix(r@np.array(grip['fork_rotation'])).as_quat(scalar_first=True),rests=False)
    for item in body.iter():
        if 'name' in item.attrib:item.set('name',item.get('name').replace('fork',name,1))
        if item.tag=='geom' and item.get('mass')!='0':
            item.set('rgba','.40 .44 .48 1');item.set('condim','4');item.set('solref','.007 1');item.set('solimp','.95 .99 .001')
    if mode == 'attached_context':
        # A fixed local transform, explicitly declared as animation assistance.
        # Physical task tableware never enters this helper.
        world=root.find('worldbody');world.remove(body)
        wrist=world.find(f".//body[@name='{h.prefix}wrist.R']")
        if wrist is None:raise ValueError('Missing receiving wrist for incidental prop')
        body.remove(body.find('freejoint'))
        body.set('pos',numbers(grip['fork_position']))
        body.set('quat',numbers(Rotation.from_matrix(grip['fork_rotation']).as_quat(scalar_first=True)))
        wrist.append(body)
    return body
