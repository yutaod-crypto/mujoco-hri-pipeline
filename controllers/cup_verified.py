"""Candidate robot controller; evaluator and recorder remain independent."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .dining_scene import smooth
from .dining_env import DESTINATIONS

def action(env,c,t,case,effort):
    m,d=env.model,env.data;h=env.hand['right'];offset=np.asarray(case.get('object_offset',[0,0,0]))
    palm=np.asarray(c['palm'])+offset;opened=np.asarray(c.get('open_palm',c['palm']))+offset
    close=smooth((t-2.)/1.8);lift=.105*smooth((t-4.2)/1.8)
    pos=opened+[0,0,.10*(1-smooth((t-.2)/1.8))];pos=pos+(palm-opened)*close+[0,0,lift]
    rotation=Rotation.identity();orientation=c['quaternion_wxyz']
    release=0.;phase='settle' if t<.2 else 'approach' if t<2 else 'close' if t<4.2 else 'lift' if t<6 else 'hold'
    if case.get('place',False):
        dest=np.asarray(DESTINATIONS['cup' if case['kind']=='cup' else 'plates']);initial=env.initial_positions[env.target]
        delta=dest-initial;delta[2]=0
        pos+=delta*smooth((t-6.4)/2.8)
        pos[2]-=.105*smooth((t-9.2)/1.8)
        release=smooth((t-11.)/1.5)
        pos+=(opened-palm)*release
        pos[2]+=.12*smooth((t-12.5)/1.8)
        if case['kind']=='cup':
            rotation=Rotation.from_euler('z',-90*smooth((t-6.4)/2.8),degrees=True)
            relative=palm-initial+(opened-palm)*release;relative[2]=0
            pos+=rotation.apply(relative)-relative
            orientation=(rotation*Rotation.from_quat(c['quaternion_wxyz'],scalar_first=True)).as_quat(scalar_first=True).tolist()
        if t>=6.4:phase='transport' if t<9.2 else 'lower' if t<11 else 'release' if t<12.5 else 'retreat'
    blend=close*(1-release);q=np.asarray(c['open'])+(np.asarray(c['closed'])-c['open'])*blend
    for k,f in enumerate(('thumb','index','middle')):
        ids=h.finger_ids[f];g=m.geom('right_'+f+'_elastomer').id;point=d.geom_xpos[g].copy()
        contact=[ct.pos.copy() for ct in d.contact if env.object_id in m.geom_bodyid[[ct.geom1,ct.geom2]] and any(m.body(int(m.geom_bodyid[x])).name.startswith('right_'+f+'_') for x in (ct.geom1,ct.geom2))]
        if contact:point=np.mean(contact,axis=0)
        jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jac(m,d,jp,jr,point,int(m.geom_bodyid[g]))
        force=-rotation.apply(c['outward_normals'][k])*effort*blend
        q[ids]+=jp[:,m.jnt_dofadr[h.jids[ids]]].T@force/m.actuator_gainprm[h.aids[ids],0]
    return {'right':dict(position=pos.tolist(),quaternion_wxyz=orientation,hand=q.tolist(),contact_guard=False)},phase

