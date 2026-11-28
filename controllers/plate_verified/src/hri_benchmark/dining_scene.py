"""H1-03 dining scene and bounded seated MakeHuman actor.

Free physical task tableware; only declared incidental dining props may be attached.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as E
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .scene import ROOT, sub, numbers
from .human import HumanRig
from .human_arm import AnatomicalArm

BASE = ROOT/'demonstrations/fork_handover_20261126_124556_563045/scene.xml'
TABLE_Z = .76
OBJECTS = {
    'returned_cup': dict(kind='cup', position=[.265,-.28,TABLE_Z+.001], radius=.032, height=.085, mass=.080, color=[.04,.38,.51,1], returned=True),
    'returned_plate': dict(kind='plate', position=[.45,-.28,TABLE_Z+.001], radius=.095, height=.029, mass=.100, color=[.10,.24,.53,1], returned=True),
    'later_plate': dict(kind='plate', position=[.66,-.035,TABLE_Z+.001], radius=.085, height=.027, mass=.085, color=[.45,.19,.46,1], returned=False),
    'active_plate': dict(kind='plate', position=[.75,.50,TABLE_Z+.001], radius=.105, height=.029, mass=.120, color=[.80,.42,.07,1], returned=False),
    'active_plate_guest2': dict(kind='plate', position=[.57,.30,TABLE_Z+.001], radius=.095, height=.029, mass=.10, color=[.73,.50,.16,1], returned=False),
    'active_cup_guest2': dict(kind='cup', position=[.45,.72,TABLE_Z+.001], radius=.033, height=.09, mass=.09, color=[.73,.50,.16,1], returned=False),
    'active_cup': dict(kind='cup', position=[.83,.12,TABLE_Z+.001], radius=.033, height=.09, mass=.090, color=[.74,.36,.06,1], returned=False),
}


def smooth(u):
    u=np.clip(u,0,1)
    return u**3*(10-15*u+6*u*u)


class DiningHuman(HumanRig):
    """Seated legs; all arm motion expressed in calibrated anatomical coordinates."""
    def __init__(self,origin=(1.37,.40,-.43),phenotype='male',prefix='human_',yaw=0.,phase_offset=0.):
        outfit='male_casualsuit01' if phenotype=='male' else 'female_casualsuit01'
        hair='short01' if phenotype=='male' else 'bob01'
        garments=[f'clothes/{outfit}/{outfit}.mhclo','clothes/shoes04/shoes04.mhclo',f'hair/{hair}/{hair}.mhclo','eyes/low-poly/low-poly.mhclo']
        super().__init__(origin=origin,height=1.70,collision='mesh',fingers=True,twist_bones=True,appearance='blue',phenotype=phenotype,prefix=prefix,garments=garments,body_yaw=yaw)
        self.arms={side:AnatomicalArm(self,side) for side in ('L','R')}
        from .dining_utensils import grip_definition
        self.grip=grip_definition(phenotype)
        self.q={side:np.deg2rad([10,12,0,95,0,0,0]) for side in self.arms}
        R=Rotation.from_euler('z',yaw).as_matrix()
        self.q['L']=self.fit_wrist(self.origin+R@np.array([-.26,-.215,1.32]),'L')
        self.q['R']=self.fit_wrist(self.origin+R@np.array([-.25,.205,1.33]),'R')
        self.motion_start=0.;self.motion_duration=1.;self.before=self.q['L'].copy();self.target=self.before.copy();self.events=[]
        self.phase_offset=phase_offset
        motion=json.loads((ROOT/'configs/dining_grips'/f'{phenotype}_motion.json').read_text())
        rest,plate,mouth=np.asarray(motion['keys'])
        self.q['R']=rest
        self.dining_times=np.array([0.,1.,3.2,5.8,6.6,9.6,12.])
        self.dining_keys=np.array([rest,rest,plate,mouth,mouth,rest,rest])

    def fit_wrist(self, position, side='L', seed=None, palm_down=True):
        arm=self.arms[side];seed=self.q[side] if seed is None else seed
        def residual(q):
            p,r=arm.forward(q)
            return np.r_[100*(p-position), 4*(r@arm.palm-[0,0,-1]) if palm_down else [], .04*(q-seed)]
        fit=least_squares(residual,np.clip(seed,arm.low+1e-6,arm.high-1e-6),bounds=(arm.low,arm.high),max_nfev=160)
        p,r=arm.forward(fit.x)
        if np.linalg.norm(p-position)>.004:raise ValueError(f'Unreachable seated wrist {position}: {p}')
        return fit.x

    def coordinates(self,t):
        q=self.before+smooth((t-self.motion_start)/self.motion_duration)*(self.target-self.before)
        phase=max(0.,t+self.phase_offset)%self.dining_times[-1]
        i=min(int(np.searchsorted(self.dining_times,phase,side='right')-1),len(self.dining_times)-2)
        u=smooth((phase-self.dining_times[i])/(self.dining_times[i+1]-self.dining_times[i]))
        right=(1-u)*self.dining_keys[i]+u*self.dining_keys[i+1]
        return dict(L=q,R=right)

    def activity(self,t):
        phase=max(0.,t+self.phase_offset)%12
        return 'rest' if phase<1 or phase>=9.6 else 'reach_toward_plate' if phase<3.2 else 'hand_toward_mouth' if phase<6.6 else 'lower_hand'

    def move(self,position,t,duration=2.):
        start=self.coordinates(t)['L'];target=self.fit_wrist(np.asarray(position),seed=start)
        # Quintic peak rate and acceleration bounds, no endpoint discontinuity.
        self.before=start;self.target=target;self.motion_start=float(t)
        self.motion_duration=max(duration,1.875*np.max(abs(target-start))/1.,np.sqrt(5.78*np.max(abs(target-start))/5.))
        self.events.append(dict(time=float(t),position=list(position),duration=self.motion_duration,arm_target=target.tolist()))

    def pose(self,t):
        coordinates=self.coordinates(t)
        nod=.025*np.sin(2*np.pi*(t+self.phase_offset)/6.);look=.045*np.sin(2*np.pi*(t+self.phase_offset)/12.)
        finger_q=getattr(self,'finger_q',self.grip['parameters'])
        key=tuple(np.r_[coordinates['L'],coordinates['R'],nod,look,finger_q])
        if getattr(self,'_pose_key',None)==key:return self._pose_value
        angles={'head':[0,nod,look]}
        for side in ('L','R'):
            angles.update({'upperleg01.'+side:[0,np.pi/2,0], 'lowerleg01.'+side:[0,-np.pi/2,0]})
            angles.update(self.arms[side].angles(coordinates[side]))
            for finger in range(1,6):
                for segment in range(1,4):angles[f'finger{finger}-{segment}.{side}']=[0,0,0]
        from .dining_utensils import finger_angles
        if getattr(self,'_finger_key',None)!=tuple(finger_q):
            self._finger_key=tuple(finger_q);self._finger_angles=finger_angles(self,finger_q)
        angles.update(self._finger_angles)
        local=Rotation.from_euler('xyz',np.asarray([angles.get(n,[0,0,0]) for n in self.names])).as_matrix()
        pos={};rot={}
        for i,n in enumerate(self.names):
            parent=self.parent[n];pr=rot[parent] if parent else np.eye(3)
            pos[n]=pos[parent]+pr@(self.head[n]-self.head[parent]) if parent else self.head[n].copy()
            rot[n]=pr@local[i]
        if self.body_yaw:
            yaw=Rotation.from_euler('z',self.body_yaw).as_matrix()
            pos={n:self.origin+yaw@(v-self.origin) for n,v in pos.items()};rot={n:yaw@r for n,r in rot.items()}
        self._pose_key=key;self._pose_value=(pos,rot)
        return self._pose_value

    def apply(self,m,d,t):
        pos,rot=self.pose(t)
        if not hasattr(self,'_mocap_ids'):
            self._mocap_ids=[]
            for n in self.names:
                bid=m.body(self.prefix+n).id;idx=int(m.body_mocapid[bid])
                if idx<0:
                    idx=int(m.body(self.prefix+n+'_target').mocapid[0]);j=m.body_jntadr[bid];qa=m.jnt_qposadr[j]
                    d.qpos[qa:qa+3]=pos[n];d.qpos[qa+3:qa+7]=Rotation.from_matrix(rot[n]).as_quat(scalar_first=True)
                self._mocap_ids.append(idx)
            self._mocap_ids=np.asarray(self._mocap_ids)
        d.mocap_pos[self._mocap_ids]=np.asarray([pos[n] for n in self.names])
        d.mocap_quat[self._mocap_ids]=Rotation.from_matrix(np.asarray([rot[n] for n in self.names])).as_quat(scalar_first=True)
        return pos,rot


class DiningHumans:
    """Two independently phased diners; the task's returning guest remains primary."""
    def __init__(self,utensil_mode='attached_context'):
        from .dining_utensils import validate_prop_mode
        validate_prop_mode(utensil_mode,'incidental_human_prop',False)
        self.utensil_mode=utensil_mode
        self.actors=[DiningHuman(),DiningHuman(origin=(-.05,.40,-.43),phenotype='female',prefix='human_guest2_',yaw=np.pi,phase_offset=-2.0)]
    def __getattr__(self,name):return getattr(self.actors[0],name)
    def add_to_scene(self,root):
        from .dining_utensils import add_utensil
        for i,actor in enumerate(self.actors):
            actor.add_to_scene(root)
            from .dynamic_dining_hands import add_dynamic_hands
            if self.utensil_mode=='free_contact':add_dynamic_hands(root,actor)
            add_utensil(root,actor,f'utensil_guest{i+1}',mode=self.utensil_mode)
        return self
    def apply(self,m,d,t):
        result=None
        for actor in self.actors:
            value=actor.apply(m,d,t)
            if result is None:result=value
        return result
    def current_actors(self,t):
        return [dict(id='guest_'+str(i+1),phenotype=a.phenotype,prefix=a.prefix,body_yaw=a.body_yaw,activity=a.activity(t),wrist_bodies={s:a.prefix+'wrist.'+s for s in ('L','R')},clothing=[g['name'] for g in a.garment_meshes],control_model=('kinematic body with servo-tracked dynamic right hand' if self.utensil_mode=='free_contact' else 'kinematic actor with attached incidental prop')) for i,a in enumerate(self.actors)]


def camera(world,name,position,target,fovy=48):
    old=world.find(f"camera[@name='{name}']")
    if old is not None:world.remove(old)
    z=np.asarray(position)-target;z=z/np.linalg.norm(z);x=np.cross([0,0,1],z);x=x/np.linalg.norm(x);y=np.cross(z,x)
    sub(world,'camera',name=name,pos=numbers(position),xyaxes=numbers(np.r_[x,y]),fovy=str(fovy))


def tableware(root,name,spec):
    """Convex annular sectors preserve the open interior and raised plate rim."""
    world=root.find('worldbody');asset=root.find('asset')
    b=sub(world,'body',name='dish_'+name,pos=numbers(spec['position']))
    sub(b,'freejoint',name='dish_'+name+'_free')
    radius=spec['radius'];height=spec['height'];thickness=.003
    if spec['kind']=='cup': profile=[(radius-.004,0),(radius,0),(radius,height),(radius-.003,height)]
    else: profile=[(.055,.004),(radius,.026),(radius,height),(.054,.007)]
    n=24
    for i in range(n):
        a0=2*np.pi*i/n;a1=2*np.pi*(i+1)/n
        vertices=[[r*np.cos(a),r*np.sin(a),z] for a in (a0,a1) for r,z in profile]
        mesh=f'dish_{name}_sector_{i}'
        sub(asset,'mesh',name=mesh,vertex=numbers(np.array(vertices).ravel()))
        sub(b,'geom',name=mesh,type='mesh',mesh=mesh,rgba=numbers(spec['color']),mass=str(spec['mass']*.65/n),friction='.6 .005 .0001',condim='4')
    sub(b,'geom',name='dish_'+name+'_base',type='cylinder',pos=f'0 0 {thickness/2}',size=f'{radius-.004 if spec["kind"]=="cup" else .056} {thickness/2}',mass=str(spec['mass']*.35),rgba=numbers(spec['color']),friction='.6 .005 .0001',condim='4')
    if spec['kind']=='plate':
        sub(b,'geom',name='dish_'+name+'_centre_color',type='cylinder',pos='0 0 .0031',size='.053 .0001',mass='0',rgba='.87 .86 .78 1',contype='0',conaffinity='0')
    return b


def build_scene(output,utensil_mode='attached_context',*,humans=None,object_specs=None):
    tree=E.parse(BASE);root=tree.getroot();root.set('model','H1-03 selective table clearing')
    world=root.find('worldbody');asset=root.find('asset')
    pelvis=world.find("body[@name='pelvis']");base=np.fromstring(pelvis.get('pos'),sep=' ');base[:2]+=[.02,-.12];pelvis.set('pos',numbers(base))
    for item in list(world):
        if item.tag=='body' and item.get('name')=='pelvis':continue
        if item.tag=='geom' and item.get('name')=='floor':continue
        if item.tag in ('light','camera'):continue
        world.remove(item)
    for parent in (asset,root.find('deformable')):
        if parent is not None:
            for item in list(parent):
                if item.get('name','').startswith('human_'):parent.remove(item)
    human=humans if humans is not None else DiningHumans(utensil_mode);human.add_to_scene(root)
    def box(name,pos,size,color,physical=True):
        return sub(world,'geom',name='fixture_'+name,type='box',pos=numbers(pos),size=numbers(size),rgba=color,contype='1' if physical else '0',conaffinity='3' if physical else '0')
    box('dining_top',[.66,-.055,.742],[.46,.435,.018],'.72 .61 .46 1')
    for x in (.25,1.07):
        for y in (-.435,.325):box(f'table_leg_{x}_{y}',[x,y,.36],[.025,.025,.36],'.16 .17 .17 1')
    box('return_mat',[.425,-.14,.7604],[.21,.29,.0004],'.60 .73 .71 1',False)
    box('diner_mat',[.84,.14,.7604],[.18,.20,.0004],'.40 .30 .21 1',False)
    # Adjacent cart, reachable without assuming an unimplemented walking skill.
    box('cart_top',[.28,-.61,.742],[.25,.20,.018],'.42 .46 .46 1')
    box('cart_lower',[.28,-.61,.28],[.25,.20,.012],'.32 .36 .36 1')
    for x in (.05,.51):
        for y in (-.79,-.43):
            box(f'cart_post_{x}_{y}',[x,y,.43],[.012,.012,.35],'.22 .25 .25 1')
            sub(world,'geom',name=f'fixture_cart_wheel_{x}_{y}',type='cylinder',pos=numbers([x,y,.08]),quat='.7071 .7071 0 0',size='.055 .018',rgba='.06 .06 .06 1')
    box('cup_landing',[.15,-.53,.7603],[.065,.07,.0003],'.08 .38 .44 1',False)
    box('plate_landing',[.36,-.53,.7603],[.105,.12,.0003],'.16 .25 .44 1',False)
    box('chair_seat',[1.20,.105,.43],[.20,.20,.025],'.27 .19 .13 1')
    box('chair_back',[1.39,.105,.76],[.025,.21,.31],'.27 .19 .13 1')
    for x in (1.04,1.36):
        for y in (-.055,.265):box(f'chair_leg_{x}_{y}',[x,y,.22],[.022,.022,.22],'.22 .17 .12 1')
    box('wall_back',[1.9,0,1.35],[.035,2,1.35],'.78 .78 .72 1')
    box('wall_side',[0,1.4,1.35],[2,.035,1.35],'.64 .71 .71 1')
    box('window_frame',[1.855,-.60,1.55],[.015,.50,.48],'.27 .22 .17 1',False)
    box('window_glass',[1.83,-.60,1.55],[.01,.46,.44],'.61 .78 .85 1',False)
    for y in (-.6,):box('window_mullion',[1.81,y,1.55],[.012,.012,.45],'.28 .23 .18 1',False)
    # Modest dining context, outside the manipulation area.
    box('napkin',[.93,.38,.764],[.07,.04,.004],'.89 .83 .68 1',False)
    for guest,(x,y) in enumerate(((.75,.50),(.57,.30))):
        for i in range(5):
            sub(world,'geom',name=f'fixture_food_{guest}_{i}',type='ellipsoid',pos=numbers([x+.022*np.cos(i*1.4),y+.022*np.sin(i*1.4),.773]),size='.012 .010 .005',rgba='.45 .59 .15 1',contype='0',conaffinity='0')
    for name,spec in (OBJECTS if object_specs is None else object_specs).items():tableware(root,name,spec)
    camera(world,'front',[1.72,-1.75,1.70],np.array([.59,.28,.85]),48)
    camera(world,'diners',[.68,-1.45,1.48],np.array([.65,.40,.96]),55)
    camera(world,'hand_closeup',[.60,-1.25,1.49],np.array([.43,-.23,.79]),48)
    camera(world,'top',[.51,-.18,2.2],np.array([.50,-.18,.76]),48)
    option=root.find('option');option.set('timestep','.001');option.set('cone','elliptic');option.set('impratio','100')
    root.find('visual/global').set('offwidth','1280');root.find('visual/global').set('offheight','720')
    from .dining_appearance import apply_reference
    apply_reference(root)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);tree.write(output)
    return human
