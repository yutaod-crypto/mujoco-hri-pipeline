"""CC0 MakeHuman skin driven by a reproducible articulated, kinematic actor.
Visual skin uses source blend weights; optional per-bone convex skin meshes handle contacts.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .scene import ROOT, sub, numbers

class HumanRig:
    def __init__(self, origin=(1.02,.12,0), height=1.70, width_scale=1., appearance='teal', collision='capsule', fingers=False, action=None, twist_bones=False, body_yaw=0., phenotype='base', prefix='human_', garments=None):
        if collision not in ('capsule','mesh'):raise ValueError('Unknown human collision mode')
        self.phenotype=phenotype;self.prefix=prefix;self.garments=list(garments or [])
        self.collision=collision;self.fingers=fingers;self.action=action;self.appearance=appearance
        self.height=height;self.width_scale=width_scale;self.twist_bones=twist_bones;self.body_yaw=float(body_yaw)
        path=ROOT/'assets/vendor/makehuman/makehuman/data'
        vertices=[];faces=[];group=''
        for line in (path/'3dobjs/base.obj').read_text().splitlines():
            p=line.split()
            if not p:continue
            if p[0]=='v':vertices.append(list(map(float,p[1:4])))
            elif p[0]=='g':group=p[1]
            elif p[0]=='f' and group=='body':
                ids=[int(v.split('/')[0])-1 for v in p[1:]]
                faces.extend([[ids[0],ids[i],ids[i+1]] for i in range(1,len(ids)-1)])
        from .human_appearance import morph
        raw=morph(np.array(vertices),phenotype);self.source_vertices_raw=raw.copy();self.faces=np.array(faces);body_ids=np.unique(self.faces)
        self.source_floor_y=raw[body_ids,1].min()
        self.scale=height/np.ptp(raw[body_ids,1]); raw[:,1]-=raw[body_ids,1].min()
        R=np.array([[0,0,-1],[-1,0,0],[0,1,0.]])
        scaled=raw@R.T*self.scale;scaled[:,:2]*=width_scale
        self.vertices=scaled+origin
        spec=json.loads((path/'rigs/default.mhskel').read_text()); allbones=spec['bones']
        wanted=['root','spine05','spine04','spine03','spine02','spine01','neck01','head']
        wanted += [n+s for s in ('.L','.R') for n in ('clavicle','shoulder01','upperarm01','lowerarm01','wrist','upperleg01','lowerleg01','foot')]
        if twist_bones:wanted += [n+s for s in ('.L','.R') for n in ('upperarm02','lowerarm02')]
        if fingers:wanted += [n for n in allbones if n.startswith('finger')]
        self.names=[]
        def nearest(n):
            while n and n not in wanted:n=allbones[n]['parent']
            return n
        self.parent={n:nearest(allbones[n]['parent']) for n in wanted}
        def add(n):
            if self.parent[n] and self.parent[n] not in self.names:add(self.parent[n])
            if n not in self.names:self.names.append(n)
        for n in wanted:add(n)
        self.head={n:self.vertices[spec['joints'][allbones[n]['head']]].mean(0) for n in self.names}
        self.tail={n:self.vertices[spec['joints'][allbones[n]['tail']]].mean(0) for n in self.names}
        self.weights={n:{} for n in self.names}
        for name,weights in json.loads((path/'rigs/default_weights.mhw').read_text())['weights'].items():
            dst=nearest(name)
            for i,w in weights:self.weights[dst][i]=self.weights[dst].get(i,0)+w
        self.origin=np.array(origin);self.last_solution={};self.last_pos=None;self.last_time=None;self.velocity={}
        from .human_appearance import load_garment
        self.garment_meshes=[load_garment(self,name) for name in self.garments]
        self.hidden_body_vertices=set().union(*(g['deleted'] for g in self.garment_meshes)) if self.garment_meshes else set()
        self.rest_angles={'upperarm01.L':[.34,0,0], 'upperarm01.R':[-.34,0,0]}

    def fk(self, angles):
        pos={};rot={}
        for n in self.names:
            p=self.parent[n];parentR=rot[p] if p else np.eye(3)
            pos[n]=pos[p]+parentR@(self.head[n]-self.head[p]) if p else self.head[n].copy()
            rot[n]=parentR@Rotation.from_euler('xyz',angles.get(n,[0,0,0])).as_matrix()
        if self.body_yaw:
            yaw=Rotation.from_euler('z',self.body_yaw).as_matrix()
            pos={n:self.origin+yaw@(p-self.origin) for n,p in pos.items()}
            rot={n:yaw@r for n,r in rot.items()}
        return pos,rot

    def solve_arm(self, side, target, seed=None):
        upper='upperarm01.'+side;lower='lowerarm01.'+side;wrist='wrist.'+side
        # Two 3-axis joints retain the source rest-bone directions; anatomical
        # shoulder/elbow limits are conservative local simulation choices.
        base=dict(self.rest_angles)
        initial=np.array(seed if seed is not None else [-.4 if side=='R' else .4,-.3,0,0,-.9,0.])
        def fun(q):
            a=dict(base);a[upper]=q[:3];a[lower]=q[3:];p,r=self.fk(a)
            return np.r_[5*(p[wrist]-target),.025*(q-initial),.08*q[[3,5]]]
        sol=least_squares(fun,initial,bounds=([-1.6,-2,-1.8,-.25,-2.5,-.25],[1.6,1.3,1.8,.25,.2,.25]),max_nfev=60)
        return sol.x

    def add_to_scene(self, root):
        world=root.find('worldbody');deform=root.find('deformable')
        if deform is None:deform=sub(root,'deformable')
        # A skinned cover rather than a stack of disconnected rigid body meshes.
        fv=self.vertices[self.faces].mean(1)-self.origin
        parts={'skin':[], 'shirt':[], 'trousers':[], 'shoes':[]}
        # Bone-weight-based shirt coverage keeps the shoulder seam attached to
        # the body during reaching; colors are a fitted garment proxy, not cloth.
        torso_weights=np.zeros(len(self.vertices))
        for n in self.names:
            if n.startswith(('spine','clavicle','shoulder','upperarm')):
                for idx,weight in self.weights[n].items():torso_weights[idx]+=weight
        for i,center in enumerate(fv):
            if any(int(v) in self.hidden_body_vertices for v in self.faces[i]):continue
            x,y,z=center
            part='skin'
            if z<.13:part='shoes'
            elif z<.91:part='trousers'
            elif torso_weights[self.faces[i]].mean()>.48:part='shirt'
            parts[part].append(i)
        colors={'skin':'.57 .36 .25 1','shirt':{'teal':'.16 .29 .31 1','blue':'.12 .25 .55 1','ochre':'.56 .32 .10 1','violet':'.36 .18 .44 1'}[self.appearance],'trousers':'.08 .105 .13 1','shoes':'.045 .04 .035 1'}
        for label,face_ids in parts.items():
            if not face_ids:continue
            f=self.faces[face_ids];ids=np.unique(f);mapping={int(old):new for new,old in enumerate(ids)}
            newfaces=np.array([[mapping[int(i)] for i in tri] for tri in f])
            skin=sub(deform,'skin',name=self.prefix+label,vertex=numbers(self.vertices[ids].ravel()),face=' '.join(map(str,newfaces.ravel())),rgba=colors[label],group='1')
            covered=set()
            for n in self.names:
                weights=[(mapping[i],w) for i,w in self.weights[n].items() if i in mapping and w>0]
                if weights:
                    covered.update(i for i,w in weights)
                    sub(skin,'bone',body=self.prefix+n,bindpos=numbers(self.head[n]),bindquat='1 0 0 0',vertid=' '.join(str(i) for i,w in weights),vertweight=numbers([w for i,w in weights]))
            if len(covered)!=len(ids):raise ValueError('Missing skin weights')
        # Mesh pieces use source body vertices assigned by maximum skin weight.
        # Their convex hulls follow each bone; they are not exact deforming triangles.
        self.collision_pieces=[]
        if self.collision=='mesh':
            from scipy.spatial import ConvexHull
            body_ids=np.unique(self.faces);weights=np.zeros((len(self.names),len(self.vertices)))
            for j,n in enumerate(self.names):
                for i,w in self.weights[n].items():weights[j,i]=w
            dominant=weights.argmax(axis=0)
        for n in self.names:
            b=sub(world,'body',name=self.prefix+n,mocap='true',pos=numbers(self.head[n]))
            radius=None;end=self.tail[n]-self.head[n]
            if n.startswith('upperarm'):radius=.048;end=self.head['lowerarm01'+n[-2:]]-self.head[n]
            elif n.startswith('lowerarm'):radius=.036;end=self.head['wrist'+n[-2:]]-self.head[n]
            elif n.startswith('wrist'):radius=.035
            elif n.startswith('upperleg'):radius=.078;end=self.head['lowerleg01'+n[-2:]]-self.head[n]
            elif n.startswith('lowerleg'):radius=.055;end=self.head['foot'+n[-2:]]-self.head[n]
            elif n=='head':radius=.083
            elif n=='spine03':radius=.13;end=np.array([0,0,.25])
            if self.collision=='mesh':
                ids=body_ids[dominant[body_ids]==self.names.index(n)]
                points=self.vertices[ids]-self.head[n]
                for garment in self.garment_meshes:
                    if garment['collision_envelope']:
                        selected=garment['weights'].argmax(axis=1)==self.names.index(n)
                        points=np.r_[points,garment['vertices'][selected]-self.head[n]]
                if len(points)>=4 and np.linalg.matrix_rank(points-points.mean(0))==3:
                    hull=ConvexHull(points);vertices=points[hull.vertices]
                    name=self.prefix+n+'_surface'
                    sub(root.find('asset'),'mesh',name=name,vertex=numbers(vertices.ravel()))
                    sub(b,'geom',name=self.prefix+n+'_collision',type='mesh',mesh=name,group='4',rgba='.9 .3 .1 .3',contype='2',conaffinity='1',friction='.5 .005 .0001')
                    self.collision_pieces.append(dict(bone=n,source_vertices=len(ids),hull_vertices=len(vertices)))
            elif radius:
                sub(b,'geom',name=self.prefix+n+'_collision',type='capsule',fromto=numbers(np.r_[np.zeros(3),end]),size=str(radius),group='4',rgba='.9 .3 .1 .3',contype='2',conaffinity='1',friction='.5 .005 .0001')
        from .human_appearance import add_garments
        add_garments(root,self)
        # Eye whites and pupils anchored to the actual head, with source rig eye centres.
        # The coarse retained rig intentionally leaves facial expression fixed.
        return self

    def motion(self,t):
        # Minimum-jerk reach -> dwell -> withdraw -> rest; no random pose jumps.
        def s(u):u=np.clip(u,0,1);return u**3*(10-15*u+6*u*u)
        rest=np.array([.82,-.07,1.03]);active=np.array([.52,-.13,1.005])
        w=s(t/2.8)*(1-s((t-5.0)/2.8))
        return rest+(active-rest)*w

    def prepare_motion(self):
        self.rest_q=self.solve_arm('L',self.motion(0))
        self.reach_q=self.solve_arm('L',self.motion(4),self.rest_q)
        self.left_q=self.solve_arm('R',np.array([.84,.35,1.02]))

    def pose(self,t):
        if not hasattr(self,'rest_q'):self.prepare_motion()
        def s(u):u=np.clip(u,0,1);return u**3*(10-15*u+6*u*u)
        if self.action=='reach_hold':w=s(t/2.8)
        elif self.action=='delayed_reach_hold':w=s((t-1.5)/2.8)
        elif self.action=='reach_withdraw':w=s(t/2.8)*(1-s((t-5)/2.8))
        elif self.action=='withdraw_reenter':w=s(t/2.8)*(1-s((t-4.5)/2.0))+s((t-8)/2.8)
        else:w=s(t/2.8)*(1-s((t-5)/2.8))
        q=self.rest_q+(self.reach_q-self.rest_q)*w
        angles=dict(self.rest_angles)
        angles.update({'upperarm01.L':q[:3],'lowerarm01.L':q[3:],'upperarm01.R':self.left_q[:3],'lowerarm01.R':self.left_q[3:]})
        return self.fk(angles)

    def apply(self,m,d,t):
        pos,rot=self.pose(t)
        for n in self.names:
            idx=m.body(self.prefix+n).mocapid[0]
            d.mocap_pos[idx]=pos[n];d.mocap_quat[idx]=Rotation.from_matrix(rot[n]).as_quat(scalar_first=True)
        return pos,rot
