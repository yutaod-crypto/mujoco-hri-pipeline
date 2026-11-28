"""Named W01 actions, firmware limits, smooth commands and contact feedback.
All quantities use radians, seconds and newtons. Simulation limits are not a
hardware safety certification; per-joint force caps are explicit design choices.
"""
import ast
import numpy as np
from .scene import ROOT

FINGERS=('thumb','index','middle','ring','pinky')
SUFFIXES=['thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP']
for finger in FINGERS[1:]:
    if finger=='pinky':SUFFIXES+=['pinky_CMC']
    SUFFIXES += [finger+'_'+j for j in ('MCP_FE','MCP_AA','PIP','DIP')]

def constants(path):
    result={}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.AnnAssign):
            try:result[node.target.id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    return result

class W01Controller:
    def __init__(self, model, side='right', vmax=1.0, amax=3.0, smooth=False):
        self.model=model;self.side=side
        self.names=[side+'_'+n for n in SUFFIXES]
        self.jids=np.array([model.joint(n).id for n in self.names]);self.qa=model.jnt_qposadr[self.jids]
        self.aids=np.array([model.actuator(n+'_ctrl').id for n in self.names])
        path=ROOT/'assets/vendor/sharpa/wave_01/W01_firmware_joint_limits'
        self.tables=constants(path/'firmware_lookup_tables.py');limits=constants(path/'joint_soft_limits.py')
        self.low=np.maximum(limits['HAND_SOFT_LIMIT_LOWER'],model.jnt_range[self.jids,0])
        self.high=np.minimum(limits['HAND_SOFT_LIMIT_UPPER'],model.jnt_range[self.jids,1])
        self.lookup=[(1,0,'THUMB_CMC'),(3,2,'THUMB_MCP'),(6,5,'INDEX_MCP'),(10,9,'MIDDLE_MCP'),(14,13,'RING_MCP'),(19,18,'PINKY_MCP')]
        self.smooth=smooth;self.vmax=vmax;self.amax=amax;self.command=None;self.velocity=np.zeros(22)
        self.finger_ids={f:np.array([i for i,n in enumerate(SUFFIXES) if n.startswith(f+'_')]) for f in FINGERS}
        # Geometry/body names are immutable for a compiled model. Cache their
        # membership so every servo tick need not inspect all scene body names.
        names=[model.body(int(b)).name or '' for b in model.geom_bodyid]
        self._hand_geoms=np.array([n.startswith(side+'_') for n in names])
        self._finger_geoms={f:np.array([n.startswith(side+'_'+f+'_') for n in names]) for f in FINGERS}

    def clip(self, target, measured=None):
        out=np.clip(np.asarray(target,dtype=float),self.low,self.high)
        if out.shape!=(22,) or not np.isfinite(out).all():raise ValueError('W01 needs 22 finite joint angles')
        # Intersect LUT bounds at BOTH current and proposed FE positions.
        for j,p,name in self.lookup:
            table=np.array(self.tables[name+'_SIDE_LOOKUP_TABLE'])
            for state in (out, measured if measured is not None else out):
                x=np.clip(np.rad2deg(state[p])+49,0,len(table)-1)
                lo=np.interp(x,np.arange(len(table)),table[:,0]);hi=np.interp(x,np.arange(len(table)),table[:,1])
                out[j]=np.clip(out[j],max(lo,self.low[j]),min(hi,self.high[j]))
        return out

    def preset(self,name):
        q=np.zeros(22)
        if name=='open':pass
        elif name=='opposed_sphere':
            q=np.array([1.681493,.246019,-.101782,.251690,.185604,.355939,.141694,.022752,.962732,.386752,-.140564,.023770,.995345,0,0,0,0,0,0,0,0,0])
        elif name=='precision_box':
            q=np.array([.315795,.181997,1.234,-.010319,.514557,.01783,.019149,.890393,.527082,.016321,-.015428,.949443,.55383,0,0,0,0,0,0,0,0,0])
        elif name=='relaxed':
            for f in FINGERS[1:]:
                for j,v in [('MCP_FE',.18),('PIP',.25),('DIP',.15)]:q[SUFFIXES.index(f+'_'+j)]=v
            q[0]=.25
        elif name in ('power','pregrasp','tripod','pinch'):
            q[:5]=[1.05,.05,.55,.05,.65]
            for f in FINGERS[1:]:
                active=name=='power' or f in (('index','middle') if name=='tripod' else ('index',))
                vals=(.85,1.15,.65) if active else (.15,.2,.1)
                if name=='pregrasp':vals=(.15,.25,.12)
                for j,v in zip(('MCP_FE','PIP','DIP'),vals):q[SUFFIXES.index(f+'_'+j)]=v
            if name=='pregrasp':q[:5]=[.35,.0,.1,0,.1]
            q[17]=.10 if name=='power' else .0
        else:raise ValueError('Unknown hand preset: '+name)
        return self.clip(q)

    def contacts(self,data,object_body=None):
        import mujoco
        force={f:0. for f in FINGERS};records=[]
        for ci,c in enumerate(data.contact):
            g1,g2=int(c.geom1),int(c.geom2)
            if not (self._hand_geoms[g1] or self._hand_geoms[g2]):continue
            b1=int(self.model.geom_bodyid[g1]);b2=int(self.model.geom_bodyid[g2])
            if object_body is not None and object_body not in (b1,b2):continue
            wrench=np.zeros(6);mujoco.mj_contactForce(self.model,data,ci,wrench)
            for f in FINGERS:
                membership=self._finger_geoms[f]
                if membership[g1] or membership[g2]:force[f]+=max(0,float(wrench[0]))
            records.append((ci,float(wrench[0])))
        return force,records

    def update(self,data,target,dt=.01,contact_guard=False,object_body=None,force_limit=5.,return_contacts=True):
        measured=data.qpos[self.qa]
        if self.command is None:self.command=measured.copy()
        target=self.preset(target) if isinstance(target,str) else np.asarray(target).copy()
        target=self.clip(target,measured)
        forces=self.contacts(data,object_body)[0] if contact_guard or return_contacts else None
        if contact_guard:
            # Freeze flexion at measured contact with a small compliant preload.
            for f,force in forces.items():
                if force>=force_limit:
                    for i in self.finger_ids[f]:
                        if SUFFIXES[i].endswith(('FE','PIP','DIP','IP')):target[i]=min(target[i],measured[i]+.025)
        error=target-self.command
        if self.smooth:
            acceleration=np.clip(64*error-16*self.velocity,-self.amax,self.amax)
            self.velocity=np.clip(self.velocity+acceleration*dt,-self.vmax,self.vmax)
        else:
            desired=np.sign(error)*np.minimum(self.vmax,np.sqrt(2*self.amax*np.abs(error)))
            self.velocity += np.clip(desired-self.velocity,-self.amax*dt,self.amax*dt)
        delta=self.velocity*dt
        hit=(delta*error>=0)&(np.abs(delta)>np.abs(error));delta[hit]=error[hit];self.velocity[hit]=0
        previous=self.command.copy();self.command=self.clip(self.command+delta,measured)
        self.velocity=(self.command-previous)/dt
        data.ctrl[self.aids]=self.command
        return forces
