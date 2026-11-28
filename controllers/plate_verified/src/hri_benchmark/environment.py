"""Actual MuJoCo stepping; kinematic human and explicitly assisted object grasp."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

CONTROL_DT = .02
SUBSTEPS = 20

def smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)

class Environment:
    def __init__(self, xml, config):
        self.config = config
        self.model = m = mujoco.MjModel.from_xml_path(str(xml))
        self.data = d = mujoco.MjData(m)
        self.ikdata = mujoco.MjData(m)
        self.site = m.site("right_grasp").id
        self.palm = m.body("right_hand_C_MC").id
        self.arm_joints = [m.joint("right_"+n+"_joint").id for n in (
            "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        self.qa = m.jnt_qposadr[self.arm_joints]
        self.da = m.jnt_dofadr[self.arm_joints]
        self.arm_act = [m.actuator(m.joint(j).name).id for j in self.arm_joints]
        self.human_geoms = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("human_")}
        self.robot_bodies = set()
        for i in range(m.nbody):
            b=i
            while b:
                if m.body(b).name == "pelvis": self.robot_bodies.add(i); break
                b=m.body_parentid[b]
        self.robot_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] in self.robot_bodies}
        # All actuators are named position targets. Initialize both arms tucked.
        for side in ("left", "right"):
            for part, angle in [("shoulder_pitch",-.8),("shoulder_roll",.2 if side=="left" else -.2),("elbow",.8)]:
                j=m.joint(f"{side}_{part}_joint");d.qpos[j.qposadr[0]]=angle
        for i in range(m.nu):
            d.ctrl[i]=d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]]
        self.set_human(0)
        mujoco.mj_forward(m,d)
        self.initial_qpos=d.qpos.copy()
        self.initial_ctrl=d.ctrl.copy()

    def human_pose(self, t):
        c=self.config; idx=c["blocked_slot"]
        active=np.array(c["slots"][idx])+[0,0,.12]
        rest=np.array([.80,-.33+c["human_y"],1.08])
        end={"normal":5.,"delayed":12.,"reentry":5.}[c["condition"]]+c["human_delay"]
        weight=1-smooth((t-end)/1.2)
        if c["condition"]=="reentry":
            weight=max(weight,float(smooth((t-8)/2.0)*(1-smooth((t-13)/1.2))))
        return rest+(active-rest)*weight

    def set_human(self,t):
        m,d=self.model,self.data
        hand=self.human_pose(t)
        shoulder=np.array([.91,-.36+self.config["human_y"],1.29])
        delta=hand-shoulder;dist=np.linalg.norm(delta);axis=delta/dist
        # Fixed bone lengths (0.34 + 0.36 m), elbow bend away from torso.
        along=(.34**2-.36**2+dist**2)/(2*dist)
        bend=np.cross(axis,[0,1,0]);bend/=np.linalg.norm(bend)
        elbow=shoulder+along*axis+np.sqrt(max(.34**2-along**2,0))*bend
        for name,a,b in [("upper_arm",shoulder,elbow),("forearm",elbow,hand)]:
            mid=m.body("human_"+name).mocapid[0]
            d.mocap_pos[mid]=(a+b)/2
            z=(b-a)/np.linalg.norm(b-a)
            quat=np.r_[1+z[2],-z[1],z[0],0.]
            if np.linalg.norm(quat)<1e-8:quat=np.array([0.,1.,0.,0.])
            d.mocap_quat[mid]=quat/np.linalg.norm(quat)
        d.mocap_pos[m.body("human_hand").mocapid[0]]=hand

    def ik(self,target):
        m,d=self.model,self.ikdata
        d.qpos[:]=self.data.qpos
        jac=np.zeros((3,m.nv));rot=np.zeros((3,m.nv))
        wrist=m.body("right_wrist_yaw_link").id
        best=None
        # Alternate seeds prevent a near-body target from trapping IK at joint limits.
        seeds=[self.data.qpos[self.qa].copy(), np.array([-.6,-.4,0,.8,0,-.2,0]), np.array([-.5,-.3,-.7,.2,.2,.3,.4])]
        for seed_index,seed in enumerate(seeds):
            d.qpos[self.qa]=seed
            for _ in range(24 if seed_index==0 else 100):
                mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
                error=np.asarray(target)-d.site_xpos[self.site]
                rerr=Rotation.from_matrix(d.xmat[wrist].reshape(3,3)).as_rotvec()
                mujoco.mj_jacSite(m,d,jac,rot,self.site)
                J=np.vstack([jac[:,self.da],.25*rot[:,self.da]])
                e=np.r_[error,-.25*rerr]
                dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*1e-3,e)
                d.qpos[self.qa]=np.clip(d.qpos[self.qa]+np.clip(dq,-.12,.12),m.jnt_range[self.arm_joints,0]+.005,m.jnt_range[self.arm_joints,1]-.005)
                if np.linalg.norm(error)<.001 and np.linalg.norm(rerr)<.025:break
            mujoco.mj_kinematics(m,d)
            score=np.linalg.norm(np.asarray(target)-d.site_xpos[self.site])+.25*np.linalg.norm(Rotation.from_matrix(d.xmat[wrist].reshape(3,3)).as_rotvec())
            if best is None or score<best[0]:best=(score,d.qpos[self.qa].copy())
            if score<.004:break
        return best[1]

    def assist(self,index,active):
        m,d=self.model,self.data;eid=m.equality(f"assist_{index}").id
        if active:
            p=m.body(f"package_{index}").id
            R=d.xmat[self.palm].reshape(3,3)
            relpos=R.T@(d.xpos[p]-d.xpos[self.palm])
            relrot=R.T@d.xmat[p].reshape(3,3)
            quat=Rotation.from_matrix(relrot).as_quat(scalar_first=True)
            m.eq_data[eid,3:6]=relpos;m.eq_data[eid,6:10]=quat
        d.eq_active[eid]=active

    def step(self, ctrl):
        m,d=self.model,self.data;d.ctrl[:]=ctrl
        human_contacts=0;max_force=0.;other_robot_contacts=0
        carried_geoms={m.geom(f"package_{i}_geom").id for i in range(2) if d.eq_active[m.equality(f"assist_{i}").id]}
        robot_and_payload=self.robot_geoms | carried_geoms
        for _ in range(SUBSTEPS):
            self.set_human(d.time)
            previous_time=d.time
            mujoco.mj_step(m,d)
            if d.time <= previous_time or any(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC)):
                raise FloatingPointError("MuJoCo numerical instability or automatic state reset")
            for ci, contact in enumerate(d.contact):
                a,b=int(contact.geom1),int(contact.geom2)
                robot_human=(a in self.human_geoms and b in robot_and_payload) or (b in self.human_geoms and a in robot_and_payload)
                if robot_human:
                    human_contacts+=1
                    wrench=np.zeros(6)
                    mujoco.mj_contactForce(m,d,ci,wrench)
                    max_force=max(max_force,float(np.linalg.norm(wrench[:3])))
                elif (a in self.robot_geoms) != (b in self.robot_geoms):
                    other=m.geom(b if a in self.robot_geoms else a).name
                    if other!="floor" and not (other or "").startswith("package_"):other_robot_contacts+=1
        mujoco.mj_forward(m,d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("non-finite simulation state")
        return human_contacts,max_force,other_robot_contacts

    def observation(self):
        # Idealized observable geometry, no actor schedule, condition or evaluator state.
        d=self.data;m=self.model
        return {"time":float(d.time),"ee":d.site_xpos[self.site].copy(),
                "human_hand":d.xpos[m.body("human_hand").id].copy(),
                "objects":np.array([d.xpos[m.body(f"package_{i}").id].copy() for i in range(2)]),
                "targets":np.array(self.config["slots"])}

class Policy:
    """Observation-driven finite-state policy, with an ignore-human ablation."""
    def __init__(self, mode="reactive"):
        self.mode=mode;self.stage="choose";self.item=None;self.done=[]
        self.start=0.;self.last_t=0.;self.wait_seconds=0.;self.events=[]
        self.pickup=None
        self.home=np.array([.30,-.40,1.15]);self.stage_start=None

    def act(self,obs):
        t=obs["time"];dt=t-self.last_t;self.last_t=t
        target=self.home.copy();event=None
        if self.stage=="choose":
            pending=[i for i in range(2) if i not in self.done]
            if not pending:self.stage="retreat"
            else:
                free=[i for i in pending if min(np.linalg.norm(obs["human_hand"][:2]-obs["targets"][i,:2]), np.linalg.norm(obs["human_hand"][:2]-obs["objects"][i,:2]))>.19]
                if (free and obs["human_hand"][0]>.70) or self.mode=="ignore_human":
                    self.item=(free if self.mode=="reactive" else pending)[0]
                    self.stage="pregrasp";self.start=t
                else:self.wait_seconds+=dt
        if self.item is not None and self.stage not in ("choose","retreat","done"):
            i=self.item;source=obs["objects"][i];goal=obs["targets"][i]
            # Clear the full arm/hand envelope by staying above before entering a slot.
            if self.stage=="pregrasp":target=source+[0,0,.15]
            elif self.stage=="grasp":target=source+[0,0,.010]
            elif self.stage=="lift":target=np.r_[self.pickup[:2],1.10]
            elif self.stage=="transfer":target=goal+[0,0,.235]
            elif self.stage=="place":target=goal+[0,0,.012]
            elif self.stage=="release":target=goal+[0,0,.012]
            elif self.stage=="withdraw":target=goal+[0,0,.235]
            check=source if self.stage in ("pregrasp","grasp") else goal
            blocked=obs["human_hand"][0]<.70 or (np.linalg.norm(obs["human_hand"][:2]-check[:2])<.19 and obs["human_hand"][2]<1.10)
            if self.mode=="reactive" and blocked and self.stage in ("pregrasp","grasp","lift","transfer","place","release","withdraw"):
                target=self.home.copy();self.start=t;self.wait_seconds+=dt
            elif np.linalg.norm(obs["ee"]-target)<.018 and t-self.start>.45:
                prev=self.stage
                sequence=["pregrasp","grasp","lift","transfer","place","release","withdraw"]
                if prev=="grasp":
                    self.pickup=source.copy();event=(i,True)
                if prev=="release":event=(i,False)
                if prev=="withdraw":self.done.append(i);self.stage="choose"
                else:self.stage=sequence[sequence.index(prev)+1]
                self.events.append({"time":t,"completed":prev,"item":i});self.start=t
        if self.stage=="retreat" and np.linalg.norm(obs["ee"]-self.home)<.025:self.stage="done"
        return target,event
