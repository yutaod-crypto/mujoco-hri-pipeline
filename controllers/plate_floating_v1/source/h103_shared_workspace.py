"""Versioned H1-03 challenge: active left arms above returned dishes.

The original dining scene remains the cup component's replay baseline.
"""
from copy import deepcopy
import json
from pathlib import Path
import mujoco
import numpy as np
from .scene import ROOT
from .dining_scene import DiningHuman, DiningHumans, OBJECTS, build_scene, smooth
from .dining_env import DiningEnv

CONFIG = ROOT/'configs/scenes/h103_shared_workspace_v1.json'


class ActiveDiningHuman(DiningHuman):
    def __init__(self, left_motion, **kwargs):
        super().__init__(**kwargs)
        self.left_motion = left_motion
        self.left_times = np.asarray(left_motion['times_s'])
        self.left_keys = np.asarray(left_motion['coordinates_rad'])
        self.left_phase = float(left_motion.get('phase_offset_s', 0.))
        if 'right_times_s' in left_motion:
            self.dining_times = np.asarray(left_motion['right_times_s'])
        if 'right_coordinates_rad' in left_motion:
            keys=np.asarray(left_motion['right_coordinates_rad'],float)
            if keys.shape!=(len(self.dining_times),7) or not np.isfinite(keys).all() or np.any(np.diff(self.dining_times)<=0) or np.any(keys<self.arms['R'].low) or np.any(keys>self.arms['R'].high):
                raise ValueError('Invalid bounded dining arm trajectory')
            self.dining_keys=keys
        self.right_activities=left_motion.get('right_activities',['rest','reach_toward_plate','hand_toward_mouth','bite_pause','lower_hand','rest'])
        if len(self.right_activities)!=len(self.dining_times)-1:raise ValueError('Dining activity labels must match trajectory intervals')

    def coordinates(self, t):
        q = super().coordinates(t)
        if not hasattr(self, 'left_times'):
            return q
        phase = max(0., t + self.left_phase) % self.left_times[-1]
        i = min(np.searchsorted(self.left_times, phase, side='right') - 1, len(self.left_times)-2)
        u = smooth((phase-self.left_times[i])/(self.left_times[i+1]-self.left_times[i]))
        q['L'] = (1-u)*self.left_keys[i] + u*self.left_keys[i+1]
        return q

    def activity(self, t):
        phase=max(0.,t+self.phase_offset)%self.dining_times[-1]
        i=min(np.searchsorted(self.dining_times,phase,side='right')-1,len(self.dining_times)-2)
        return self.right_activities[i]

    def left_activity(self, t):
        phase = max(0., t + self.left_phase) % self.left_times[-1]
        i = min(np.searchsorted(self.left_times, phase, side='right')-1, len(self.left_times)-2)
        return self.left_motion['activities'][i]


class SharedDiningHumans(DiningHumans):
    def __init__(self, spec=None):
        self.spec = spec or json.loads(CONFIG.read_text())
        self.utensil_mode = 'attached_context'
        self.actors = [ActiveDiningHuman(left_motion=self.spec['left_motion'][phenotype], **kwargs)
                       for phenotype, kwargs in [('male', {}), ('female', dict(origin=(-.05,.40,-.43), phenotype='female', prefix='human_guest2_', yaw=np.pi, phase_offset=-2.))]]

    def current_actors(self, t):
        rows = super().current_actors(t)
        for row, actor in zip(rows, self.actors):
            row['left_hand_activity'] = actor.left_activity(t)
        return rows


def build_shared_scene(output, spec=None):
    spec = spec or json.loads(CONFIG.read_text())
    objects = deepcopy(OBJECTS)
    for name, position in spec['object_positions_m'].items():
        objects[name]['position'] = position
    humans = SharedDiningHumans(spec)
    build_scene(output, humans=humans, object_specs=objects)
    import xml.etree.ElementTree as E
    tree=E.parse(output);world=tree.getroot().find('worldbody')
    for i,position in enumerate(((.96,.04,.764),(.37,.71,.764))):
        world.find(f"geom[@name='fixture_ref_folded_napkin_{i}']").set('pos',' '.join(map(str,position)))
    world.find("geom[@name='fixture_ref_return_linen']").set('pos',' '.join(map(str,[*spec['object_positions_m']['returned_plate'][:2],.7604])))
    world.find("geom[@name='fixture_ref_return_linen']").set('size','.12 .12 .0004')
    tree.write(output)
    return humans


def initialize_robot(env, spec):
    """Declared reset posture, not an unrecorded move during an episode."""
    m,d=env.model,env.data
    for name,value in spec.get('robot_reset_joints_rad', {}).items():
        joint=m.joint(name)
        if int(m.jnt_type[joint.id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError('Only scalar hinge reset joints are supported')
        if not np.isfinite(value) or not m.jnt_range[joint.id,0] <= value <= m.jnt_range[joint.id,1]:
            raise ValueError('Reset joint outside finite joint limits: '+name)
        d.qpos[joint.qposadr[0]]=value
    for side,q in spec['robot_reset_arm_rad'].items():
        a=env.arm[side];d.qpos[a['qa']]=q
    for side,values in spec.get('robot_reset_hand_rad', {}).items():
        h=env.hand[side];q=np.asarray(values,float)
        if q.shape!=h.qa.shape or not np.isfinite(q).all() or np.any(q<m.jnt_range[h.jids,0]) or np.any(q>m.jnt_range[h.jids,1]):
            raise ValueError('Declared hand reset must satisfy its actual joint limits')
        d.qpos[h.qa]=q
    d.ctrl[:]=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]
    for side,a in env.arm.items():
        env.arm_commands[side]=d.ctrl[a['aids']].copy()
        env.ik_reference_targets[side]=env.arm_commands[side].copy()
        env.arm_velocity[side][:]=0
        env.hand[side].command=d.qpos[env.hand[side].qa].copy()
        env.hand[side].velocity[:]=0
    mujoco.mj_forward(m,d)
    env.orientation={s:d.xquat[a['body']].copy() for s,a in env.arm.items()}
    env.last_palm=np.array([d.xpos[a['body']].copy() for a in env.arm.values()])
    env.last_ctrl=d.ctrl.copy();env.previous=None


class SharedDiningEnv(DiningEnv):
    def __init__(self, xml, spec=None, **kwargs):
        self.shared_spec=spec or json.loads(CONFIG.read_text())
        super().__init__(xml, human=SharedDiningHumans(self.shared_spec), ready_reset=False, **kwargs)
        initialize_robot(self, self.shared_spec)
        from .workspace_occupancy import HumanWorkspace
        self.workspace=HumanWorkspace(self.model)

    def pickup_access(self, name):
        p=self.data.xpos[self.model.body('dish_'+name).id]
        spec=self.shared_spec['pickup_envelopes'][name]
        return self.workspace.observe(self.data, p+spec['lower_offset_m'], p+spec['upper_offset_m'])

    def observe(self):
        obs=super().observe()
        if not hasattr(self,'workspace'):
            return obs
        obs['task']['scene_variant']=self.shared_spec['id']
        if 'cart_destinations' in self.shared_spec:
            obs['task']['cart_destinations']=deepcopy(self.shared_spec['cart_destinations'])
        # The near-diner return zones are explicit layout adaptations, not the
        # original service mat. The purple plate still lacks return permission.
        center=np.asarray(self.shared_spec['object_positions_m']['returned_plate'])
        region=dict(x=[float(center[0]-.11),float(center[0]+.11)],y=[float(center[1]-.11),float(center[1]+.11)],surface_z=.76)
        obs['task']['return_region']=region
        for name,item in obs['task']['objects'].items():
            p=obs['bodies'][item['body']]['position']
            item['currently_in_return_region']=bool(region['x'][0]<=p[0]<=region['x'][1] and region['y'][0]<=p[1]<=region['y'][1])
        for name in self.shared_spec['pickup_envelopes']:
            obs['task']['objects'][name]['pickup_access']=self.pickup_access(name)
            obs['task']['objects'][name]['returned_for_collection']=name=='returned_plate'
        obs['task']['permission_note']='Blue plate is designated returned. Occupancy only authorizes an approach after continuous clearance; it never proves a grasp. Purple plate remains with the guest.'
        return obs
