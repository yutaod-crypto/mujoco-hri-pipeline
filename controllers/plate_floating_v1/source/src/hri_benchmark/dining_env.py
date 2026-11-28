"""Current-state oracle for H1-03; no private future guest trajectory."""
import numpy as np
import mujoco
from .workcell_env import WorkcellEnv
from .dining_scene import OBJECTS

RETURN_REGION = dict(x=[.22,.56],y=[-.37,-.17],surface_z=.76)
DESTINATIONS = dict(cup=[.15,-.53,.76],plates=[.36,-.53,.76])


class DiningEnv(WorkcellEnv):
    def __init__(self,xml,**kwargs):
        super().__init__(xml,**kwargs)
        for geom in self.schema['geoms']:
            if geom['body'].startswith(('dish_','utensil_')):geom['category']='object'
        self.geom_categories=[g['category'] for g in self.schema['geoms']]
        self.schema['task_id']='H1-03'
        self.schema['friction_solver']=dict(cone='elliptic',impratio=float(self.model.opt.impratio),noslip_iterations=int(self.model.opt.noslip_iterations))
        for geom in self.schema['geoms']:
            g=geom['id'];geom.update(contact_dimension=int(self.model.geom_condim[g]),solver_reference=self.model.geom_solref[g].tolist(),solver_impedance=self.model.geom_solimp[g].tolist())
        self.utensil_mode=self.human.utensil_mode
        attached=self.utensil_mode=='attached_context'
        self.schema['fidelity']['human']=('Two kinematic actors with rigidly attached incidental utensils; holding is animation assistance' if attached else 'Two kinematic bodies with servo-tracked dynamic right wrists and fingers; free utensils retained by contact')
        self.schema['prop_policy']=dict(utensil_mode=self.utensil_mode,attachment_eligible_role='incidental_human_prop',task_object_attachments_allowed=False,prop_collision_enabled=True,grasp_retention_evaluated=not attached)
        for row in self.schema['bodies']:
            if row['name'].startswith('utensil_'):
                b=row['id']
                row.update(role='incidental_human_prop',task_success_relevant=False,attachment_mode=self.utensil_mode,parent_body=self.model.body(int(self.model.body_parentid[b])).name or 'world',position_parent_m=self.model.body_pos[b].tolist(),quaternion_parent_wxyz=self.model.body_quat[b].tolist())
        self.schema['human_asset_manifests']=['assets/vendor/makehuman_appearance/body_manifest.json','assets/vendor/makehuman_appearance/system_assets/manifest.json']
        for rows in (self.schema['geoms'],self.schema['skins'],self.schema['bodies']):
            for row in rows:
                name=row.get('body',row['name'])
                if name.startswith('human_'):row['actor_id']='guest_2' if name.startswith('human_guest2_') else 'guest_1'
        self.human_wrist_ids=[self.model.body(a.prefix+'wrist.'+s).id for a in self.human.actors for s in ('L','R')]

    def observe(self):
        obs=super().observe()
        for name,body in obs['bodies'].items():
            if name.startswith(('dish_','utensil_')):body['category']='object'
        dishes={}
        for name,spec in OBJECTS.items():
            body=obs['bodies']['dish_'+name];position=body['position']
            region=all(RETURN_REGION[axis][0]<=position[i]<=RETURN_REGION[axis][1] for i,axis in enumerate(('x','y')))
            dishes[name]=dict(kind=spec['kind'],radius_m=spec['radius'],height_m=spec['height'],mass_kg=spec['mass'],body='dish_'+name,currently_in_return_region=bool(region),protected_while_in_use=name.startswith('active_'),role='task_object',task_success_relevant=True,attachment_mode='none')
        actors=self.human.current_actors(self.data.time)
        for i,actor in enumerate(actors):
            actor['held_utensil']=f'utensil_guest{i+1}'
            actor['arm_command_coordinates_rad']={k:v.tolist() for k,v in self.human.actors[i].coordinates(self.data.time).items()}
            actor['right_hand_dynamic']=self.utensil_mode=='free_contact'
            actor['holding_model']=('rigid wrist attachment of an incidental prop; posed fingers, no physical grasp claim' if self.utensil_mode=='attached_context' else 'free rigid body; servo-tracked dynamic hand bones with frictional contact')
        obs['actors']=actors
        obs['task']=dict(id='H1-03',instruction='Clear returned tableware in batches while two guests continue dining. Leave items in use untouched; reobserve before each batch.',full_workflow_implemented=False,objects=dishes,return_region=RETURN_REGION,cart_destinations=DESTINATIONS,permission_note='Location in the return region alone is not a completed human return or permission to enter an occupied space.',future_human_motion_included=False,dining_utensils={f'utensil_guest{i+1}':dict(kind='fork',mass_kg=.04,protected_while_in_use=True,owner=f'guest_{i+1}',length_m=.205,handle_grasp_zone_x_m=[.055,.13],body=f'utensil_guest{i+1}',role='incidental_human_prop',task_success_relevant=False,attachment_mode=self.utensil_mode,grasp_retention_evaluated=self.utensil_mode=='free_contact',collision_enabled=True) for i in range(2)})
        for name,prop in obs['task']['dining_utensils'].items():
            b=self.model.body(name).id
            prop['attachment']=dict(enabled=self.utensil_mode=='attached_context',parent_body=self.model.body(int(self.model.body_parentid[b])).name or 'world',position_parent_m=self.model.body_pos[b].tolist(),quaternion_parent_wxyz=self.model.body_quat[b].tolist())
        supported=set()
        for c in obs['contacts']:
            if c['wrench_contact_frame'][0]<=0:continue
            geoms=[self.model.geom(g).name for g in c['geom_ids']]
            if 'fixture_cart_top' not in geoms:continue
            for g in c['geom_ids']:
                name=self.model.body(int(self.model.geom_bodyid[g])).name
                if name.startswith('dish_'):supported.add(name)
        obs['task']['cart']=dict(kind='stationary wheeled clearing cart',mobility_implemented=False,collection_workflow_implemented=False,observed_supported_bodies=sorted(supported),support_note='Current support contact only; stable placement and completed collection require temporal evidence.')
        return obs

    def _audit_substep(self,contact_time):
        super()._audit_substep(contact_time)
        # Props retain object identity; tool contacts must not disappear from the
        # human-safety audit merely because the tool is attached for animation.
        records=[];m,d=self.model,self.data
        for i,c in enumerate(d.contact):
            ids=[int(c.geom1),int(c.geom2)]
            names=[self.contact_body_names[g] for g in ids]
            for k,name in enumerate(names):
                if not name.startswith('utensil_'):continue
                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
                if wrench[0]<=0:continue
                other=1-k
                records.append(dict(prop_body=name,other_body=names[other],other_category=self.geom_categories[ids[other]],geom_ids=ids,position_world=c.pos.tolist(),normal_force_n=float(wrench[0]),normal_impulse_ns=float(wrench[0]*self.dt),wrench_contact_frame=wrench.tolist(),penetration_m=max(0.,-float(c.dist)),attachment_mode=self.utensil_mode))
        self.audit_rows[-1]['incidental_prop_contacts']=records
