"""Observe current human meshes against the proposed robot/object path.

The swept bounds are conservative geometric admission, not a prediction of future
human behavior or a certified stopping-distance guarantee. Only scratch MuJoCo
state is used to compile the path; live simulation state is never changed.
"""
from collections import defaultdict
import hashlib,json
import mujoco
import numpy as np
from .convex_clearance import ConvexClearance
from .workspace_occupancy import HumanWorkspace,ClearanceGate


class SweptHumanClearance:
    def __init__(self, model, cells, margin=.025, path_sha256=None):
        if not np.isfinite(margin) or margin<0:raise ValueError('Nonnegative finite path margin required')
        self.model=model;self.human=HumanWorkspace(model);self.margin=float(margin)
        self.cells=cells;self.path_sha256=path_sha256
        self.lower=np.array([c['lower'] for c in cells],float);self.upper=np.array([c['upper'] for c in cells],float)
        if self.lower.shape!=(len(cells),3) or not cells or not np.isfinite(np.r_[self.lower,self.upper]).all() or np.any(self.lower>self.upper):raise ValueError('Finite nonempty swept path required')

    @classmethod
    def compile_states(cls, model, qpos, phases, *, object_name='returned_plate', margin=.025,
                       tracked_body_ids=None):
        """Compile full-body proposals, including floating root and every joint.

        States are offline proposals. This method never edits the execution data
        and never consumes a human timeline. Include desired object poses in qpos.
        Supply tracked_body_ids for other tasks/models; the omitted-argument path
        preserves the existing G1/dining adapter's robot and object selection.
        """
        qpos = np.asarray(qpos, float)
        if (qpos.ndim != 2 or qpos.shape[1] != model.nq or
                len(qpos) != len(phases) or not len(qpos) or
                not np.isfinite(qpos).all()):
            raise ValueError('Finite full states and matching phase labels required')
        if tracked_body_ids is None:
            from .floating_base import robot_bodies
            tracked = set(robot_bodies(model)) | {model.body('dish_'+object_name).id}
        else:
            tracked = set(tracked_body_ids)
            if not tracked or any(not isinstance(b, (int, np.integer)) or not 0 <= b < model.nbody for b in tracked):
                raise ValueError('Explicit valid tracked body IDs required')
        geometry = ConvexClearance(model); data = mujoco.MjData(model)
        gids = [g for g in range(model.ngeom) if (model.geom_contype[g] or model.geom_conaffinity[g]) and
                model.geom_bodyid[g] in tracked]
        bounds = {}; counts = defaultdict(int)
        for state, phase in zip(qpos, phases):
            phase = str(phase); counts[phase] += 1
            data.qpos[:] = state; mujoco.mj_kinematics(model, data)
            for g in gids:
                if g in geometry.vertices:
                    vertices = geometry.world_vertices(data, g)
                    lo, hi = vertices.min(0), vertices.max(0)
                else:
                    lo = data.geom_xpos[g] - model.geom_rbound[g]
                    hi = data.geom_xpos[g] + model.geom_rbound[g]
                key = phase, g
                if key in bounds:
                    lo = np.minimum(lo, bounds[key][0]); hi = np.maximum(hi, bounds[key][1])
                bounds[key] = lo, hi
        cells = [dict(phase=phase, robot_geom_id=int(g),
                      robot_body=model.body(int(model.geom_bodyid[g])).name,
                      lower=lo.tolist(), upper=hi.tolist(), samples=counts[phase])
                 for (phase, g), (lo, hi) in bounds.items()]
        digest = hashlib.sha256(qpos.tobytes() + json.dumps(list(map(str, phases))).encode()).hexdigest()
        return cls(model, cells, margin, digest)

    @classmethod
    def compile(cls, env, rows, object_name='returned_plate', margin=.025):
        if not rows:raise ValueError('A proposed path is required')
        m=env.model;d=mujoco.MjData(m);d.qpos[:]=env.data.qpos;d.mocap_pos[:]=env.data.mocap_pos;d.mocap_quat[:]=env.data.mocap_quat
        geometry=ConvexClearance(m);target=m.body('dish_'+object_name).id
        gids=[g for g in range(m.ngeom) if m.geom_contype[g] and (env.geom_categories[g]=='robot' or m.geom_bodyid[g]==target)]
        oq=m.jnt_qposadr[m.body_jntadr[target]];wq=m.joint('waist_yaw_joint').qposadr[0];bounds={};counts=defaultdict(int)
        from scipy.spatial.transform import Rotation
        for row in rows:
            phase=row['phase'];counts[phase]+=1
            for side in env.arm:d.qpos[env.arm[side]['qa']]=row['arms'][side];d.qpos[env.hand[side].qa]=row['hands'][side]
            d.qpos[wq]=row['waist_yaw_rad'];d.qpos[oq:oq+3]=row['object_position'];d.qpos[oq+3:oq+7]=Rotation.from_euler('z',row['object_yaw_deg'],degrees=True).as_quat(scalar_first=True)
            mujoco.mj_kinematics(m,d)
            for g in gids:
                if g in geometry.vertices:
                    v=geometry.world_vertices(d,g);lo,hi=v.min(0),v.max(0)
                else:lo=d.geom_xpos[g]-m.geom_rbound[g];hi=d.geom_xpos[g]+m.geom_rbound[g]
                key=(phase,g)
                if key in bounds:lo=np.minimum(lo,bounds[key][0]);hi=np.maximum(hi,bounds[key][1])
                bounds[key]=(lo,hi)
        cells=[dict(phase=phase,robot_geom_id=int(g),robot_body=m.body(int(m.geom_bodyid[g])).name,lower=lo.tolist(),upper=hi.tolist(),samples=counts[phase])for (phase,g),(lo,hi) in bounds.items()]
        digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return cls(m,cells,margin,digest)

    def observe(self, data, phases=None):
        selected=np.array([phases is None or c['phase'] in phases for c in self.cells])
        if not selected.any():raise ValueError('Requested phase has no screened path')
        indices=np.flatnonzero(selected);lo=self.lower[selected];hi=self.upper[selected];blockers=[]
        for g in self.human.geoms:
            if g in self.human.geometry.vertices:
                vertices=self.human.geometry.world_vertices(data,g);a,b=vertices.min(0),vertices.max(0)
            else:a=data.geom_xpos[g]-self.model.geom_rbound[g];b=data.geom_xpos[g]+self.model.geom_rbound[g]
            hits=np.flatnonzero(np.all(b+self.margin>=lo,axis=1)&np.all(a-self.margin<=hi,axis=1))
            if len(hits):
                cells=[self.cells[indices[j]]for j in hits]
                blockers.append(dict(geom_id=int(g),body=self.model.body(int(self.model.geom_bodyid[g])).name,geom=self.model.geom(g).name,threatened_robot_bodies=sorted(set(c['robot_body']for c in cells)),path_phases=sorted(set(c['phase']for c in cells))))
        return dict(time_s=float(data.time),occupied=bool(blockers),blockers=blockers,margin_m=self.margin,path_sha256=self.path_sha256,method='current human and utensil collision bounds versus sampled whole-robot and task-object swept bounds',future_human_motion_included=False)


def combine_access(local, swept):
    """Both observations must come from one live state; stale input fails closed."""
    aligned=np.isfinite([local['time_s'],swept['time_s']]).all() and abs(local['time_s']-swept['time_s'])<1e-8
    return dict(time_s=float(local['time_s']) if aligned else float('nan'),occupied=not aligned or local['occupied'] or swept['occupied'],blockers=local['blockers']+swept['blockers'],pickup_access=local,swept_path_access=swept,reason='inconsistent_observation_clock' if not aligned else 'human_blocks_path' if swept['occupied'] else 'human_blocks_pickup' if local['occupied'] else 'confirming_clearance')
