"""Conservative current-mesh occupancy and a continuous-clearance entry gate.

No actor schedule, phase or future trajectory is visible to the gate. AABB
intersection can over-block; it must not certify that a specific robot path is safe.
"""
import numpy as np
from .convex_clearance import ConvexClearance


class HumanWorkspace:
    def __init__(self, model):
        self.model=model
        self.geometry=ConvexClearance(model)
        self.geoms=[g for g in range(model.ngeom) if model.geom_contype[g] and
                    (model.body(int(model.geom_bodyid[g])).name.startswith('human_') or
                     model.body(int(model.geom_bodyid[g])).name.startswith('utensil_'))]

    def observe(self, data, lower, upper, margin=.025):
        lower,upper=np.asarray(lower,float),np.asarray(upper,float)
        if lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite(np.r_[lower,upper,margin]).all() or np.any(lower>=upper) or margin<0:
            raise ValueError('Finite ordered workspace bounds and nonnegative margin required')
        blockers=[]
        for g in self.geoms:
            if g in self.geometry.vertices:
                vertices=self.geometry.world_vertices(data,g);lo,hi=vertices.min(0),vertices.max(0)
            else:
                # Circumsphere bounds also include capsules/cylinders/props.
                lo=data.geom_xpos[g]-self.model.geom_rbound[g]
                hi=data.geom_xpos[g]+self.model.geom_rbound[g]
            if np.all(hi+margin>=lower) and np.all(lo-margin<=upper):
                body=self.model.body(int(self.model.geom_bodyid[g])).name
                blockers.append(dict(geom_id=int(g),body=body,geom=self.model.geom(g).name,
                                     bounds_world_m=[lo.tolist(),hi.tolist()]))
        return dict(time_s=float(data.time),occupied=bool(blockers),blockers=blockers,
                    bounds_world_m=[lower.tolist(),upper.tolist()],margin_m=float(margin),
                    method='current collision-mesh AABBs; conservative occupancy, not full-path clearance')


class ClearanceGate:
    def __init__(self, clear_duration=.30, maximum_gap=.021):
        if not np.isfinite([clear_duration,maximum_gap]).all() or clear_duration<=0 or maximum_gap<=0:
            raise ValueError('Positive finite gate durations required')
        self.duration=float(clear_duration);self.maximum_gap=float(maximum_gap)
        self.clear_since=None;self.last_time=None;self.allowed=False

    def update(self, access, now):
        now=float(now)
        # Fail closed on stale/future observations, missing samples or time reversal.
        valid=np.isfinite(now) and abs(access['time_s']-now)<1e-8
        contiguous=self.last_time is not None and 0<now-self.last_time<=self.maximum_gap
        if not valid or not contiguous or access['occupied']:
            self.clear_since=None;self.allowed=False
        if valid and not access['occupied']:
            if self.clear_since is None:self.clear_since=now
            self.allowed=now-self.clear_since>=self.duration-1e-9
        self.last_time=now
        return dict(allowed=self.allowed,clear_duration_s=0. if self.clear_since is None else now-self.clear_since,
                    state='blocked' if not valid or access['occupied'] else 'clear' if self.allowed else 'confirming_clearance')


class PlatePickupAdmission:
    """Filter a proposed *start* command using observed return status and space.

Call while the robot waits outside the candidate workspace. Once a trajectory
starts, its full swept-path monitor/recovery controller remains responsible.
This gate does not invent a recovery motion or certify a grasp.
"""
    def __init__(self, clear_duration=.30):
        self.gates={};self.duration=clear_duration

    def filter_start(self, observation, object_name, proposed_action):
        from copy import deepcopy
        item=observation['task']['objects'][object_name]
        gate=self.gates.setdefault(object_name,ClearanceGate(self.duration))
        access=item['pickup_access'];status=gate.update(access,observation['time'])
        returned=bool(item.get('returned_for_collection',False))
        protected=bool(item.get('protected_while_in_use',True))
        permitted=status['allowed'] and returned and not protected
        return (deepcopy(proposed_action) if permitted else {}),dict(
            spatial_clearance=status,permitted=permitted,
            reason='item_in_use' if protected else 'not_returned' if not returned else
                   'start_permitted' if permitted else 'wait_for_observed_clearance')
