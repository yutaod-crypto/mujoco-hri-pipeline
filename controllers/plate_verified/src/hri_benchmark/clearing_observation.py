"""MuJoCo measurements and actuator admission for the long H1-03 contract."""
from copy import deepcopy
import mujoco
import numpy as np
from .clearing_task import ClearingTask, TARGETS, FINGERS
from .convex_clearance import ConvexClearance
from .swept_workspace import combine_access


class ClearingObservation:
    def __init__(self, env, definition, paths=None):
        self.env, self.definition = env, deepcopy(definition)
        self.paths = dict(paths or {})
        if any(path.model is not env.model for path in self.paths.values()):
            raise ValueError('Screened paths must use this simulation model')
        m, d = env.model, env.data
        self.bodies = {n: m.body('dish_' + n).id for n in TARGETS}
        self.names = [m.body(int(b)).name for b in m.geom_bodyid]
        self.active = {b: d.xpos[b].copy() for b in range(m.nbody)
                       if m.body(b).name.startswith('dish_active_')}
        self.geometry = ConvexClearance(m)
        self.robot_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and env.geom_categories[g] == 'robot']
        self.table_geoms = set(definition['table_support_geoms'])
        for name in self.table_geoms:
            m.geom(name)  # Reject stale support names at construction.

    def physical(self, contact_state_time=None):
        """No policy phase, actor schedule, controller flag or simulator write."""
        e, m, d = self.env, self.env.model, self.env.data
        objects, forbidden = {}, []
        support_forces, forbidden_pairs = {}, {}
        for name, body in self.bodies.items():
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, v, 0)
            objects[name] = dict(position=d.xpos[body].tolist(), mass_kg=float(m.body_mass[body]),
                tilt_deg=float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1, 1)))),
                linear_speed_m_s=float(np.linalg.norm(v[3:])),
                hands={s: dict(finger_force_n={f: 0. for f in FINGERS}, upward_force_n=0.) for s in ('left', 'right')},
                human_contact_force_n=0., support_geoms=[], supported_on_table=False)
        lookup = {v: k for k, v in self.bodies.items()}
        for i, c in enumerate(d.contact):
            gids = [int(c.geom1), int(c.geom2)]
            bodies = [int(m.geom_bodyid[g]) for g in gids]
            names = [self.names[g] for g in gids]
            cats = [e.geom_categories[g] for g in gids]
            wrench = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, wrench)
            for k, body in enumerate(bodies):
                if body not in lookup or wrench[0] <= .0:
                    continue
                item, other = objects[lookup[body]], 1 - k
                force = np.array(c.frame).reshape(3, 3).T @ wrench[:3] * (1 if k == 1 else -1)
                if cats[other] == 'fixture':
                    key = (lookup[body], m.geom(gids[other]).name)
                    support_forces[key] = support_forces.get(key, 0.) + float(wrench[0])
                if names[other].startswith('human_'):
                    item['human_contact_force_n'] += float(wrench[0])
                for side in ('left', 'right'):
                    if names[other].startswith(side + '_'):
                        item['hands'][side]['upward_force_n'] += float(force[2])
                        for finger in FINGERS:
                            if names[other].startswith(side + '_' + finger + '_'):
                                item['hands'][side]['finger_force_n'][finger] += float(wrench[0])
            robot_hit = ('robot' in cats and ('human' in cats or any(n.startswith(('utensil_', 'dish_active_')) for n in names)
                         or ('fixture' in cats and not any('floor' in (m.geom(g).name or '') for g in gids))))
            self_hit = cats == ['robot', 'robot'] and (
                ('torso_link' in names and any(n.startswith(('left_', 'right_')) for n in names))
                or any(n.startswith('left_') for n in names) and any(n.startswith('right_') for n in names))
            # Attached dining props cannot provide task-relevant pushing forces.
            tool_hit = any(b in lookup for b in bodies) and any(n.startswith('utensil_') for n in names)
            dish_hit = all(n.startswith('dish_') for n in names) and bodies[0] != bodies[1]
            unintended_human_touch = any(n.startswith('human_') for n in names) and any(n in ('dish_returned_cup', 'dish_returned_plate') for n in names)
            if robot_hit or self_hit or tool_hit or dish_hit or unintended_human_touch:
                key = tuple(sorted(names))
                pair = forbidden_pairs.setdefault(key, dict(bodies=list(key), normal_force_n=0., penetration_m=0., contact_count=0))
                pair['normal_force_n'] += float(wrench[0])
                pair['penetration_m'] = max(pair['penetration_m'], -float(c.dist))
                pair['contact_count'] += 1
        forbidden = [p for p in forbidden_pairs.values() if p['normal_force_n'] > .01 or p['penetration_m'] > .0005]
        for (name, geom), force in support_forces.items():
            if force > .01:
                objects[name]['support_geoms'].append(geom)
        for item in objects.values():
            item['support_geoms'] = sorted(set(item['support_geoms']))
            item['supported_on_table'] = bool(self.table_geoms.intersection(item['support_geoms']))
        displaced = max((np.linalg.norm(d.xpos[b] - p) for b, p in self.active.items()), default=0.)
        return dict(time_s=float(d.time) if contact_state_time is None else float(contact_state_time), objects=objects, forbidden_contacts=forbidden,
                    active_item_displacement_m=float(displaced))

    def snapshot(self):
        obs = self.physical()
        obs['path_access'] = {}
        for name, path in self.paths.items():
            access = path.observe(self.env.data)
            if name in self.env.shared_spec.get('pickup_envelopes', {}):
                access = combine_access(self.env.pickup_access(name), access)
            obs['path_access'][name] = access
        lower = np.array(self.definition['retreat_workspace']['lower_m'])
        upper = np.array(self.definition['retreat_workspace']['upper_m'])
        m, d = self.env.model, self.env.data
        blockers = []
        for g in self.robot_geoms:
            if g in self.geometry.vertices:
                v = self.geometry.world_vertices(d, g)
                lo, hi = v.min(0), v.max(0)
            else:
                lo, hi = d.geom_xpos[g] - m.geom_rbound[g], d.geom_xpos[g] + m.geom_rbound[g]
            if np.all(hi + .025 >= lower) and np.all(lo - .025 <= upper):
                blockers.append(self.names[g])
        obs['robot_clear_of_collection_workspace'] = not blockers
        obs['retreat_blocking_robot_bodies'] = sorted(set(blockers))
        return obs


class ClearingSession:
    """Wrap one continuous environment; task/controller state never resets per stage.

    A policy must provide screened paths and ordinary actuator commands. Missing
    paths fail closed. The wrapper holds commands outside the workspace while
    blocked; it does not claim emergency-stop or collision recovery capability.
    """
    def __init__(self, env, definition, paths=None):
        self.env = env
        self.observer = ClearingObservation(env, definition, paths)
        self.task = ClearingTask(definition)
        self.last = None
        self.observation = self.status = None
        self.substep_forbidden = []
        self.active_peak = 0.
        original = env._audit_substep

        def audit(t):
            original(t)
            physical = self.observer.physical(contact_state_time=t)
            for contact in physical['forbidden_contacts']:
                contact['time_s'] = float(t)
            self.substep_forbidden.extend(physical['forbidden_contacts'])
            self.active_peak = max(self.active_peak, physical['active_item_displacement_m'])
            if env.audit_rows:
                env.audit_rows[-1]['clearing_objects'] = physical['objects']
                env.audit_rows[-1]['clearing_forbidden_contacts'] = physical['forbidden_contacts']
        if not env.audit_enabled:
            raise ValueError('Long task requires physics-substep auditing')
        env._audit_substep = audit

    def observe(self):
        t = float(self.env.data.time)
        if t != self.last:
            self.observation = self.observer.snapshot()
            self.observation['forbidden_contacts'].extend(self.substep_forbidden)
            self.observation['active_item_displacement_m'] = max(self.active_peak, self.observation['active_item_displacement_m'])
            self.status = self.task.update(self.observation)
            self.last = t
        return deepcopy(dict(measurements=self.observation, task=self.status))

    def step(self, action):
        state = self.observe()
        if state['task']['failure']:
            raise RuntimeError('Task terminated: ' + state['task']['failure'])
        can_move = (state['task']['permission_to_start'] or state['task']['stage'] in ('verify_cart', 'retreat'))
        issued = deepcopy(action) if can_move else {}
        self.substep_forbidden = []
        self.env.step(issued)
        return self.observe(), dict(issued_action=issued, held=bool(action and not can_move), reason=state['task']['reason'])
