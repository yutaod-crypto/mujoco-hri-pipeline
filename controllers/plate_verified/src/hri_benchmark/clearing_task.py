"""Ordered physical evidence for a continuous, multi-batch H1-03 episode.

This is an evaluator and admission signal, not a motion planner. It never moves
objects, reads an actor's future schedule, or accepts a controller's done flag.
The MuJoCo adapter supplies measured state; stream-integrity and 1 kHz collision
checks remain separate requirements for promotion of an entire recording.
"""
from copy import deepcopy
import numpy as np
from .workspace_occupancy import ClearanceGate

STAGES = (
    ('survey', None), ('collect_cup', 'returned_cup'),
    ('collect_first_plate', 'returned_plate'), ('reobserve', None),
    ('wait_for_human_return', 'later_plate'), ('collect_second_plate', 'later_plate'),
    ('verify_cart', None), ('retreat', None), ('done', None),
)
TARGETS = ('returned_cup', 'returned_plate', 'later_plate')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


class ClearingTask:
    def __init__(self, definition):
        self.definition = deepcopy(definition)
        goals = np.array([definition['goals'][n] for n in TARGETS], float)
        region = np.array([definition['return_region'][a] for a in ('x', 'y')], float)
        if (goals.shape != (3, 3) or region.shape != (2, 2)
                or not np.isfinite(np.r_[goals.ravel(), region.ravel(), definition['timeout_s']]).all()
                or np.any(region[:, 0] >= region[:, 1]) or definition['timeout_s'] <= 0):
            raise ValueError('Finite goals, ordered return region and positive timeout required')
        self.timings = dict(observed_clear_duration_s=.30, maximum_observation_gap_s=.021,
                            lift_retention_s=.15, shared_support_s=.15, receiver_only_s=.15,
                            placement_stable_s=.30, all_cart_stable_s=.5, retreat_stable_s=.30)
        unknown = set(definition.get('thresholds', {})) - set(self.timings)
        if unknown:
            raise ValueError('Unknown temporal thresholds: ' + str(sorted(unknown)))
        self.timings.update(definition.get('thresholds', {}))
        if not np.isfinite(list(self.timings.values())).all() or min(self.timings.values()) <= 0:
            raise ValueError('Positive finite evidence durations required')
        self.index = 0
        self.started = self.episode_start = self.last_time = None
        self.events, self.completed = [], []
        self.failure = None
        self.initial = {}
        self.seen_lift = {n: False for n in TARGETS}
        self.shared = {n: False for n in TARGETS}
        self.right_only = {n: False for n in TARGETS}
        self.return_contact = self.return_origin = None
        self.returned = self.authorized = False
        self.clear_gate = ClearanceGate(self.timings['observed_clear_duration_s'], self.timings['maximum_observation_gap_s'])
        self.since = {}

    @property
    def stage(self):
        return STAGES[self.index][0]

    @property
    def target(self):
        return STAGES[self.index][1]

    def _advance(self, t):
        self.completed.append(self.stage)
        self.events.append(dict(time_s=t, event='subtask_completed', subtask=self.stage))
        self.index += 1
        self.started = t
        self.since.clear()
        self.authorized = False
        self.clear_gate = ClearanceGate(self.timings['observed_clear_duration_s'], self.timings['maximum_observation_gap_s'])

    def _sustained(self, key, condition, t, duration=None):
        duration = self.timings['placement_stable_s'] if duration is None else duration
        if not condition:
            self.since.pop(key, None)
            return False
        self.since.setdefault(key, t)
        return t - self.since[key] >= duration - 1e-8

    @staticmethod
    def _opposition(hand):
        f = hand['finger_force_n']
        return f['thumb'] >= .1 and sum(f[k] for k in FINGERS[1:]) >= .2

    @staticmethod
    def _released(item):
        return sum(sum(h['finger_force_n'].values()) for h in item['hands'].values()) < .02

    def _placed(self, name, item):
        goal = np.array(self.definition['goals'][name])
        return ('fixture_cart_top' in item['support_geoms']
                and item['linear_speed_m_s'] < .03 and item['tilt_deg'] < 5
                and self._released(item)
                and np.linalg.norm(np.array(item['position'])[:2] - goal[:2]) < .025)

    @staticmethod
    def _validate(observation):
        values = [observation['time_s'], observation['active_item_displacement_m']]
        for n in TARGETS:
            item = observation['objects'][n]
            if len(item['position']) != 3 or item['mass_kg'] <= 0:
                raise ValueError('Invalid object pose or mass')
            values.extend(item['position'])
            values.extend(item[k] for k in ('mass_kg', 'tilt_deg', 'linear_speed_m_s', 'human_contact_force_n'))
            if any(item[k] < 0 for k in ('linear_speed_m_s', 'human_contact_force_n')):
                raise ValueError('Negative magnitude')
            for side in ('left', 'right'):
                hand = item['hands'][side]
                f = [hand['finger_force_n'][k] for k in FINGERS]
                if min(f) < 0:
                    raise ValueError('Negative normal force')
                values.extend(f + [hand['upward_force_n']])
            if not isinstance(item['support_geoms'], list) or not isinstance(item['supported_on_table'], (bool, np.bool_)):
                raise ValueError('Measured support required')
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite measurement')
        if not isinstance(observation['path_access'], dict) or not isinstance(observation['robot_clear_of_collection_workspace'], (bool, np.bool_)):
            raise ValueError('Path observations and measured retreat required')

    def update(self, observation):
        if self.failure or self.stage == 'done':
            return self.status(self.failure or 'completed', False)
        try:
            self._validate(observation)
        except (ValueError, KeyError, TypeError):
            self.failure = 'invalid_observation'
            return self.status(self.failure, False)
        t, items = float(observation['time_s']), observation['objects']
        if self.episode_start is None:
            self.started = self.episode_start = t
            self.initial = {n: np.array(items[n]['position']) for n in TARGETS}
            self.return_origin = self.initial['later_plate'].copy()
            # A component whose cup starts on the cart is never a full-task reset.
            if any('fixture_cart_top' in items[n]['support_geoms'] or
                   np.linalg.norm(self.initial[n][:2] - np.array(self.definition['goals'][n])[:2]) < .04
                   for n in TARGETS):
                self.failure = 'invalid_full_task_reset:pre_staged_target'
                return self.status(self.failure, False)
        if self.last_time is not None and not 0 < t - self.last_time <= self.timings['maximum_observation_gap_s']:
            self.since.clear()
            self.clear_gate = ClearanceGate(self.timings['observed_clear_duration_s'], self.timings['maximum_observation_gap_s'])
            self.authorized = False
            self.last_time = t
            return self.status('stale_or_missing_observation', False)
        self.last_time = t
        if observation['forbidden_contacts']:
            self.failure = 'forbidden_contact'
        elif observation['active_item_displacement_m'] > .005:
            self.failure = 'active_tableware_disturbed'
        elif t - self.episode_start > self.definition['timeout_s']:
            self.failure = 'task_timeout'
        # Premature robot contact with another batch cannot be hidden by labels.
        elif any(not self._released(items[n]) for n in TARGETS if n != self.target):
            self.failure = 'out_of_order_object_contact'
        if self.failure:
            return self.status(self.failure, False)
        reason, permission = 'observe', False
        if self.stage == 'survey':
            self._advance(t)
            reason = 'survey_complete'
        elif self.stage.startswith('collect_'):
            name, item = self.target, items[self.target]
            access = observation['path_access'].get(name)
            try:
                valid = (isinstance(access, dict) and isinstance(access.get('occupied'), (bool, np.bool_))
                         and np.isfinite(float(access.get('time_s', np.nan)))
                         and abs(float(access['time_s']) - t) < 1e-8)
            except (TypeError, ValueError):
                valid = False
            if valid:
                permission = self.clear_gate.update(access, t)['allowed']
            else:
                self.clear_gate = ClearanceGate(self.timings['observed_clear_duration_s'], self.timings['maximum_observation_gap_s'])
            permission = permission and (name != 'later_plate' or self.returned)
            if not permission:
                if self.authorized:
                    self.events.append(dict(time_s=t, event='pickup_permission_revoked', object=name))
                self.authorized = False
                reason = 'wait_for_observed_path_clearance' if valid else 'missing_or_stale_screened_path'
            else:
                if not self.authorized:
                    self.events.append(dict(time_s=t, event='pickup_authorized', object=name))
                self.authorized = True
                reason = 'start_permitted'
            if not self._released(item) and not self.authorized:
                self.failure = 'contact_without_current_path_clearance:' + name
                return self.status(self.failure, False)
            retained = (item['position'][2] - self.initial[name][2] >= .08
                        and not item['support_geoms'] and item['tilt_deg'] < 12)
            side = 'right' if name == 'returned_cup' else 'left'
            if self._sustained('lift', self.authorized and retained and self._opposition(item['hands'][side]), t, self.timings['lift_retention_s']):
                self.seen_lift[name] = True
            shared = (name != 'returned_cup' and self.seen_lift[name] and retained
                      and all(self._opposition(item['hands'][s]) for s in ('left', 'right'))
                      and item['hands']['right']['upward_force_n'] >= .4 * item['mass_kg'] * 9.81)
            if self._sustained('shared', shared, t, self.timings['shared_support_s']):
                self.shared[name] = True
            right_only = (self.shared[name] and retained and self._opposition(item['hands']['right'])
                          and sum(item['hands']['left']['finger_force_n'].values()) < .02)
            if self._sustained('right_only', right_only, t, self.timings['receiver_only_s']):
                self.right_only[name] = True
            manipulation = self.seen_lift[name] and (name == 'returned_cup' or self.shared[name] and self.right_only[name])
            if self._sustained('placed', manipulation and self._placed(name, item), t):
                self._advance(t)
                reason, permission = 'placed_and_released', False
        elif self.stage == 'reobserve':
            if t > self.started + 1e-8:
                self._advance(t)
                reason = 'scene_reobserved'
        elif self.stage == 'wait_for_human_return':
            item = items['later_plate']
            if item['human_contact_force_n'] > .05:
                self.return_contact = t
            region, pos = self.definition['return_region'], item['position']
            inside = all(region[a][0] <= pos[i] <= region[a][1] for i, a in enumerate(('x', 'y')))
            physical = (self.return_contact is not None and t - self.return_contact <= 3.
                        and np.linalg.norm(np.array(pos)[:2] - self.return_origin[:2]) >= .04
                        and inside and item['human_contact_force_n'] < .02
                        and self._released(item) and item['linear_speed_m_s'] < .03
                        and item['supported_on_table'])
            if self._sustained('returned', physical, t):
                self.returned = True
                self._advance(t)
                reason = 'physical_human_return_verified'
            else:
                reason = 'wait_for_physical_human_return'
        elif self.stage == 'verify_cart':
            if self._sustained('all_placed', all(self._placed(n, items[n]) for n in TARGETS), t, self.timings['all_cart_stable_s']):
                self._advance(t)
                reason = 'all_cart_items_stable'
        elif self.stage == 'retreat':
            if self._sustained('retreated', observation['robot_clear_of_collection_workspace']
                               and all(self._placed(n, items[n]) for n in TARGETS), t, self.timings['retreat_stable_s']):
                self._advance(t)
                reason = 'retreat_verified'
        return self.status(reason, permission)

    def status(self, reason, permission):
        return dict(stage=self.stage, target=self.target, completed_subtasks=list(self.completed),
                    progress=len(self.completed) / (len(STAGES) - 1),
                    permission_to_start=bool(permission and not self.failure),
                    hold_requested=bool(not permission and self.stage.startswith('collect_')),
                    reason=reason, failure=self.failure,
                    task_success=bool(self.stage == 'done' and not self.failure),
                    second_plate_return_verified=self.returned)
