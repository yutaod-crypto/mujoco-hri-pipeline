from copy import deepcopy
import json
import numpy as np
from hri_benchmark.scene import ROOT
from hri_benchmark.clearing_task import ClearingTask, TARGETS, STAGES, FINGERS

DEFINITION = json.loads((ROOT/'tasks/h103_long_horizon_v1.json').read_text())


def hand(gripping=False):
    return dict(finger_force_n={f: (.4 if gripping and f in ('thumb','index','middle') else 0.) for f in FINGERS}, upward_force_n=.8 if gripping else 0.)


class Trace:
    def __init__(self):
        self.task = ClearingTask(DEFINITION)
        self.row = dict(time_s=-.02, objects={}, forbidden_contacts=[], active_item_displacement_m=0., path_access={}, robot_clear_of_collection_workspace=False)
        for n, pos in zip(TARGETS, ([.74,-.215,.761],[.46,.02,.761],[.75,.1,.761])):
            self.row['objects'][n] = dict(position=list(pos), mass_kg=.1, tilt_deg=0., linear_speed_m_s=0., hands={s:hand() for s in ('left','right')}, human_contact_force_n=0., support_geoms=['fixture_dining_top'], supported_on_table=True)
        self.blocked = set()
        self.result = None

    def step(self, count=1):
        for _ in range(count):
            self.row['time_s'] = round(self.row['time_s']+.02, 8)
            self.row['path_access'] = {n:dict(time_s=self.row['time_s'],occupied=n in self.blocked) for n in TARGETS}
            self.result = self.task.update(deepcopy(self.row))
        return self.result

    def collect(self, name):
        assert self.task.target == name
        self.step(17)
        assert self.result['permission_to_start']
        item = self.row['objects'][name]
        item['position'][2] = .9
        item['support_geoms'] = []
        item['supported_on_table'] = False
        item['hands']['right' if name=='returned_cup' else 'left'] = hand(True)
        self.step(10)
        if name != 'returned_cup':
            item['hands']['right'] = hand(True)
            self.step(10)
            item['hands']['left'] = hand()
            self.step(10)
        item['position'] = list(DEFINITION['goals'][name])
        item['support_geoms'] = ['fixture_cart_top']
        item['hands'] = {s:hand() for s in ('left','right')}
        self.step(17)
        assert not self.result['failure'], self.result


def test_entire_ordered_evidence_trace_needs_two_batches_and_retreat():
    # Synthetic evaluator regression only, not a physical robot demonstration.
    x=Trace();x.step();x.collect('returned_cup');x.collect('returned_plate');x.step()
    assert x.task.stage=='wait_for_human_return'
    item=x.row['objects']['later_plate'];item['human_contact_force_n']=.8;x.step()
    item['position']=[.46,.02,.761];x.step(4)
    item['human_contact_force_n']=0.;x.step(17)
    assert x.task.stage=='collect_second_plate' and x.task.returned
    x.collect('later_plate');x.step(30)
    assert x.task.stage=='retreat' and not x.result['task_success']
    x.row['robot_clear_of_collection_workspace']=True;x.step(17)
    assert x.result['task_success']
    assert x.result['completed_subtasks']==[s for s,_ in STAGES[:-1]]


def test_staging_on_cart_or_one_frame_lift_cannot_complete_collection():
    x=Trace();item=x.row['objects']['returned_cup'];item['position']=DEFINITION['goals']['returned_cup'];item['support_geoms']=['fixture_cart_top']
    assert 'pre_staged' in x.step()['failure']
    x=Trace();x.step(18);item=x.row['objects']['returned_cup'];item['position'][2]=.9;item['support_geoms']=[];item['hands']['right']=hand(True);x.step()
    item['position']=DEFINITION['goals']['returned_cup'];item['support_geoms']=['fixture_cart_top'];item['hands']['right']=hand();x.step(40)
    assert not x.task.seen_lift['returned_cup'] and x.task.stage=='collect_cup'


def test_reentry_revokes_permission_and_contact_after_reentry_fails():
    x=Trace();x.step(18);assert x.result['permission_to_start']
    x.blocked.add('returned_cup');assert not x.step()['permission_to_start']
    assert x.result['hold_requested']
    x.row['objects']['returned_cup']['hands']['right']=hand(True)
    assert x.step()['failure']=='contact_without_current_path_clearance:returned_cup'


def test_future_batch_contact_stale_samples_and_invalid_forces_fail_closed():
    x=Trace();x.step();x.row['objects']['later_plate']['hands']['left']=hand(True)
    assert x.step()['failure']=='out_of_order_object_contact'
    x=Trace();x.step(18);assert x.result['permission_to_start']
    x.row['time_s']+=.5;assert not x.task.update(x.row)['permission_to_start']
    x.step(15);assert not x.result['permission_to_start']
    x=Trace();x.row['objects']['returned_cup']['hands']['right']['upward_force_n']=float('nan')
    assert x.step()['failure']=='invalid_observation'


def test_second_batch_cannot_start_from_location_or_elapsed_time_only():
    x=Trace();x.step();x.collect('returned_cup');x.collect('returned_plate');x.step()
    item=x.row['objects']['later_plate'];item['position']=[.46,.02,.761];x.step(70)
    assert x.task.stage=='wait_for_human_return' and not x.task.returned
    item['human_contact_force_n']=.5;x.step();item['human_contact_force_n']=0.;item['supported_on_table']=False;x.step(20)
    assert x.task.stage=='wait_for_human_return'


def test_shared_contact_requires_load_and_sustained_right_only_retention():
    x=Trace();x.step();x.collect('returned_cup');x.step(17)
    item=x.row['objects']['returned_plate'];item['position'][2]=.9;item['support_geoms']=[];item['hands']['left']=hand(True);x.step(10)
    item['hands']['right']=hand(True);item['hands']['right']['upward_force_n']=0.;x.step(20)
    assert x.task.seen_lift['returned_plate'] and not x.task.shared['returned_plate']
    item['hands']['right']['upward_force_n']=.8;x.step(10);assert x.task.shared['returned_plate']
    item['hands']['left']=hand();x.step();item['position']=DEFINITION['goals']['returned_plate'];item['support_geoms']=['fixture_cart_top'];item['hands']['right']=hand();x.step(20)
    assert not x.task.right_only['returned_plate'] and x.task.stage=='collect_first_plate'
