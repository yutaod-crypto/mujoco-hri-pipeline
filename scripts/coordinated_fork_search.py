"""Bounded grasp/receiver search, followed by independent full-rollout admission."""
import json
import time
import subprocess
from hri_benchmark.scene import ROOT
from hri_benchmark.object_plan import screen_configuration


def search(spec, verify, report_path=None):
    from fork_handover import prepare, setup, run
    request = spec['planning']
    report_path = report_path or ROOT/'plans'/('search_'+str(time.time_ns())+'.json')
    report_path.parent.mkdir(parents=True,exist_ok=True)
    if report_path.exists():raise ValueError('Refusing to overwrite a search record')
    report = dict(schema_version=1,request=request,candidates=[],physics_attempts=[],selected=None,
                  scope='Finite calibrated grasp library and nearby receiving poses; no global optimality claim')
    def save():report_path.write_text(json.dumps(report,indent=2)+'\n')
    feasible=[]
    for index in request['grasp_indices']:
        for offset in request['handover_offsets_m']:
            selection=dict(candidate_index=index,handover_offset_m=offset)
            row=dict(selection=selection)
            try:
                episode=prepare(ROOT/spec['candidate_file'],index,receiver_file=ROOT/spec['receiver_file'],
                                seconds=spec['seconds'],planning=request,selection=selection)
                row['episode']=str(episode.relative_to(ROOT))
                cfg=json.loads((episode/'execution.json').read_text())
                screen=screen_configuration(setup(episode/'scene.xml',cfg),cfg['candidate'])
                (episode/'preflight.json').write_text(json.dumps(screen,indent=2))
                row['preflight']=screen
                # Joint travel with a small penalty for changing the calibrated receiving pose.
                row['score']=screen['robot_joint_path_travel_rad']+10*sum(x*x for x in offset)**.5
                if screen['passed']:feasible.append((row['score'],episode,selection))
            except (ValueError,RuntimeError) as exc:row['rejection']=str(exc)
            report['candidates'].append(row);save()
            print(json.dumps(dict(preflight=selection,passed=row.get('preflight',{}).get('passed',False),rejection=row.get('rejection'))),flush=True)
    for _,episode,selection in sorted(feasible,key=lambda x:x[0])[:request['max_physics_attempts']]:
        attempt=dict(episode=str(episode.relative_to(ROOT)),selection=selection,passed=False)
        try:
            run(ROOT/spec['candidate_file'],prepared=episode,seconds=spec['seconds'])
            (episode/'task_definition.json').write_text(json.dumps(spec,indent=2))
            (episode/'role.json').write_text(json.dumps(dict(role='oracle_forecast',not_execution=True)))
            attempt['passed']=bool(verify(episode,False))
        except (ValueError,RuntimeError,OSError) as exc:attempt['error']=repr(exc)
        # subprocess audit failures are failures of this proposal, with archived evidence.
        except subprocess.CalledProcessError as exc:attempt['error']=str(exc)
        report['physics_attempts'].append(attempt)
        if attempt['passed']:
            report['selected']=attempt;save()
            (episode/'search_record.json').write_text(json.dumps(dict(report=str(report_path.relative_to(ROOT))),indent=2))
            return episode
        save()
    raise ValueError('No verified proposal within the declared search budget; see '+str(report_path))
