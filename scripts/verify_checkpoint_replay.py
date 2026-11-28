"""Fresh control replay of a local repair from its exact cached integration state."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1]


def verify(out):
    out=Path(out).resolve();report=json.loads((out/'report.json').read_text());execution=json.loads((out/'execution.json').read_text())
    if not report['local_segment_passed']:raise ValueError('Local segment failed')
    for name,digest in report['artifact_sha256'].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed input '+name)
    for name,digest in json.loads((out/'source_sha256.json').read_text()).items():
        if hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed archived runtime '+name)
    checkpoint=ROOT/execution['checkpoint']
    if json.loads((checkpoint/'manifest.json').read_text())!=execution['checkpoint_manifest']:raise ValueError('Changed source checkpoint')
    sys.path.insert(0,str(out/'source/runtime'))
    from hri_benchmark.checkpoints import restore_checkpoint
    from hri_benchmark.bimanual_plate import JointPlateSequence
    spec=importlib.util.spec_from_file_location('archived_local_trial',out/'source/h103_bimanual_trial.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    env,_=module.setup(out,False,True);policy=JointPlateSequence(json.loads((out/'turn_plan.json').read_text()))
    restore_checkpoint(checkpoint,env,policy,allow_suffix_edit=True);d=env.data;start=float(d.time);tick=env.tick
    actions=json.loads((out/'actions.json').read_text());errors={k:0. for k in ('time','qpos','qvel','ctrl','mocap_pos','mocap_quat')}
    def compare(expected):
        for k,value in expected.items():
            error=float(np.max(abs(np.asarray(getattr(d,k))-value),initial=0))
            if not np.isfinite(error):raise ValueError('Nonfinite state')
            errors[k]=max(errors[k],error)
    with h5py.File(out/'trajectory.h5')as f:
        if len(actions)!=len(f['time']):raise ValueError('Missing command/state pairs')
        for i,action in enumerate(actions):
            compare({k:f['ctrl_before_command'if k=='ctrl'else k][i]for k in errors});env.step(action)
            if i%100==0:print('REPLAY',round(d.time,2),'maximum error',max(errors.values()),flush=True)
        compare({k:f['terminal_'+k][()]for k in errors})
    result=dict(passed=max(errors.values())<1e-9,scope='Fresh local physics replay from exact archived checkpoint; not a from-reset episode',commands=len(actions),physics_steps=env.tick-tick,start_time_s=start,end_time_s=float(d.time),maximum_errors=errors,checkpoint=execution['checkpoint'],checkpoint_manifest=execution['checkpoint_manifest'],artifact_sha256=report['artifact_sha256'],archived_runtime_verified=True,full_task_success=False)
    (out/'replay_report.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('episode');args=p.parse_args();raise SystemExit(0 if verify(args.episode)['passed']else 1)
