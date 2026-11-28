"""Replay issued torques from a complete floating-reach integration checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np


def replay(study, name, checkpoint_time=None):
    study = Path(study)
    episode = study / name
    report = json.loads((episode / 'report.json').read_text())
    scene = study / 'scene.xml'
    if hashlib.sha256(scene.read_bytes()).hexdigest() != report['scene_sha256']:
        raise ValueError('Scene changed since collection')
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_setState(m, d, np.load(episode / 'reset.npz')['integration'],
                      mujoco.mjtState.mjSTATE_INTEGRATION)
    errors = dict(qpos=0., qvel=0., time=0.)
    steps = 0
    checkpoint = None
    if checkpoint_time is not None and not 0 <= checkpoint_time < report['duration_s']:
        raise ValueError('Checkpoint time must lie within the recorded episode')
    with h5py.File(episode / 'trajectory.h5') as f:
        for i, t in enumerate(f['time']):
            mujoco.mj_forward(m, d)
            for key in ('qpos', 'qvel'):
                errors[key] = max(errors[key], float(np.max(abs(getattr(d, key) - f[key][i]))))
            errors['time'] = max(errors['time'], abs(float(d.time - t)))
            if checkpoint_time is not None and checkpoint is None and d.time >= checkpoint_time-1e-8:
                if any(e>1e-10 for e in errors.values()):
                    raise ValueError('Replay diverged before checkpoint')
                spec=mujoco.mjtState.mjSTATE_INTEGRATION
                state=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,state,spec)
                checkpoint=episode/f'checkpoint_{i:05d}.npz'
                np.savez(checkpoint,integration=state,qpos=d.qpos,qvel=d.qvel,time=d.time,
                         scene_sha256=report['scene_sha256'])
            d.ctrl[:] = f['ctrl'][i]
            # A failed final command can have fewer than ten physics steps.
            count = min(round(.01 / m.opt.timestep), report['physics_steps'] - steps)
            for _ in range(count):
                mujoco.mj_step(m, d)
            steps += count
            if i % 200 == 0:
                print('REPLAY', i, errors, flush=True)
        for key in ('qpos', 'qvel'):
            errors[key] = max(errors[key], float(np.max(abs(getattr(d, key) - f['terminal_' + key][:]))))
    result = dict(passed=all(e <= 1e-10 for e in errors.values()) and steps == report['physics_steps'],
                  maximum_errors=errors, physics_steps=steps, commands=report['commands'],
                  checkpoint='mjSTATE_INTEGRATION', state_injection_after_reset=False,
                  source_scene_sha256=report['scene_sha256'],
                  trajectory_sha256=hashlib.sha256((episode/'trajectory.h5').read_bytes()).hexdigest(),
                  reset_sha256=hashlib.sha256((episode/'reset.npz').read_bytes()).hexdigest())
    if checkpoint is not None:result['exported_checkpoint']=checkpoint.name
    (episode/'replay_report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', type=Path)
    p.add_argument('name')
    p.add_argument('--checkpoint-time',type=float)
    a = p.parse_args()
    raise SystemExit(0 if replay(a.study, a.name, a.checkpoint_time)['passed'] else 2)
