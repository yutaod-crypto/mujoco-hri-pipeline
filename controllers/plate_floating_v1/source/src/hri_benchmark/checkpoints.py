"""Exact local repair checkpoints for the deterministic anchored H1-03 adapter.

Checkpoint continuation is development evidence, never a from-reset episode.
Only data formats are loaded (JSON/NPZ); no pickled executable objects.
"""
from copy import deepcopy
import hashlib,json
from pathlib import Path
import mujoco
import numpy as np
from .workspace_occupancy import ClearanceGate
from .bimanual_plate import SustainedEvidence

ENV_FIELDS=('tick','previous','arm_commands','arm_velocity','ik_reference_targets','orientation','last_palm','last_arm_qvel','last_hand_qvel','last_arm_acc','last_ctrl','last_ctrl_v','waist_command','waist_velocity','torso_commands','torso_velocities','initial_dishes','last_ik')
METER_FIELDS=('regions','previous','samples','total_normal_impulse_ns','peak_total_normal_force_n','active_duration_s')
DERIVED_CONTROLLER_FIELDS={'cart_clearance','right_collision_geoms'}


def encode(value):
    if isinstance(value,np.ndarray):return {'_ndarray':value.tolist(),'dtype':str(value.dtype)}
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,(ClearanceGate,SustainedEvidence)):
        return {'_state_class':type(value).__name__,'state':encode(vars(value))}
    if isinstance(value,dict):return {str(k):encode(v)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v)for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported checkpoint state: '+type(value).__name__)


def decode(value):
    if isinstance(value,list):return [decode(v)for v in value]
    if isinstance(value,dict):
        if '_ndarray'in value:return np.asarray(value['_ndarray'],dtype=value['dtype'])
        if '_state_class'in value:
            classes={'ClearanceGate':ClearanceGate,'SustainedEvidence':SustainedEvidence}
            item=classes[value['_state_class']]();item.__dict__.update(decode(value['state']));return item
        return {k:decode(v)for k,v in value.items()}
    return value


def digest(value):return hashlib.sha256(json.dumps(encode(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def model_digest(model):
    buffer=np.zeros(mujoco.mj_sizeModel(model),dtype=np.uint8);mujoco.mj_saveModel(model,buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def save_checkpoint(path,env,controller,provenance):
    if env.grasp_monitor is not None or type(env.clock).__name__!='HumanClock':raise ValueError('Checkpoint adapter supports deterministic H1-03 actors only')
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    spec=int(mujoco.mjtState.mjSTATE_INTEGRATION);state=np.zeros(mujoco.mj_stateSize(env.model,spec));mujoco.mj_getState(env.model,env.data,state,spec)
    np.savez_compressed(path/'physics.npz',integration=state)
    policy={k:v for k,v in vars(controller).items()if k not in DERIVED_CONTROLLER_FIELDS}
    payload=dict(schema='hri-local-repair-v1',mujoco_version=mujoco.__version__,model_sha256=model_digest(env.model),scene_spec_sha256=digest(env.shared_spec),state_spec=spec,time_s=float(env.data.time),controller_plan_sha256=digest(controller.plan),env={k:deepcopy(getattr(env,k))for k in ENV_FIELDS if hasattr(env,k)},hands={s:{k:deepcopy(getattr(h,k))for k in ('command','velocity')}for s,h in env.hand.items()},clock=deepcopy(vars(env.clock)),contact_meter={k:deepcopy(getattr(env.contact_meter,k))for k in METER_FIELDS},controller=policy,provenance=provenance,evidence_scope='checkpoint diagnostic; not a from-reset demonstration',full_task_success=False)
    (path/'state.json').write_text(json.dumps(encode(payload),indent=2,allow_nan=False))
    files={n:hashlib.sha256((path/n).read_bytes()).hexdigest()for n in ('physics.npz','state.json')};(path/'manifest.json').write_text(json.dumps(files,indent=2))
    return path


def compatible_suffix(old,new,index):
    # Global grasp/model assumptions remain fixed. Changed past/current phases
    # require an earlier checkpoint, even if their endpoint happens to match.
    # Admission annotations are not read by JointPlateSequence. They may bind a
    # new future-path design without changing the already replayed prefix.
    metadata={'phases','path','motion_design','motion_quality_gate'}
    if digest({k:v for k,v in old.items()if k not in metadata})!=digest({k:v for k,v in new.items()if k not in metadata}):return False
    old_prefix=old['phases'][:index+1];new_prefix=new['phases'][:index+1]
    if digest(old_prefix)!=digest(new_prefix):return False
    names={p['name']for p in old_prefix}
    return digest([r for r in old['path']if r['phase']in names])==digest([r for r in new['path']if r['phase']in names])


def restore_checkpoint(path,env,controller,allow_suffix_edit=False):
    path=Path(path)
    for name,expected in json.loads((path/'manifest.json').read_text()).items():
        if name not in ('physics.npz','state.json')or hashlib.sha256((path/name).read_bytes()).hexdigest()!=expected:raise ValueError('Changed checkpoint: '+name)
    payload=decode(json.loads((path/'state.json').read_text()))
    if payload['schema']!='hri-local-repair-v1'or payload['mujoco_version']!=mujoco.__version__:raise ValueError('Incompatible checkpoint schema or MuJoCo version')
    if payload['model_sha256']!=model_digest(env.model):raise ValueError('Changed model invalidates checkpoint')
    expected_scene=payload.get('scene_spec_sha256')
    if expected_scene is None:
        # One-time compatibility for the cache built by the initial v1 writer.
        # Its original episode and config are already cryptographically bound.
        from .scene import ROOT
        provenance=payload['provenance'];parent=(ROOT/provenance['source_episode']).resolve()
        if not parent.is_relative_to(ROOT.resolve()):raise ValueError('Invalid checkpoint parent')
        raw=(parent/'scene.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=provenance['source_artifact_sha256']['scene.json']:raise ValueError('Changed checkpoint parent scene')
        original=json.loads(raw);original['robot_reset_arm_rad']=payload['controller']['plan']['reset_arm'];original['robot_reset_hand_rad']=payload['controller']['plan']['path'][0]['hands'];expected_scene=digest(original)
    if expected_scene!=digest(env.shared_spec):raise ValueError('Changed scene or human motion invalidates checkpoint')
    plan_changed=payload['controller_plan_sha256']!=digest(controller.plan)
    if plan_changed and not(allow_suffix_edit and compatible_suffix(payload['controller']['plan'],controller.plan,payload['controller']['index'])):raise ValueError('Changed trajectory requires an earlier checkpoint; only future phases with unchanged shared assumptions can be reused')
    if set(payload['env'])!={k for k in ENV_FIELDS if hasattr(env,k)}:raise ValueError('Incompatible environment state fields')
    replacement={k:deepcopy(getattr(controller,k))for k in ('plan','paths','base')} if plan_changed else {}
    with np.load(path/'physics.npz',allow_pickle=False)as f:state=f['integration'].copy()
    spec=payload['state_spec']
    if spec!=int(mujoco.mjtState.mjSTATE_INTEGRATION)or state.shape!=(mujoco.mj_stateSize(env.model,spec),)or not np.isfinite(state).all():raise ValueError('Invalid integration state')
    mujoco.mj_setState(env.model,env.data,state,spec);mujoco.mj_forward(env.model,env.data)
    # Forward computes derived fields; restore integration values including warmstart.
    mujoco.mj_setState(env.model,env.data,state,spec)
    for k,v in payload['env'].items():setattr(env,k,deepcopy(v))
    for s,values in payload['hands'].items():
        for k,v in values.items():setattr(env.hand[s],k,deepcopy(v))
    env.clock.__dict__.update(payload['clock'])
    for k,v in payload['contact_meter'].items():setattr(env.contact_meter,k,deepcopy(v))
    controller.__dict__.clear();controller.__dict__.update(payload['controller']);controller.__dict__.update(replacement);env.audit_rows=[]
    return payload
