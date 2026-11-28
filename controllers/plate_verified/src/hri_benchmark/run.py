"""Collect aligned physics state/control data and retain every attempt."""
import argparse
import hashlib
import json
import time
import shutil
from pathlib import Path
import h5py
import mujoco
import numpy as np
from .scene import ROOT, reset_config, build_scene
from .environment import Environment, Policy, CONTROL_DT, SUBSTEPS

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

def state(env):
    out=np.zeros(mujoco.mj_stateSize(env.model,STATE_SPEC))
    mujoco.mj_getState(env.model,env.data,out,STATE_SPEC)
    return out

def collect(seed=0, condition="normal", mode="reactive", seconds=26, out=None):
    config=reset_config(seed,condition)
    if out is None:
        out=ROOT/"demonstrations"/(time.strftime("%Y%m%d_%H%M%S")+f"_{time.time_ns()%1000000:06d}_{condition}_{mode}_{seed}")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    snapshots=out/"source";snapshots.mkdir()
    for source in Path(__file__).parent.glob("*.py"):shutil.copy2(source,snapshots/source.name)
    xml=build_scene(config,out/"scene.xml")
    env=Environment(xml,config);m,d=env.model,env.data;policy=Policy(mode)
    # Settle + align with a reachable home before starting the recorded task.
    for _ in range(120):
        ctrl=d.ctrl.copy();q=env.ik(policy.home)
        ctrl[env.arm_act]+=np.clip(q-ctrl[env.arm_act],-.025,.025)
        env.step(ctrl)
    d.time=0;env.set_human(0);mujoco.mj_forward(m,d)
    initial_eq=m.eq_data.copy()
    command_xyz=env.observation()["ee"].copy()
    rows={k:[] for k in ("state","qpos","qvel","ctrl","actuator_force","eq_active","eq_data","mocap_pos","mocap_quat","ee","human_hand","objects","stage","contacts","max_contact_force","other_robot_contacts")}
    intrusion_frames=0;stop_reason="time_budget";exception=None
    for _ in range(round(seconds/CONTROL_DT)):
        obs=env.observation();target,event=policy.act(obs)
        if event:env.assist(*event)
        delta=target-command_xyz
        command_xyz+=delta*min(1.,.004/max(np.linalg.norm(delta),1e-12))
        ctrl=d.ctrl.copy();q=env.ik(command_xyz)
        ctrl[env.arm_act]+=np.clip(q-ctrl[env.arm_act],-.025,.025)
        for key,value in {"state":state(env),"qpos":d.qpos.copy(),"qvel":d.qvel.copy(),"ctrl":ctrl.copy(),"actuator_force":d.actuator_force.copy(),
                          "eq_active":d.eq_active.copy(),"eq_data":m.eq_data.copy(),
                          "mocap_pos":d.mocap_pos.copy(),"mocap_quat":d.mocap_quat.copy(),
                          "ee":obs["ee"],"human_hand":obs["human_hand"],"objects":obs["objects"],"stage":policy.stage}.items():rows[key].append(value)
        # Geometric coordination rule is reported separately from actual contacts.
        if np.linalg.norm(obs["ee"]-obs["human_hand"])<.16:intrusion_frames+=1
        try:
            contacts,force,other=env.step(ctrl)
        except Exception as exc:
            exception=repr(exc);stop_reason="simulation_exception"
            contacts,force,other=0,0.,0
        rows["contacts"].append(contacts);rows["max_contact_force"].append(force);rows["other_robot_contacts"].append(other)
        if exception:break
    obs=env.observation()
    position_errors=np.linalg.norm(obs["objects"]-np.array(config["slots"]),axis=1)
    speeds=[float(np.linalg.norm(d.qvel[m.joint(f"package_{i}_free").dofadr[0]:m.joint(f"package_{i}_free").dofadr[0]+3])) for i in range(2)]
    placed=[bool(err<.045 and speed<.03) for err,speed in zip(position_errors,speeds)]
    released=not bool(np.any(d.eq_active))
    retreat=bool(np.linalg.norm(obs["ee"]-policy.home)<.035)
    completed=all(placed) and released and retreat and policy.stage=="done" and exception is None
    report={"task_id":"H1-01-coordination-slice-v0","seed":seed,"condition":condition,"policy":mode,
            "human_review":"pending","fidelity":"anchored_g1_kinematic_human_assisted_grasp",
            "full_H1_01_success":False,"physical_dexterous_grasp_validated":False,
            "slice_completion":completed,"safe_slice_completion":completed and not sum(rows["contacts"]) and not intrusion_frames and not sum(rows["other_robot_contacts"]),
            "placed":placed,"released":released,"retreated":retreat,"final_stage":policy.stage,
            "object_position_errors_m":position_errors.tolist(),"object_speeds_m_s":speeds,
            "human_contact_substeps":int(sum(rows["contacts"])),"max_human_contact_force_N":float(max(rows["max_contact_force"],default=0)),
            "other_robot_contact_substeps":int(sum(rows["other_robot_contacts"])),
            "intrusion_frames":intrusion_frames,"wait_seconds":policy.wait_seconds,"events":policy.events,
            "stop_reason":stop_reason,"exception":exception,"duration":float(d.time),"config":config,
            "mujoco_version":mujoco.__version__,"nq":m.nq,"nv":m.nv,"nu":m.nu,
            "model_sha256":hashlib.sha256(xml.read_bytes()).hexdigest(),
            "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    with h5py.File(out/"episode.h5","w") as f:
        f.attrs["schema"]="hri-v0-pre-action-T-plus-terminal";f.attrs["metadata"]=json.dumps(report)
        f.attrs["state_spec"]=int(STATE_SPEC);f.attrs["control_dt"]=CONTROL_DT;f.attrs["substeps"]=SUBSTEPS
        f.create_dataset("model_xml",data=xml.read_text(),dtype=h5py.string_dtype())
        for key,values in rows.items():
            if key=="stage":f.create_dataset(key,data=values,dtype=h5py.string_dtype())
            else:f.create_dataset(key,data=np.asarray(values),compression="gzip")
        f.create_dataset("terminal_state",data=state(env));f.create_dataset("initial_eq_data",data=initial_eq)
        f.create_dataset("joint_names",data=[m.joint(i).name for i in range(m.njnt)],dtype=h5py.string_dtype())
        f.create_dataset("actuator_names",data=[m.actuator(i).name for i in range(m.nu)],dtype=h5py.string_dtype())
        f.create_dataset("joint_qpos_addresses",data=m.jnt_qposadr)
        f.create_dataset("joint_dof_addresses",data=m.jnt_dofadr)
        f.create_dataset("mocap_body_names",data=[m.body(i).name for i in range(m.nbody) if m.body_mocapid[i]>=0],dtype=h5py.string_dtype())
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"path":str(out),**{k:report[k] for k in ("slice_completion","safe_slice_completion","final_stage","human_contact_substeps","intrusion_frames","other_robot_contact_substeps")}}),flush=True)
    return out,report

def replay(folder):
    folder=Path(folder)
    with h5py.File(folder/"episode.h5","r") as f:
        meta=json.loads(f.attrs["metadata"]);env=Environment(folder/"scene.xml",meta["config"])
        spec=mujoco.mjtState(int(f.attrs["state_spec"]))
        mujoco.mj_setState(env.model,env.data,f["state"][0],spec)
        mujoco.mj_forward(env.model,env.data)
        max_error=0.;contact_match=True;exception=None
        for i,ctrl in enumerate(f["ctrl"]):
            # Equality activation is a recorded external action, not a physics state reset.
            env.model.eq_data[:]=f["eq_data"][i];env.data.eq_active[:]=f["eq_active"][i]
            try:
                contacts,force,other=env.step(ctrl)
            except FloatingPointError as exc:
                exception=repr(exc)
                break
            expected=f["state"][i+1] if i+1<len(f["ctrl"]) else f["terminal_state"][:]
            # Next frame may apply a grasp event, so compare physical qpos/qvel independently.
            if i+1<len(f["ctrl"]):
                err=max(np.max(np.abs(env.data.qpos-f["qpos"][i+1])),np.max(np.abs(env.data.qvel-f["qvel"][i+1])))
            else:err=np.max(np.abs(state(env)-expected))
            max_error=max(max_error,float(err));contact_match &= contacts==f["contacts"][i]
    result={"steps":i+1,"max_state_error":max_error,"tolerance":1e-8,"contacts_match":bool(contact_match),"exception":exception,"passed":max_error<1e-8 and bool(contact_match) and exception is None}
    (folder/"replay.json").write_text(json.dumps(result,indent=2)+"\n");print(result)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--condition",choices=["normal","delayed","reentry"],default="normal")
    parser.add_argument("--policy",choices=["reactive","ignore_human"],default="reactive")
    parser.add_argument("--seconds",type=float,default=26);parser.add_argument("--out");parser.add_argument("--replay")
    a=parser.parse_args()
    if a.replay:replay(a.replay)
    else:collect(a.seed,a.condition,a.policy,a.seconds,a.out)

if __name__=="__main__":main()
