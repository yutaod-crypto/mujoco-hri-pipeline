"""Independent, fixed physical admission checks for H1-03 manipulation components."""
from pathlib import Path
import gzip,hashlib,json
import h5py,mujoco,numpy as np
from .observations import category
from .dining_env import DESTINATIONS

VERSION='h103_component_v2'
LIMITS=dict(min_lift_m=.08,max_tilt_deg=20.,min_finger_force_n=.05,max_finger_force_n=30.,max_active_displacement_m=.005,max_arm_speed_rad_s=1.5,max_hand_speed_rad_s=3.,cart_speed_m_s=.02,cart_angular_speed_rad_s=.1,cart_xy_error_m=.035)

def evaluate(out,exception=None):
    out=Path(out);spec=json.loads((out/'execution.json').read_text());case=spec['case']
    with gzip.open(out/'physics_audit.jsonl.gz','rt') as f:audits=[json.loads(x) for x in f]
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
    with h5py.File(out/'trajectory.h5') as f:
        for key,source in [('qpos','qpos'),('qvel','qvel'),('ctrl','ctrl_before_command'),('mocap_pos','mocap_pos'),('mocap_quat','mocap_quat')]:getattr(d,key)[:]=f[source][0]
        duration=float(f['terminal_time'][()]);states=len(f['time'])
    mujoco.mj_forward(m,d);obj=m.body('dish_returned_'+case['kind']).id;reset_bad=[]
    for c in d.contact:
        gids=[int(c.geom1),int(c.geom2)];bids=m.geom_bodyid[gids]
        names=[m.geom(g).name or '' for g in gids];cats=[category(m.body(int(b)).name if b else names[i]) for i,b in enumerate(bids)]
        target_bad=obj in bids and c.dist<-.0005
        forbidden='robot' in cats and ('human' in cats or 'fixture' in cats and 'floor' not in names) and c.dist<-.0001
        if target_bad or forbidden:reset_bad.append(dict(geoms=names,distance_m=float(c.dist)))
    hold=[x['target_measurement'] for x in audits if 6.05<=x['contact_state_time']<=6.35]
    forbidden=[dict(time=x['contact_state_time'],**c) for x in audits for c in x['target_measurement']['forbidden_contacts']]
    retained=lambda x:x['lift_m']>LIMITS['min_lift_m'] and not x['support_geoms'] and x['finger_force_n']['thumb']>LIMITS['min_finger_force_n'] and sum(v>LIMITS['min_finger_force_n'] for v in x['finger_force_n'].values())>=2
    peak_force=max((max(x['target_measurement']['finger_force_n'].values()) for x in audits),default=0.)
    complete=bool(audits) and len(audits)==states*20 and np.allclose(np.diff([0.]+[x['time'] for x in audits]),.001,atol=1e-9,rtol=0) and abs(duration-len(audits)*.001)<1e-8
    checks=dict(valid_reset=not reset_bad,physics_completed=exception is None and complete,unsupported_retention=len(hold)>=299 and all(retained(x) for x in hold),upright_carry=bool(hold) and max(x['tilt_deg'] for x in hold)<LIMITS['max_tilt_deg'],robot_human_fixture_clearance=not forbidden,active_items_undisturbed=bool(audits) and max(x['target_measurement']['protected_displacement_m'] for x in audits)<LIMITS['max_active_displacement_m'],grasp_force_bounded=peak_force<=LIMITS['max_finger_force_n'],arm_speed_bounded=bool(audits) and max(x['arm_speed_max'] for x in audits)<=LIMITS['max_arm_speed_rad_s'],hand_speed_bounded=bool(audits) and max(x['hand_speed_max'] for x in audits)<=LIMITS['max_hand_speed_rad_s'])
    if case.get('place'):
        carried=[x['target_measurement'] for x in audits if 6.4<=x['contact_state_time']<=9.15]
        terminal=[x['target_measurement'] for x in audits if x['contact_state_time']>=14.5]
        dest=np.asarray(DESTINATIONS['cup' if case['kind']=='cup' else 'plates'])
        checks.update(transport_retention=bool(carried) and all(retained(x) and x['tilt_deg']<LIMITS['max_tilt_deg'] for x in carried),stable_cart_release=len(terminal)>=499 and all('fixture_cart_top' in x['support_geoms'] and x['linear_speed_m_s']<LIMITS['cart_speed_m_s'] and x['angular_speed_rad_s']<LIMITS['cart_angular_speed_rad_s'] and x['tilt_deg']<LIMITS['max_tilt_deg'] and sum(x['finger_force_n'].values())<.05 and np.linalg.norm(np.array(x['position'])[:2]-dest[:2])<LIMITS['cart_xy_error_m'] for x in terminal))
    checks={k:bool(v) for k,v in checks.items()}
    report=dict(evaluator_version=VERSION,evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limits=LIMITS,task_id='H1-03',scope='robot_manipulation_component',full_task_success=False,component_passed=all(checks.values()),checks=checks,exception=exception,case=case,candidate_id=spec['candidate']['id'],effort_n=spec['effort_n'],duration_s=duration,reset_penetrations=reset_bad,forbidden_contacts=forbidden[:20],forbidden_contact_count=len(forbidden),max_lift_m=max((x['target_measurement']['lift_m'] for x in audits),default=0.),hold_min_lift_m=min((x['lift_m'] for x in hold),default=0.),hold_max_tilt_deg=max((x['tilt_deg'] for x in hold),default=0.),peak_finger_force_n=peak_force,contact_audit_hz=1000,human_review='pending',fresh_replay='pending',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','actions.json','physics_audit.jsonl.gz')})
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report
