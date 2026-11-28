"""Current-state robot sequencing and private, simulation-time human inputs."""
import numpy as np

class HumanClock:
    """Deterministic clip clock. A smooth pause is inserted in its stationary dwell.
    This configuration is recorder/evaluator data, never a policy observation.
    """
    def __init__(self, start_delay=0., dwell_extension=0.):
        if not np.isfinite([start_delay,dwell_extension]).all() or min(start_delay,dwell_extension)<0:
            raise ValueError('Human delays must be finite and nonnegative')
        self.start_delay=float(start_delay);self.dwell_extension=float(dwell_extension)

    def sample(self, simulation_time):
        t=max(0.,float(simulation_time)-self.start_delay)
        clip=t if t<=3 else (3. if t<3+self.dwell_extension else t-self.dwell_extension)
        phase=('waiting' if simulation_time<self.start_delay else 'reach' if clip<2.8 else 'dwell' if clip<5 else 'withdraw' if clip<7.8 else 'rest')
        return clip,phase


class CoordinatedPolicy:
    """Preserve interrupted stage; require measured settling before advancement.
    Deliberately conservative single-workspace yielding, not a motion planner.
    """
    STAGES=(('settle','open',False),('approach','pregrasp',True),
            ('pinch','pinch',True),('release','open',True),('withdraw','open',False))

    def __init__(self, observation, hand_controller, receiving=False):
        palm=observation['bodies']['right_hand_C_MC']
        self.home=np.array(palm['position']);self.quat=palm['quaternion_wxyz']
        self.target=self.home+np.array([.04,0,.03])
        self.qa=hand_controller.qa.copy();self.da=hand_controller.model.jnt_dofadr[hand_controller.jids].copy()
        self.presets={n:hand_controller.preset(n) for n in ('open','pregrasp','pinch')}
        self.receiving=receiving;self.hold_for_receiver=False
        self.index=0;self.last_time=observation['time'];self.ready_time=0.;self.active_time=0.
        self.yielding=False;self.clear_time=0.;self.recovering=False;self.events=[];self.failure=None;self.completed_at=None

    def event(self,t,name,**fields):self.events.append(dict(time=float(t),event=name,**fields))

    def __call__(self,obs):
        t=obs['time'];dt=t-self.last_time
        if dt<0:raise ValueError('Observation time went backwards')
        self.last_time=t
        wrist=obs['bodies']['human_wrist.L'];x=wrist['position'][0]
        if x<.79 and not self.yielding and not self.hold_for_receiver:
            self.yielding=True;self.clear_time=0.;self.ready_time=0.
            self.event(t,'yield_begin',interrupted_stage=self.STAGES[min(self.index,4)][0])
        if self.yielding:
            clear=x>.805 and np.linalg.norm(wrist['linear_velocity_world'])<.03
            self.clear_time=self.clear_time+dt if clear else 0.
            if self.clear_time>=.30:
                self.yielding=False;self.recovering=self.index>0;self.ready_time=0.
                self.event(t,'yield_end',resume_stage=self.STAGES[min(self.index,4)][0])
        complete=self.index>=len(self.STAGES)
        stage='done' if complete else self.STAGES[self.index][0]
        if self.failure:command_phase='failed_hold';target=self.home;hand='open'
        elif self.yielding:command_phase='yield';target=self.home;hand='open'
        elif self.hold_for_receiver:command_phase='hold_for_receiver';target=self.target;hand='pinch'
        elif complete:command_phase='done';target=self.home;hand='open'
        elif self.recovering:
            command_phase='recover_'+stage
            _,preset,away=self.STAGES[self.index];target=self.target if away else self.home
            hand='pregrasp' if away else 'open'
        else:
            command_phase=stage;_,hand,away=self.STAGES[self.index];target=self.target if away else self.home
        palm=obs['bodies']['right_hand_C_MC']
        position_error=float(np.linalg.norm(np.array(palm['position'])-target))
        hand_error=float(np.max(np.abs(np.array(obs['qpos'])[self.qa]-self.presets[hand])))
        palm_speed=float(np.linalg.norm(palm['linear_velocity_world']))
        finger_speed=float(np.max(np.abs(np.array(obs['qvel'])[self.da])))
        ready=position_error<.025 and hand_error<.18 and palm_speed<.08 and finger_speed<.25
        if not self.yielding and not complete and not self.failure and not self.hold_for_receiver:
            self.active_time+=dt
            self.ready_time=self.ready_time+dt if ready else 0.
            if self.ready_time>=.25:
                if self.recovering:
                    self.recovering=False;self.event(t,'recovered',stage=stage)
                elif self.receiving and stage=='pinch':
                    self.hold_for_receiver=True;self.event(t,'robot_hold_for_receiver',hand_pose_only=True)
                else:
                    self.event(t,'stage_complete',stage=stage,position_error_m=position_error,hand_error_rad=hand_error)
                    self.index+=1;self.active_time=0.
                    if self.index==len(self.STAGES):self.completed_at=float(t)
                self.ready_time=0.
            if self.active_time>12:
                self.failure='Measured settling timeout: '+stage;self.event(t,'timeout',stage=stage)
        action={'right':dict(position=target.tolist(),quaternion_wxyz=list(self.quat),hand=hand,contact_guard=True)}
        status=dict(stage=stage,command_phase=command_phase,stage_index=min(self.index,len(self.STAGES)),yielding=self.yielding,
                    position_error_m=position_error,hand_error_rad=hand_error,palm_speed_m_s=palm_speed,
                    finger_speed_rad_s=finger_speed,settled_dwell_s=self.ready_time,active_stage_time_s=self.active_time)
        return action,status
