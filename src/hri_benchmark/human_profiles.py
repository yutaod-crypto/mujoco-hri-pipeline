"""Reproducible synthetic variations of the same licensed MakeHuman source body."""
PROFILES = {
    'adult_155_slim': dict(height=1.55, width_scale=.90, appearance='blue'),
    'adult_160_broad': dict(height=1.60, width_scale=1.10, appearance='ochre'),
    'adult_170_medium': dict(height=1.70, width_scale=1., appearance='teal'),
    'adult_175_slim': dict(height=1.75, width_scale=.92, appearance='violet'),
    'adult_180_broad': dict(height=1.80, width_scale=1.12, appearance='blue'),
    'adult_185_medium': dict(height=1.85, width_scale=1., appearance='ochre'),
}
ACTIONS = ('reach_hold', 'delayed_reach_hold', 'reach_withdraw', 'withdraw_reenter')

def specification(name='adult_170_medium', action='reach_hold'):
    if action not in ACTIONS: raise ValueError('Unknown human action')
    return dict(PROFILES[name], collision='mesh', fingers=True, action=action)

class HumanActionClock:
    def __init__(self,action):self.action=action
    def sample(self,t):
        if self.action=='delayed_reach_hold':phase='wait' if t<1.5 else ('reach_to_receive' if t<4.3 else 'hold_receiving_pose')
        elif self.action=='reach_withdraw':
            phase='reach_to_receive' if t<2.8 else ('hold_receiving_pose' if t<5. else ('withdraw' if t<7.8 else 'rest'))
        elif self.action=='withdraw_reenter':
            phase='reach_to_receive' if t<2.8 else ('hold_receiving_pose' if t<4.5 else ('withdraw' if t<6.5 else ('rest' if t<8. else ('reenter' if t<10.8 else 'hold_receiving_pose'))))
        else:phase='reach_to_receive' if t<2.8 else 'hold_receiving_pose'
        return float(t),phase
