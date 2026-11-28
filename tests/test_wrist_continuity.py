import importlib.util
import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from hri_benchmark.scene import ROOT
spec=importlib.util.spec_from_file_location('receiver_continuity',ROOT/'scripts/receiving_hand.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_load_take_does_not_spin_equivalent_wrist_angles():
    receiver=module.ReceivingHand(json.loads((ROOT/'configs/fork_receiver_oblique.json').read_text()))
    receiver.wrist_angles[0]-=2*np.pi
    p,r=receiver.fk(receiver.angles(receiver.open,1.))
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="human_wrist.L" mocap="true"/></worldbody></mujoco>')
    d=mujoco.MjData(m);d.mocap_pos[0]=p['wrist.L'];d.mocap_quat[0]=Rotation.from_matrix(r['wrist.L']).as_quat(scalar_first=True)
    mujoco.mj_forward(m,d)
    before=r['wrist.L'].copy();receiver.take_load(m,d)
    assert max(abs(receiver.wrist_angles-receiver.wrist_before))<.15
    for t in np.linspace(0,.8,21):
        _,rot=receiver.fk(receiver.angles(receiver.open,1.,time=t))
        assert Rotation.from_matrix(rot['wrist.L']@before.T).magnitude()<.02
