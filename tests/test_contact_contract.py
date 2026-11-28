import mujoco
import numpy as np
from hri_benchmark.contact_contract import object_contact_violations


def test_released_payload_obstacle_contact_is_caught_without_robot_contact():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom name="support" type="plane" size="1 1 .1"/>
        <geom name="post" type="box" pos=".05 0 .1" size=".03 .05 .1"/>
        <body name="payload" pos="0 0 .05"><freejoint/><geom name="payload_geom" size=".04"/></body>
        </worldbody></mujoco>''')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    before=d.qpos.copy()
    violations=object_contact_violations(m,d,{m.body('payload').id:{m.geom('support').id}},
                                         force_limit_n=.01,penetration_limit_m=.0005)
    assert violations and any('post' in c['geoms'] for c in violations)
    np.testing.assert_array_equal(d.qpos,before)
    allowed={m.geom('support').id,m.geom('post').id}
    assert not object_contact_violations(m,d,{m.body('payload').id:allowed},
                                         force_limit_n=.01,penetration_limit_m=.0005)
