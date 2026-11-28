import importlib.util
import itertools
import mujoco
import numpy as np
import pytest
from hri_benchmark.scene import ROOT
spec=importlib.util.spec_from_file_location('convex_clearance',ROOT/'scripts/convex_clearance.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

@pytest.mark.parametrize('center,yaw,expected',[(.25,0,.10),(.14,0,-.01),(.2,45,.15-np.sqrt(2)*.1)])
def test_convex_clearance_matches_known_cube_geometry(center,yaw,expected):
    vertices=' '.join(str(v) for p in itertools.product([-.1,.1],repeat=3) for v in p)
    xml=f'''<mujoco><asset><mesh name="cube" vertex="{vertices}"/></asset><worldbody>
      <geom name="mesh" type="mesh" mesh="cube" euler="0 0 {yaw}"/>
      <geom name="box" type="box" size=".05 .05 .05" pos="{center} 0 0"/>
    </worldbody></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    before=m.opt.disableflags
    clearance=module.ConvexForkClearance(m,[m.geom('mesh').id])
    assert clearance.bound(d,m.geom('mesh').id,m.geom('box').id)==pytest.approx(expected,abs=1e-7)
    assert m.opt.disableflags==before
