"""Short-end robot stance, left-side returned plate and robot-right clearing cart."""
import json
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation
from .scene import ROOT
from .h103_shared_workspace import build_shared_scene

CONFIG=ROOT/'configs/scenes/h103_bimanual_v1.json'

def build_bimanual_scene(output,spec=None):
    spec=spec or json.loads(CONFIG.read_text())
    humans=build_shared_scene(output,spec)
    tree=E.parse(output);world=tree.getroot().find('worldbody')
    def numbers(v):return ' '.join(map(str,v))
    pelvis=world.find("body[@name='pelvis']")
    pelvis.set('pos',numbers(spec['robot_base_position_m']))
    pelvis.set('quat',numbers(Rotation.from_euler('z',spec['robot_base_yaw_deg'],degrees=True).as_quat(scalar_first=True)))
    for geom in world.findall('geom'):
        name=geom.get('name','')
        if name.startswith('fixture_cart'):
            geom.set('pos',numbers(np.fromstring(geom.get('pos'),sep=' ')+spec['cart_translation_m']))
    for name,key in [('fixture_cup_landing','cup'),('fixture_plate_landing','plates')]:
        p=list(spec['cart_destinations'][key]);p[2]=.7603;world.find(f"geom[@name='{name}']").set('pos',numbers(p))
    tree.write(output)
    return humans
