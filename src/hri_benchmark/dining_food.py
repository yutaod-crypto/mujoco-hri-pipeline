"""Decorative food in the plate frame; no food dynamics or grasp assistance."""
import numpy as np
from .scene import sub, numbers

PLATES = ('active_plate', 'active_plate_guest2')


def food_local_positions():
    # Keep the cluster centroid exactly at the dish center, inside its flat well.
    angles = np.arange(5)*1.4
    xy = .022*np.column_stack((np.cos(angles), np.sin(angles)))
    xy -= xy.mean(axis=0)
    # The central visual surface is z=.0032; ellipsoid half-height is .005.
    return np.column_stack((xy, np.full(5, .0082)))


def add_food(plate_body):
    for i, position in enumerate(food_local_positions()):
        sub(plate_body, 'geom', name=plate_body.get('name')+f'_food_{i}',
            type='ellipsoid', pos=numbers(position), size='.012 .010 .005',
            rgba='.45 .59 .15 1', mass='0', contype='0', conaffinity='0')


class FoodPresentation:
    """Correct legacy decoration for rendering archived states only.

    Call AFTER mj_forward and BEFORE rendering, on the exporter's private MjData.
    This changes only the world transforms of collision-disabled food visuals.
    It does not mutate the model, archived scene, states, controls or contacts.
    Newly built scenes already parent the visuals to plates and need no override.
    """
    def __init__(self, model):
        self.bindings=[]
        positions=food_local_positions()
        for guest, name in enumerate(PLATES):
            found=[]
            for i, local in enumerate(positions):
                try:g=model.geom(f'fixture_food_{guest}_{i}').id
                except KeyError:continue
                if model.geom_contype[g] or model.geom_conaffinity[g] or model.geom_bodyid[g]!=0:
                    raise ValueError('Presentation override is limited to legacy world-only noncontact food')
                found.append(dict(geom_id=g, geom_name=model.geom(g).name,
                                  plate_body_id=model.body('dish_'+name).id,
                                  plate_body='dish_'+name, position_plate_m=local.tolist()))
            if found and len(found)!=len(positions):raise ValueError('Incomplete legacy food cluster')
            self.bindings.extend(found)

    def apply(self, data):
        for binding in self.bindings:
            g,b=binding['geom_id'],binding['plate_body_id']
            rotation=data.xmat[b].reshape(3,3)
            data.geom_xpos[g]=data.xpos[b]+rotation@binding['position_plate_m']
            data.geom_xmat[g]=data.xmat[b]

    def metadata(self):
        return dict(version='plate_local_food_v1', mode='render_only' if self.bindings else 'native_plate_local',
                    bindings=self.bindings, food_physics=False,
                    physics_scene_modified=False, recorded_states_modified=False,
                    note='Decorative food follows the measured plate pose; legacy simulation geometry/oracle remains archived unchanged.')
