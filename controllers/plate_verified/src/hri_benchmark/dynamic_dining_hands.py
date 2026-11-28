"""Servo-tracked dynamic hand bones provide actual surface velocity for friction."""
import numpy as np
from .scene import sub,numbers

def add_dynamic_hands(root,h):
    world=root.find('worldbody');eq=root.find('equality')
    if eq is None:eq=sub(root,'equality')
    for n in ['wrist.R']+[n for n in h.names if n.startswith('finger') and n.endswith('.R')]:
        name=h.prefix+n;b=world.find(f"body[@name='{name}']");b.attrib.pop('mocap')
        sub(b,'freejoint',name=name+'_tracking_free')
        sub(b,'inertial',pos='0 0 0',mass='.08' if n=='wrist.R' else '.015',diaginertia='.00001 .00001 .00001')
        target=name+'_target';sub(world,'body',name=target,mocap='true',pos=numbers(h.head[n]))
        # The target drives the human bone, never the utensil.
        sub(eq,'weld',name=name+'_tracking',body1=target,body2=name,solref='.004 1',solimp='.95 .99 .001')
