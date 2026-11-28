"""Object contact allowlists independent of robot, object or task names."""
import mujoco
import numpy as np


def object_contact_violations(model, data, allowed_other_geoms, *, force_limit_n,
                              penetration_limit_m):
    """Read contact forces for tracked bodies, including released task objects.

    allowed_other_geoms maps each tracked body ID to permitted partner geom IDs
    for the current contact state. Supply all bodies for articulated payloads.
    The adapter owns phase-dependent support/grasp permissions and thresholds.
    """
    if (not np.isfinite([force_limit_n, penetration_limit_m]).all() or
            force_limit_n < 0 or penetration_limit_m < 0):
        raise ValueError('Finite nonnegative contact thresholds required')
    if not allowed_other_geoms or any(
            not isinstance(body, (int, np.integer)) or not 0 <= body < model.nbody or
            any(not isinstance(g, (int, np.integer)) or not 0 <= g < model.ngeom for g in geoms)
            for body, geoms in allowed_other_geoms.items()):
        raise ValueError('Valid tracked body IDs and permitted geom IDs required')
    violations = []
    for ci, contact in enumerate(data.contact):
        geoms = [int(contact.geom1), int(contact.geom2)]
        bodies = [int(model.geom_bodyid[g]) for g in geoms]
        if not any(b in allowed_other_geoms and geoms[1-i] not in allowed_other_geoms[b]
                   for i, b in enumerate(bodies)):
            continue
        wrench = np.zeros(6); mujoco.mj_contactForce(model, data, ci, wrench)
        force = max(0., float(wrench[0])); depth = max(0., -float(contact.dist))
        if force > force_limit_n or depth > penetration_limit_m:
            violations.append(dict(bodies=[model.body(b).name for b in bodies],
                                   geoms=[model.geom(g).name for g in geoms],
                                   normal_force_n=force, penetration_m=depth))
    return violations
