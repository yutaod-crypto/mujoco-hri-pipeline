"""Aggregate positive physical contact forces before applying support thresholds."""
import numpy as np

def aggregate_contacts(rows,threshold=.01):
    grouped={};fingers={f:0. for f in ('thumb','index','middle','ring','pinky')}
    for row in rows:
        force=float(row['normal_force_n'])
        if force<=0:continue
        key=row['other_geom']
        if key not in grouped:grouped[key]=dict(other_body=row['other_body'],other_geom=key,normal_force_n=0.,position_world=np.zeros(3),contact_points=0,fixture=bool(row['fixture']))
        g=grouped[key];g['normal_force_n']+=force;g['position_world']+=force*np.asarray(row['position_world']);g['contact_points']+=1
        for f in fingers:
            if row['other_body'].startswith('right_'+f+'_'):fingers[f]+=force
    for g in grouped.values():g['position_world']=(g['position_world']/g['normal_force_n']).tolist()
    supports=[g['other_geom'] for g in grouped.values() if g['fixture'] and g['normal_force_n']>threshold]
    return list(grouped.values()),supports,fingers
