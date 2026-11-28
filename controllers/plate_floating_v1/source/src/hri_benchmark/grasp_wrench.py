"""Conservative point-contact wrench screen before a direct-lift physics trial.

A finite friction-cone approximation and contact-centroid model are proposals,
not a replacement for distributed mesh contacts or dynamic grasp validation.
"""
import numpy as np
from scipy.optimize import linprog


def required_normal_load(points, outward_normals, center_of_mass, mass_kg,
                         friction=.6, cone_edges=8, minimum_normal_n=None,
                         maximum_normal_n=None):
    points=np.asarray(points,float);normals=np.asarray(outward_normals,float)
    center=np.asarray(center_of_mass,float)
    if points.ndim!=2 or points.shape[1]!=3 or normals.shape!=points.shape or center.shape!=(3,):
        raise ValueError('Expected matching N by 3 contact points/normals and a 3-vector center')
    if not np.isfinite(np.r_[points.ravel(),normals.ravel(),center,mass_kg,friction]).all() or mass_kg<=0 or friction<=0 or cone_edges<4 or np.any(np.linalg.norm(normals,axis=1)<1e-10):
        raise ValueError('Finite nonzero normals and positive mass/friction required')
    columns=[]
    for p,outward in zip(points,normals):
        n=-outward/np.linalg.norm(outward);axis=np.eye(3)[np.argmin(abs(n))]
        u=np.cross(n,axis);u/=np.linalg.norm(u);v=np.cross(n,u)
        for theta in np.linspace(0,2*np.pi,cone_edges,endpoint=False):
            force=n+friction*(np.cos(theta)*u+np.sin(theta)*v)
            columns.append(np.r_[force,np.cross(p-center,force)])
    # Last variable is the maximum normal force among contacts, minimized.
    equality=np.column_stack([np.array(columns).T,np.zeros(6)])
    bounds=np.zeros((len(points),len(columns)+1))
    for i in range(len(points)):bounds[i,i*cone_edges:(i+1)*cone_edges]=1.;bounds[i,-1]=-1.
    inequalities=[bounds];limits=[np.zeros(len(points))]
    selector=bounds.copy();selector[:,-1]=0.
    for values,sign in ((minimum_normal_n,-1.),(maximum_normal_n,1.)):
        if values is None:continue
        values=np.asarray(values,float)
        if values.shape!=(len(points),) or not np.isfinite(values).all() or np.any(values<0):
            raise ValueError('Finite nonnegative per-contact normal bounds required')
        inequalities.append(sign*selector);limits.append(sign*values)
    cost=np.zeros(len(columns)+1);cost[-1]=1.
    result=linprog(cost,A_ub=np.vstack(inequalities),b_ub=np.concatenate(limits),A_eq=equality,
                   b_eq=np.array([0,0,mass_kg*9.81,0,0,0]),bounds=(0,None),method='highs')
    return dict(feasible=bool(result.success),minimum_peak_normal_force_n=float(result.x[-1]) if result.success else None,
                normal_force_n=[float(sum(result.x[i*cone_edges:(i+1)*cone_edges])) for i in range(len(points))] if result.success else None,
                contact_force_world_n=[(equality[:3,i*cone_edges:(i+1)*cone_edges]@result.x[i*cone_edges:(i+1)*cone_edges]).tolist() for i in range(len(points))] if result.success else None,
                scope='static point contacts with inscribed friction cones; no pad-patch torque, no physical success claim',
                friction=friction,cone_edges=cone_edges,mass_kg=mass_kg)
