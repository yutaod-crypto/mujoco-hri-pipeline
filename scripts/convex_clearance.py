"""Conservative clearance from separating axes of collision convex hulls.

Positive values are lower bounds on Euclidean separation. No solver flags change.
"""
import numpy as np
import mujoco
from scipy.spatial import ConvexHull


def unique_axes(axes):
    axes=np.asarray(axes);length=np.linalg.norm(axes,axis=1);axes=axes[length>1e-9]/length[length>1e-9,None]
    for j in range(len(axes)):
        nonzero=np.flatnonzero(abs(axes[j])>1e-8)
        if len(nonzero) and axes[j,nonzero[0]]<0:axes[j]*=-1
    _,ids=np.unique(np.round(axes,7),axis=0,return_index=True)
    return axes[np.sort(ids)]


class ConvexForkClearance:
    def __init__(self,model,geom_ids,threshold=.004):
        self.model=model;self.hulls={};self.threshold=float(threshold)
        for g in geom_ids:
            if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError('Robot clearance expects collision mesh geoms')
            mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh]
            verts=np.asarray(model.mesh_vert[start:start+model.mesh_vertnum[mesh]],dtype=float)
            hull=ConvexHull(verts);edges=set()
            for tri in hull.simplices:
                for i,j in [(0,1),(1,2),(2,0)]:edges.add(tuple(sorted((int(tri[i]),int(tri[j])))))
            directions=unique_axes([verts[a]-verts[b] for a,b in edges])
            self.hulls[g]=(verts[hull.vertices],unique_axes(hull.equations[:,:3]),directions)

    def bound(self,data,robot_geom,box_geom):
        m=self.model
        if m.geom_type[box_geom]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Fork geometry must be boxes')
        verts,normals,edges=self.hulls[robot_geom]
        A=data.geom_xmat[robot_geom].reshape(3,3);B=data.geom_xmat[box_geom].reshape(3,3)
        vertices=verts@A.T+data.geom_xpos[robot_geom]
        edges=edges@A.T
        best=-float('inf')
        # Far pairs usually separate on a box/face axis. A lower bound above
        # the planner's 4 mm threshold already certifies clearance, so avoid
        # evaluating every edge-cross axis for those pairs.
        groups=[B.T,normals@A.T]
        for axes in groups:
            projection=vertices@axes.T;center=axes@data.geom_xpos[box_geom]
            extent=np.abs(axes@B)@m.geom_size[box_geom]
            best=max(best,float(np.max(np.maximum(projection.min(axis=0)-(center+extent),(center-extent)-projection.max(axis=0)))))
            if best>self.threshold+1e-7:return best
        axes=np.cross(edges[:,None,:],B.T[None,:,:]).reshape(-1,3)
        length=np.linalg.norm(axes,axis=1);axes=axes[length>1e-9]/length[length>1e-9,None]
        for start in range(0,len(axes),128):
            block=axes[start:start+128];projection=vertices@block.T;center=block@data.geom_xpos[box_geom]
            extent=np.abs(block@B)@m.geom_size[box_geom]
            best=max(best,float(np.max(np.maximum(projection.min(axis=0)-(center+extent),(center-extent)-projection.max(axis=0)))))
            if best>self.threshold+1e-7:return best
        return best
