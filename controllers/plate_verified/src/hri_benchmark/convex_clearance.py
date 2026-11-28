"""Certified separating-axis lower bounds supplement MuJoCo mesh distances.

A positive projection gap proves separation. Overlapping projections do NOT prove
intersection; preserve the native query in that case and flag ambiguous zeros.
"""
import itertools
import mujoco
import numpy as np

class ConvexClearance:
    def __init__(self,model):
        self.model=model;self.vertices={}
        for g in range(model.ngeom):
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                i=model.geom_dataid[g];a=model.mesh_vertadr[i]
                self.vertices[g]=model.mesh_vert[a:a+model.mesh_vertnum[i]].copy()
            elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
                self.vertices[g]=np.array(list(itertools.product((-1.,1.),repeat=3)))*model.geom_size[g]

    def world_vertices(self,data,geom):
        return self.vertices[geom]@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]

    def separating_bound(self,data,g1,g2):
        if g1 not in self.vertices or g2 not in self.vertices:return 0.
        a=self.world_vertices(data,g1);b=self.world_vertices(data,g2)
        axes=np.column_stack((np.eye(3),data.geom_xmat[g1].reshape(3,3),data.geom_xmat[g2].reshape(3,3)))
        pa=a@axes;pb=b@axes
        return float(max(np.max(pb.min(0)-pa.max(0)),np.max(pa.min(0)-pb.max(0))))

    def distance(self,data,g1,g2,cutoff=.02):
        bound=self.separating_bound(data,g1,g2)
        if bound>=cutoff:return cutoff
        native=float(mujoco.mj_geomDistance(self.model,data,g1,g2,cutoff,None))
        # Positive bounds are conservative, unlike arbitrary epsilon offsets.
        return max(native,bound) if bound>0 else native
