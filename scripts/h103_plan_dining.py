from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from hri_benchmark.dining_scene import DiningHumans
from hri_benchmark.scene import ROOT
h=DiningHumans()
for a in h.actors:
 arm=a.arms['R'];rot=Rotation.from_euler('z',a.body_yaw).as_matrix();gr=a.grip;fr=np.array(gr['fork_rotation']);offset=np.array(gr['fork_position'])+fr@[-.065,0,0];seed=a.q['R'];head=a.origin+rot@(a.head['head']-a.origin)
 points=[a.origin+rot@[-.62,.10,1.31],a.origin+rot@[-.62,.10,1.265],head+rot@[-.14,.025,.045]]
 axes=[rot@np.array([.98,.1,.1]),rot@np.array([.98,.1,.15]),rot@np.array([-.4,.05,-.92])]
 from hri_benchmark.dining_utensils import finger_angles
 ps,rs=a.fk(finger_angles(a,a.grip['parameters']));wr=rs['wrist.R'];body_ids=np.unique(a.faces);weights=np.zeros((len(a.names),len(a.vertices)))
 for j,n in enumerate(a.names):
  for vi,w in a.weights[n].items():weights[j,vi]=w
 dominant=weights.argmax(0);cloud=[]
 for j,n in enumerate(a.names):
  if not (n=='wrist.R' or n.startswith('finger') and n.endswith('.R')):continue
  bone_points=a.vertices[body_ids[dominant[body_ids]==j]]
  for garment in a.garment_meshes:
   if garment['collision_envelope']:bone_points=np.r_[bone_points,garment['vertices'][garment['weights'].argmax(1)==j]]
  cloud.extend(((bone_points-a.head[n])@rs[n].T+ps[n]-ps['wrist.R'])@wr)
 cloud=np.array(cloud)
 arm_cloud={}
 for n in ('upperarm01.R','upperarm02.R','lowerarm01.R','lowerarm02.R'):
  j=a.names.index(n);bp=a.vertices[body_ids[dominant[body_ids]==j]]
  for garment in a.garment_meshes:
   if garment['collision_envelope']:bp=np.r_[bp,garment['vertices'][garment['weights'].argmax(1)==j]]
  arm_cloud[n]=bp-a.head[n]
 def arm_intrusion(q):
  U,L,T,W=arm.matrices(q);ep=arm.shoulder+U@(arm.elbow-arm.shoulder);points=[]
  for n,bp in arm_cloud.items():
   if n.startswith('upper'):
    r=U;p=arm.shoulder+U@(a.head[n]-arm.shoulder)
   else:
    p=ep+U@L@(a.head[n]-arm.elbow);r=U@L@(T if n.startswith('lowerarm02') else np.eye(3))
   points.extend((bp@r.T+p-a.origin)@rot.T+a.origin)
  v=np.asarray(points)
  return np.maximum(0,np.minimum.reduce([.777-v[:,2],v[:,0]-.19,1.13-v[:,0],v[:,1]+.41,1.01-v[:,1]]))
 keys=[]
 for k,(point,axis) in enumerate(zip(points,axes)):
  axis=axis/np.linalg.norm(axis)
  def fun(q):
   p,r=arm.forward(q);world=cloud@r.T+p;return np.r_[200*(p+r@offset-point),2000*min(0.,world[:,2].min()-.777),1000*arm_intrusion(q),2*(r@fr[:,0]-axis),.5*(q-np.deg2rad([15,20,0,100,0,0,0]))]
  fits=[]
  for i in range(12):
   q=seed if i==0 else np.random.default_rng(i).uniform(arm.low,arm.high)
   fits.append(least_squares(fun,np.clip(q,arm.low+1e-6,arm.high-1e-6),bounds=(arm.low,arm.high),max_nfev=160))
  f=min(fits,key=lambda f:f.cost);p,r=arm.forward(f.x);print(a.phenotype,k,'cost',f.cost,'tip',p+r@offset,'goal',point,'error',np.linalg.norm(p+r@offset-point),'q',np.round(np.rad2deg(f.x),1),flush=True);seed=f.x;keys.append(f.x.tolist());print('lowest hand',float((cloud@r.T+p)[:,2].min()),'arm intrusion',float(arm_intrusion(f.x).max()),flush=True)
  if (cloud@r.T+p)[:,2].min()<.776 or np.linalg.norm(p+r@offset-point)>.006 or arm_intrusion(f.x).max()>.001:raise ValueError('Dining goal failed clearance or placement screen')
 (ROOT/'configs/dining_grips'/(a.phenotype+'_motion.json')).write_text(json.dumps(dict(keys=keys,points=[p.tolist() for p in points],axes=[v.tolist() for v in axes]),indent=2))
