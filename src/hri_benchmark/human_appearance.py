"""Pinned CC0 MakeHuman morphs and MHCLO garments, fitted to the retained rig."""
from pathlib import Path
import numpy as np
from .scene import ROOT,sub,numbers

ASSETS=ROOT/'assets/vendor/makehuman_appearance'
SYSTEM=ASSETS/'system_assets'

def morph(raw,phenotype):
    if phenotype=='base':return raw
    if phenotype not in ('male','female'):raise ValueError('Unknown MakeHuman phenotype')
    out=raw.copy()
    targets=[(f'{ancestry}-{phenotype}-young',1/3) for ancestry in ('african','asian','caucasian')]
    targets.append((f'universal-{phenotype}-young-averagemuscle-averageweight',1.))
    for name,weight in targets:
        lines=[line for line in (ASSETS/'targets'/(name+'.target')).read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')]
        if not lines:continue  # upstream neutral target is intentionally empty
        rows=np.loadtxt(lines,ndmin=2)
        out[rows[:,0].astype(int)]+=weight*rows[:,1:]
    return out


def load_garment(human,relative):
    path=SYSTEM/relative;meta={};refs=[];bary=[];offset=[];deleted=set();section=None
    for line in path.read_text().splitlines():
        p=line.split()
        if not p or p[0].startswith('#'):continue
        if p[0]=='verts':section='verts';continue
        if p[0]=='delete_verts':section='delete';continue
        if p[0][0].isalpha():
            meta[p[0]]=p[1:];continue
        if section=='verts':
            if len(p)==1:refs.append([int(p[0])]*3);bary.append([1.,0.,0.]);offset.append([0.,0.,0.])
            elif len(p)==9:refs.append(list(map(int,p[:3])));bary.append(list(map(float,p[3:6])));offset.append(list(map(float,p[6:])))
            else:raise ValueError(f'Unsupported garment mapping: {line}')
        elif section=='delete':
            i=0
            while i<len(p):
                if i+2<len(p) and p[i+1]=='-':deleted.update(range(int(p[i]),int(p[i+2])+1));i+=3
                else:deleted.add(int(p[i]));i+=1
    refs=np.asarray(refs);bary=np.asarray(bary);offset=np.asarray(offset)
    raw=human.source_vertices_raw;scale=np.ones(3)
    for i,axis in enumerate('xyz'):
        if axis+'_scale' in meta:
            a,b,div=meta[axis+'_scale'];scale[i]=abs(raw[int(a),i]-raw[int(b),i])/float(div)
    fitted=(raw[refs]*bary[:,:,None]).sum(1)+offset*scale
    fitted[:,1]-=human.source_floor_y
    transform=np.array([[0,0,-1],[-1,0,0],[0,1,0.]])
    fitted=fitted@transform.T*human.scale;fitted[:,:2]*=human.width_scale;fitted+=human.origin
    # MHCLO transfers the original rig weights via its body correspondence.
    body_weights=np.zeros((len(raw),len(human.names)))
    for j,n in enumerate(human.names):
        for i,w in human.weights[n].items():body_weights[i,j]=w
    weights=np.maximum(0,(body_weights[refs]*bary[:,:,None]).sum(1));weights/=weights.sum(1)[:,None]
    uv=[];triangles=[];mapping={};source_ids=[];new_uv=[]
    for line in (path.parent/meta['obj_file'][0]).read_text().splitlines():
        p=line.split()
        if not p:continue
        if p[0]=='vt':uv.append(list(map(float,p[1:3])))
        elif p[0]=='f':
            face=[]
            for item in p[1:]:
                key=tuple(int(x)-1 for x in item.split('/')[:2])
                if key not in mapping:
                    mapping[key]=len(source_ids);source_ids.append(key[0]);new_uv.append([uv[key[1]][0],1-uv[key[1]][1]])
                face.append(mapping[key])
            triangles.extend([[face[0],face[i],face[i+1]] for i in range(1,len(face)-1)])
    texture=SYSTEM/'eyes/materials/brown_eye.png' if relative.startswith('eyes/') else next(path.parent.glob('*_diffuse.png'))
    label=path.stem
    return dict(name=label,vertices=fitted[source_ids],faces=np.array(triangles),texcoord=np.array(new_uv),weights=weights[source_ids],deleted=deleted,texture=texture,collision_envelope=relative.startswith('clothes/'),source=relative)


def add_garments(root,human):
    for garment in human.garment_meshes:
        name=human.prefix+garment['name'];asset=root.find('asset');deform=root.find('deformable')
        sub(asset,'texture',name=name+'_texture',type='2d',file=str(garment['texture']))
        sub(asset,'material',name=name+'_material',texture=name+'_texture',specular='.08',shininess='.12',rgba='1 1 1 1')
        skin=sub(deform,'skin',name=name,vertex=numbers(garment['vertices'].ravel()),face=' '.join(map(str,garment['faces'].ravel())),texcoord=numbers(garment['texcoord'].ravel()),material=name+'_material',rgba='1 1 1 1',group='1')
        for j,n in enumerate(human.names):
            ids=np.flatnonzero(garment['weights'][:,j]>1e-8)
            if len(ids):sub(skin,'bone',body=human.prefix+n,bindpos=numbers(human.head[n]),bindquat='1 0 0 0',vertid=' '.join(map(str,ids)),vertweight=numbers(garment['weights'][ids,j]))
