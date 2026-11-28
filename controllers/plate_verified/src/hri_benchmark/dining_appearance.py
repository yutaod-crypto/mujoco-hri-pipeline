"""Procedural 3D furniture/materials guided by the user's dining-room reference."""
import numpy as np
from PIL import Image, ImageDraw
from .scene import ROOT, sub, numbers


def materials():
    folder=ROOT/'assets/generated/h103_materials'
    if all((folder/(name+'.png')).exists() for name in ('wood_photo','fabric_photo','rug')):return folder
    folder.mkdir(parents=True,exist_ok=True)
    vendor=ROOT/'assets/vendor/polyhaven'
    for source,label in [('wood_table_001_diff.jpg','wood_photo'),('fabric_pattern_07_col_1.jpg','fabric_photo')]:
        Image.open(vendor/source).convert('RGB').save(folder/(label+'.png'))
    rng=np.random.default_rng(103);yy,xx=np.mgrid[0:512,0:512]
    grain=4*np.sin(xx*.28+2*np.sin(yy*.015))+2*np.sin(xx*1.2)+rng.normal(0,1.6,(512,512))
    wood=np.clip(np.array([130,106,78])+grain[...,None],0,255).astype(np.uint8)
    Image.fromarray(wood).save(folder/'wood.png')
    rug=Image.new('RGB',(768,512),(209,213,204));draw=ImageDraw.Draw(rug)
    palette=[(68,116,133),(111,151,158),(179,193,186),(223,225,211),(91,132,143),(197,178,137)]
    for j in range(135):
        x=int(rng.uniform(-150,768));y=int(rng.uniform(0,512));w=int(rng.uniform(40,260));h=int(rng.uniform(2,15))
        draw.polygon([(x,y),(x+w,y+int(rng.uniform(-9,9))),(x+w-30,y+h),(x-12,y+h+4)],fill=palette[j%len(palette)])
    rug.save(folder/'rug.png')
    return folder


def apply_reference(root):
    folder=materials();world=root.find('worldbody');asset=root.find('asset')
    for label in ('wood','rug','fabric'):
        sub(asset,'texture',name='dining_'+label,type='2d',file=str(folder/({'wood':'wood_photo','fabric':'fabric_photo'}.get(label,label)+'.png')))
        sub(asset,'material',name='dining_'+label,texture='dining_'+label,texuniform='true',texrepeat='1 1',specular='.15',shininess='.2')
    def box(name,pos,size,color='.50 .40 .28 1',material=None,physical=True):
        attributes=dict(name='fixture_ref_'+name,type='box',pos=numbers(pos),size=numbers(size),rgba=color,contype='1' if physical else '0',conaffinity='3' if physical else '0')
        if material:attributes['material']=material;attributes['rgba']='1 1 1 1'
        return sub(world,'geom',**attributes)
    # Keep the service edge and object support height; extend the dining end.
    top=world.find("geom[@name='fixture_dining_top']");top.set('pos','.66 .30 .742');top.set('size','.46 .70 .018');top.set('material','dining_wood');top.set('rgba','1 1 1 1')
    for g in list(world):
        if g.get('name','').startswith(('fixture_table_leg_','fixture_chair_','fixture_window_','fixture_wall_')):world.remove(g)
    # Rounded corners on a true convex tabletop prism.
    vertices=[]
    for z in (.724,.76):
        for cx,cy,start in ((1.075,.955,0),(.245,.955,90),(.245,-.355,180),(1.075,-.355,270)):
            for a in np.linspace(start,start+90,9):vertices.append([cx+.045*np.cos(np.deg2rad(a)),cy+.045*np.sin(np.deg2rad(a)),z])
    sub(asset,'mesh',name='dining_rounded_top',vertex=numbers(np.array(vertices).ravel()))
    top.attrib.pop('pos');top.attrib.pop('size');top.set('type','mesh');top.set('mesh','dining_rounded_top')
    # Smooth curved wooden pedestal ends; independent surface and convex collision.
    for i,y in enumerate((-.26,.86)):
        vertices=[];faces=[]
        for z in np.linspace(.025,.724,25):
            half=.16+.05*(1-z/.724)**2;shift=.02*np.sin(np.pi*z/.724)
            vertices.extend([[.66+shift+dx,y+dy,z] for dx,dy in [(-half,-.032),(half,-.032),(half,.032),(-half,.032)]])
        for j in range(24):
            for k in range(4):
                a=j*4+k;b=j*4+(k+1)%4;c=a+4;d=b+4;faces.extend([[a,b,c],[b,d,c]])
        faces.extend([[0,2,1],[0,3,2],[96,97,98],[96,98,99]])
        name=f'dining_pedestal_{i}'
        sub(asset,'mesh',name=name,vertex=numbers(np.asarray(vertices).ravel()),face=' '.join(map(str,np.asarray(faces).ravel())))
        sub(world,'geom',name='fixture_ref_'+name,type='mesh',mesh=name,material='dining_wood',contype='1',conaffinity='3')
    def chair(tag,x,y,facing=-1,occupied=False):
        box(tag+'_seat_frame',[x,y,.43],[.20,.19,.025],material='dining_wood')
        box(tag+'_cushion',[x,y,.46],[.183,.175,.023],material='dining_fabric')
        for dx in (-.155,.155):
            for dy in (-.15,.15):box(f'{tag}_leg_{dx}_{dy}',[x+dx,y+dy,.22],[.022,.022,.22],material='dining_wood')
        back=x-facing*.18
        for dy in (-.18,.18):box(f'{tag}_backpost_{dy}',[back,y+dy,.72],[.025,.020,.29],material='dining_wood')
        for j,z in enumerate((.64,.79,.94)):box(f'{tag}_slat_{j}',[back,y,z],[.021,.19,.032],material='dining_wood')
    chair('guest_chair',1.37,.40)
    chair('far_chair',1.38,1.03)
    chair('opposite_chair',-.05,.40,facing=1)
    chair('pulled_aside_chair',.17,1.22,facing=1)
    box('rug',[.64,.28,.001],[.88,1.12,.001],material='dining_rug',physical=False)
    floor=world.find("geom[@name='floor']");floor.attrib.pop('material',None);floor.set('rgba','.78 .77 .66 1')
    box('teal_back',[1.95,.30,1.30],[.03,1.75,1.30],'.28 .49 .51 1')
    box('teal_window_wall',[.55,1.70,1.30],[1.40,.03,1.30],'.33 .55 .57 1')
    box('teal_opposite',[-.85,.30,1.30],[.03,1.75,1.30],'.33 .55 .57 1')
    box('skirting_opposite',[-.81,.30,.07],[.015,1.75,.07],'.94 .94 .87 1')
    box('skirting_back',[1.91,.30,.07],[.015,1.75,.07],'.94 .94 .87 1')
    box('skirting_window',[.55,1.66,.07],[1.40,.015,.07],'.94 .94 .87 1')
    box('window_frame',[.52,1.655,1.62],[.91,.035,.71],'.96 .96 .90 1')
    box('window_daylight',[.52,1.61,1.62],[.86,.01,.66],'.82 .91 .91 1',physical=False)
    for i,x in enumerate(np.linspace(-.34,1.38,6)):box(f'window_vertical_{i}',[x,1.59,1.62],[.012,.012,.66],'.97 .97 .93 1',physical=False)
    for j,z in enumerate((.96,1.80,2.28)):box(f'window_cross_{j}',[.52,1.58,z],[.88,.015,.012],'.97 .97 .93 1',physical=False)
    box('window_sill',[.52,1.56,.93],[.95,.09,.018],'.96 .96 .90 1')
    # A small original geometric bridge motif, not a copy of the pictured artwork.
    box('art_frame',[1.905,.76,1.66],[.017,.28,.24],'.32 .23 .15 1',physical=False)
    box('art_sky',[1.883,.76,1.66],[.005,.255,.215],'.58 .69 .66 1',physical=False)
    for j,y in enumerate((.64,.88)):
        box(f'bridge_tower_{j}',[1.872,y,1.64],[.004,.025,.16],'.65 .43 .20 1',physical=False)
    box('bridge_deck',[1.865,.76,1.52],[.003,.24,.012],'.42 .31 .17 1',physical=False)
    # Navy vases and slim flower branches on the far end of the table.
    box('centre_tray',[.68,.87,.77],[.16,.08,.009],'.65 .49 .24 1')
    for i,(x,y,height) in enumerate(((.61,.87,.27),(.74,.87,.20))):
        profile=[(.025,0),(.046,height*.18),(.047,height*.47),(.024,height*.70),(.013,height),(.009,height)]
        vertices=[];faces=[];n=24
        for radius,z in profile:
            vertices.extend([[x+radius*np.cos(a),y+radius*np.sin(a),.779+z] for a in np.linspace(0,2*np.pi,n,endpoint=False)])
        for j in range(len(profile)-1):
            for k in range(n):
                a=j*n+k;b=j*n+(k+1)%n;c=(j+1)*n+k;d=(j+1)*n+(k+1)%n;faces.extend([[a,b,c],[b,d,c]])
        name=f'dining_vase_{i}';sub(asset,'mesh',name=name,vertex=numbers(np.array(vertices).ravel()),face=' '.join(map(str,np.array(faces).ravel())))
        sub(world,'geom',name='fixture_ref_'+name,type='mesh',mesh=name,rgba='.035 .095 .16 1',contype='1',conaffinity='3')
        for k in range(3):
            end=np.array([x+(k-1)*.075,y+.01*(k-1),.779+height+.16+.035*k])
            sub(world,'geom',name=f'fixture_ref_stem_{i}_{k}',type='capsule',fromto=numbers(np.r_[[x,y,.779+height-.02],end]),size='.0018',rgba='.29 .20 .08 1',contype='0',conaffinity='0')
            for nflower in range(3):
                pos=end+[.01*(nflower-1),.012*np.sin(nflower),-.028*nflower]
                sub(world,'geom',name=f'fixture_ref_flower_{i}_{k}_{nflower}',type='ellipsoid',pos=numbers(pos),size='.008 .006 .005',rgba='.84 .51 .20 1',contype='0',conaffinity='0')
    for name in ('fixture_return_mat','fixture_diner_mat','fixture_napkin'):
        g=world.find(f"geom[@name='{name}']")
        if g is not None:world.remove(g)
    box('return_linen',[.40,-.27,.7604],[.19,.115,.0004],'.65 .72 .70 1',physical=False)
    for i,(x,y) in enumerate(((.75,.50),(.57,.30))):
        box(f'dining_linen_{i}',[x,y,.7604],[.15,.15,.0004],'.82 .80 .69 1',physical=False)
        box(f'folded_napkin_{i}',[x,y+.19,.764],[.055,.035,.004],material='dining_fabric',physical=False)
    for light in world.findall('light'):
        light.set('diffuse','.20 .20 .19');light.set('ambient','.12 .12 .12');light.set('castshadow','false')
    sub(world,'light',pos='.55 1.2 2.3',dir='0 -1 -1',diffuse='.65 .65 .62',castshadow='true')

    quality=root.find('visual/quality')
    if quality is None:quality=sub(root.find('visual'),'quality')
    quality.set('shadowsize','4096');quality.set('offsamples','4')
