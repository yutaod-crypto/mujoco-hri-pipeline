"""Metric food-prep workcell inspired by manufacturer references (see docs).
Original fixture geometry and deterministic procedural materials. Not a scan.
"""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from PIL import Image,ImageDraw
from .scene import ROOT,build_scene,reset_config,sub,numbers
from .human import HumanRig

def textures():
    out=ROOT/'assets/generated/materials';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(120)
    n=512
    # Narrow directional steel grain; broad tile grid with grout and surface noise.
    grain=rng.normal(0,3,(n,1))+rng.normal(0,.7,(n,n))
    steel=np.clip(175+grain,0,255).astype('uint8');Image.fromarray(np.stack([steel]*3,-1)).save(out/'brushed_steel.png')
    tile=np.clip(122+rng.normal(0,2,(n,n)),0,255).astype('uint8');tile[:5]=72;tile[:,:5]=72
    Image.fromarray(np.stack([tile,tile+3,tile+4],-1)).save(out/'floor.png')
    wood=np.zeros((n,n,3));grain=np.sin(np.arange(n)[:,None]/5+np.sin(np.arange(n)[None,:]/85))*4+rng.normal(0,2,(n,n))
    for i,c in enumerate((161,119,74)):wood[:,:,i]=c+grain
    Image.fromarray(np.uint8(np.clip(wood,0,255))).save(out/'wood.png')
    im=Image.new('RGB',(512,256),(236,233,215));draw=ImageDraw.Draw(im);draw.rectangle((12,12,500,244),outline=(43,80,70),width=8);draw.text((35,65),'PREP  /  FRESH INGREDIENTS',fill=(25,60,50),stroke_width=1);draw.text((35,120),'SHARED WORK AREA',fill=(25,60,50));im.save(out/'label.png')
    return out

def add_workcell(root):
    w=root.find('worldbody');a=root.find('asset');tex=textures()
    for name,file in [('steel','brushed_steel.png'),('tile','floor.png'),('board','wood.png')]:
        sub(a,'texture',name='wc_'+name,type='2d',file=str(tex/file))
        sub(a,'material',name='wc_'+name,texture='wc_'+name,texuniform='true',texrepeat='1 1' if name!='tile' else '3 3',specular='.55' if name=='steel' else '.12',shininess='.5' if name=='steel' else '.1',reflectance='.15' if name=='steel' else '0')
    for name,color in [('enamel','.89 .88 .83 1'),('black','.055 .06 .065 1'),('wall','.78 .80 .77 1'),('trim','.15 .19 .19 1'),('white','.94 .94 .87 1')]:sub(a,'material',name='wc_'+name,rgba=color,specular='.18',shininess='.12')
    counter=0
    def box(name,pos,size,mat='steel',physical=True,rgba=None):
        nonlocal counter
        counter+=1;attrs=dict(name='fixture_'+name+'_'+str(counter),type='box',pos=numbers(pos),size=numbers(size),material='wc_'+mat,contype='1' if physical else '0',conaffinity='1' if physical else '0')
        if rgba:attrs['rgba']=rgba
        return sub(w,'geom',**attrs)
    def rod(name,p1,p2,r=.012,mat='steel'):
        nonlocal counter
        counter+=1;return sub(w,'geom',name='fixture_'+name+'_'+str(counter),type='capsule',fromto=numbers(np.r_[p1,p2]),size=r,material='wc_'+mat)
    sub(w,'geom',name='floor',type='plane',size='4 4 .1',material='wc_tile')
    # Custom shared island: .64 x 1.23 m, .835 m work height for anchored G1 reach.
    # Width follows 48-inch prep-table class, height is deliberately adapted.
    box('island_shell',[.50,-.20,.45],[.28,.615,.34])
    box('toe_kick',[.50,-.20,.12],[.25,.58,.055],'black')
    box('countertop',[.50,-.20,.814],[.32,.635,.021])
    box('cutting_board',[.34,-.20,.842],[.155,.59,.007],'white')
    for y in [-.50,.10]:
        box('door_gasket',[.211,y,.47],[.006,.285,.285],'black')
        box('cabinet_door',[.201,y,.47],[.010,.275,.275])
        rod('handle',[.177,y-.17,.66],[.177,y+.17,.66],.012)
        for yy in [y-.17,y+.17]:rod('handle_mount',[.177,yy,.66],[.205,yy,.66],.008)
    for x in [.25,.75]:
        for y in [-.70,.30]:
            rod('caster_fork',[x,y,.06],[x,y,.14],.018)
            sub(w,'geom',name=f'caster_{x}_{y}',type='cylinder',pos=numbers([x,y,.055]),quat='.7071 0 .7071 0',size='.045 .019',material='wc_black')
    # Open-bottom pan trays built from separate walls: physical openings, not solid boxes.
    for i,y in enumerate([-.63,-.42,-.21,0,.21]):
        x=.68;z=.852
        box('pan_base',[x,y,z],[.074,.087,.003])
        for yy in [y-.09,y+.09]:box('pan_wall',[x,yy,z+.035],[.077,.003,.035])
        for xx in [x-.077,x+.077]:box('pan_wall',[xx,y,z+.035],[.003,.093,.035])
        for yy in [y-.095,y+.095]:rod('pan_rim',[x-.08,yy,z+.072],[x+.08,yy,z+.072],.004)
        for xx in [x-.08,x+.08]:rod('pan_rim',[xx,y-.095,z+.072],[xx,y+.095,z+.072],.004)
        if i in [0,3,4]:
            rng=np.random.default_rng(i)
            for j in range(11):
                p=[x+rng.uniform(-.055,.055),y+rng.uniform(-.066,.066),z+.013+rng.uniform(0,.02)]
                sub(w,'geom',name=f'food_{i}_{j}',type='ellipsoid',pos=numbers(p),size='.018 .013 .009',rgba=['.42 .58 .12 1','.85 .25 .10 1','.91 .78 .40 1'][[0,3,4].index(i)],contype='0',conaffinity='0')
    # Rear tiled wall, stainless splashback, commercial shelving and sink counter.
    box('wall',[2.12,.0,1.4],[.04,2.6,1.4],'wall')
    box('splashback',[2.067,0,1.16],[.008,2.4,.35])
    for y in np.arange(-2.2,2.3,.30):box('grout',[2.071,y,1.98],[.004,.003,.45],'white',False)
    for z in np.arange(1.55,2.5,.15):box('grout',[2.071,0,z],[.004,2.4,.003],'white',False)
    for y in [-1.45,-.7,.05,.8,1.55]:
        box('rear_unit',[1.79,y,.46],[.26,.365,.39],'enamel')
        box('rear_top',[1.78,y,.86],[.31,.375,.025])
        box('rear_door',[1.52,y,.48],[.012,.345,.35],'enamel')
        rod('rear_pull',[1.49,y-.08,.72],[1.49,y+.08,.72],.009)
    for z in [1.48,1.93]:
        box('shelf',[1.88,.3,z],[.19,1.75,.016])
        for y in [-1.3,.3,1.9]:rod('shelf_bracket',[2.04,y,z-.19],[1.73,y,z-.02],.012)
    # Food storage jars, cutting boards, trays, plates and a supply cart.
    for i,y in enumerate(np.arange(-1.25,1.4,.23)):
        z=1.59;sub(w,'geom',name=f'jar_{i}',type='cylinder',pos=numbers([1.83,y,z]),size='.068 .09',rgba='.74 .66 .45 1' if i%2 else '.83 .82 .73 1')
        sub(w,'geom',name=f'jar_lid_{i}',type='cylinder',pos=numbers([1.83,y,z+.095]),size='.072 .008',material='wc_black')
    for j in range(6):sub(w,'geom',name=f'plate_{j}',type='cylinder',pos=numbers([1.78,-1.18,.90+j*.008]),size='.12 .005',material='wc_white')
    box('standing_board',[2.01,-.75,1.12],[.015,.16,.22],'board')
    # Supply cart left of operator, open three shelves and four uprights.
    for z in [.18,.48,.78]:box('cart_shelf',[.52,-1.28,z],[.30,.23,.015])
    for x in [.25,.79]:
        for y in [-1.48,-1.08]:rod('cart_post',[x,y,.08],[x,y,.88],.012)
    for k in range(3):
        box('supply_carton',[.39+k*.12,-1.30,.855],[.05,.07,.06],'enamel')
    # Labelled source zone and accessible targets stay within measured arm workspace.
    for i,y in enumerate([-.34,-.12]):
        box('target_pad',[.40,y,.851],[.055,.068,.002],'trim',False)
    for z in [2.45]:
        for y in [-.9,.7]:box('ceiling_panel',[.8,y,z],[.65,.22,.012],'white',False)
    for p in ([.15,-.9,2.4],[1.0,.7,2.4],[1.7,-.1,2.35]):sub(w,'light',pos=numbers(p),dir='0 0 -1',diffuse='.55 .53 .49',specular='.25 .25 .25',castshadow='true')
    return counter

def build_workcell(output,human_spec=None,object_kind='fork'):
    if object_kind not in ('fork','packages'):raise ValueError('Unknown object kind')
    cfg=reset_config(200);path=build_scene(cfg,output);root=E.parse(path).getroot();root.set('model','hri_g1_w01_mesh_human_workcell_v1')
    w=root.find('worldbody')
    for e in list(w):
        if e.tag in ('geom','light') or (e.tag=='body' and e.get('name','').startswith('human_')):w.remove(e)
    # No assisted attachment in v1. Original v0 recordings remain reproducible.
    root.remove(root.find('equality'))
    for i in range(2):
        b=w.find(f"body[@name='package_{i}']");p=np.fromstring(b.get('pos'),sep=' ');p[2]=.881
        if i==0:p[:2]=[.28,-.045]  # Keep the pickup target out of the parked right forearm's head-camera occlusion.
        cfg['sources'][i]=p.tolist();b.set('pos',numbers(p))
        g=b.find('geom');g.set('rgba',('.04 .13 .72 1','.72 .035 .07 1')[i])
        sub(b,'geom',type='box',pos='0 0 .027',size='.0255 .0255 .0035',rgba=('.04 .13 .72 1','.72 .035 .07 1')[i],contype='0',conaffinity='0',mass='0')
        # Redundant geometric top marks: one stripe for blue A, two for red B.
        for mark in range(i+1):
            sub(b,'geom',name=f'package_{i}_mark_{mark}',type='box',pos=numbers([-.008+i*0+mark*.014,0,.031]),size='.003 .017 .0003',rgba='1 1 1 1',contype='0',conaffinity='0',mass='0')
    if object_kind=='fork':
        from .fork import add_fork,FORK_SPEC
        for i in range(2):w.remove(w.find(f"body[@name='package_{i}']"))
        add_fork(root)
        cfg.update(object_kind='fork',object_body='fork',fork_spec=FORK_SPEC,sources=[[.38,-.2,.874]],targets=[])
    else:cfg['object_kind']='packages'
    add_workcell(root);human=HumanRig(**(human_spec or {}));human.add_to_scene(root)
    # Fixed optical mounts on the moving palms: an adaptation, not calibrated W01 hardware.
    for side in ('left','right'):
        b=root.find(f".//body[@name='{side}_hand_C_MC']")
        sign=1 if side=='left' else -1
        p=np.array([-.025,sign*.085,-.04]);target=np.array([.19,sign*.075,.026]);z=p-target;z/=np.linalg.norm(z)
        up=np.array([-.939,sign*.290,-.186]);x=np.cross(up,z);x/=np.linalg.norm(x);y=np.cross(z,x)
        sub(b,'camera',name=side+'_wrist',pos=numbers(p),xyaxes=numbers(np.r_[x,y]),fovy='85')
        sub(b,'geom',name=side+'_camera_shell',type='box',pos=numbers(p),size='.012 .020 .009',rgba='.035 .04 .045 1',contype='0',conaffinity='0',mass='0')
    yaw=-.65;pitch=.85
    root.find(".//camera[@name='robot_head']").set('xyaxes',numbers([np.sin(yaw),-np.cos(yaw),0,np.sin(pitch)*np.cos(yaw),np.sin(pitch)*np.sin(yaw),np.cos(pitch)]))
    visual=root.find('visual');sub(visual,'headlight',ambient='.42 .42 .43',diffuse='.5 .5 .5',specular='.05 .05 .05');sub(visual,'map',znear='.01',zfar='20')
    visual.find('global').set('offwidth','1280');visual.find('global').set('offheight','960')
    for name,pos,target,fovy in [('overview',[2.7,-3.5,2.25],[.65,-.18,1.0],45),('front',[-1.6,-2.4,1.9],[.7,-.1,1.0],47),('human',[.20,-1.4,1.85],[1.0,.1,1.03],45),('hand_closeup',[.85,-1.10,1.30],[.32,-.32,.96],42)]:
        c=w.find(f"camera[@name='{name}']")
        if c is None:c=sub(w,'camera',name=name)
        p=np.array(pos);z=p-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        c.set('pos',numbers(pos));c.set('xyaxes',numbers(np.r_[x,y]));c.set('fovy',str(fovy))
    # Explicit conservative actuator effort caps for hand experiments.
    for a in root.findall('actuator/position'):
        if a.get('name','').endswith('_ctrl'):
            cap=.6 if any(s in a.get('name') for s in ['PIP','DIP','_IP_','pinky_CMC']) else 2.
            a.set('forcerange',f'-{cap} {cap}')
    E.indent(root);E.ElementTree(root).write(path,encoding='unicode')
    return path,human,cfg
