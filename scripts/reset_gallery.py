"""Generate a reset manifest from actual recorded initial object poses."""
import json
from pathlib import Path
import h5py
from hri_benchmark.scene import ROOT

def box(x,y,hx,hy):return [[x-hx,y-hy],[x+hx,y-hy],[x+hx,y+hy],[x-hx,y+hy]]
manifest={'title':'Actual recorded reset layouts (all attempts)','population':'All recorded attempts; debug versions and paired policies included, not independent scene samples',
          'bounds_xy':[-.1,1.,-.8,.4],'object_colors':{'package_0':'#ed8d1f','package_1':'#2e9ebf','human_hand':'#a56640'},
          'fixtures':[{'name':'counter top','polygon_xy':box(.48,-.20,.30,.48)}],'episodes':[]}
for path in sorted((ROOT/'demonstrations').glob('*/episode.h5')):
    with h5py.File(path) as f:
        meta=json.loads(f.attrs['metadata']);objects=[]
        for i,pos in enumerate(f['objects'][0]):objects.append({'name':f'package_{i}','polygon_xy':box(pos[0],pos[1],.025,.025)})
        pos=f['human_hand'][0];objects.append({'name':'human_hand','polygon_xy':box(pos[0],pos[1],.045,.035)})
        manifest['episodes'].append({'id':path.parent.name,'seed':meta['seed'],'objects':objects,'video':'../'+str(path.parent.relative_to(ROOT))+'/web/index.html'})
(ROOT/'evaluations/reset_manifest.json').write_text(json.dumps(manifest,indent=2))
