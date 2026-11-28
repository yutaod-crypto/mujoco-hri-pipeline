"""Record/replay the explicit shared-workspace dining context (no plate grasp)."""
import argparse,json,hashlib,shutil
from pathlib import Path
from hri_benchmark.scene import ROOT
from hri_benchmark.h103_shared_workspace import CONFIG
from h103_dining_motion import record,replay

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('record','replay'));p.add_argument('out',type=Path);p.add_argument('--no-render',action='store_true');a=p.parse_args()
 if a.command=='record':
  if a.out.exists():raise SystemExit('Preserve prior attempts: use a fresh output directory')
  spec=json.loads(CONFIG.read_text());a.out.mkdir(parents=True)
  hashes={}
  for source in [*sorted((ROOT/'src/hri_benchmark').glob('*.py')),ROOT/'scripts/h103_shared_scene.py',ROOT/'scripts/h103_dining_motion.py',ROOT/'scripts/h103_screen_shared.py',CONFIG,*sorted((ROOT/'configs/dining_grips').glob('*.json'))]:
   rel=source.relative_to(ROOT);target=a.out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);hashes[str(rel)]=hashlib.sha256(source.read_bytes()).hexdigest()
  (a.out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
  report=record(a.out,float(spec['duration_s']),not a.no_render,shared_spec=spec)
 else:report=replay(a.out)
 raise SystemExit(0 if report['passed'] else 1)
