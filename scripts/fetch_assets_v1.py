"""Fetch only pinned active v1 human and W01 firmware data, preserving hashes."""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
specs=[('makehuman','makehumancommunity/makehuman','a8bc2d54ff0ac92e78ff71431b1023eda42bf482',['LICENSE.ASSETS.md','LICENSE.md','makehuman/data/3dobjs/base.obj','makehuman/data/rigs/default.mhskel','makehuman/data/rigs/default_weights.mhw']),('sharpa','sharpa-robotics/sharpa-urdf-usd-xml','d2db0b8ba4aeb737e6274d4c4386e210eedfa1da',['wave_01/W01_firmware_joint_limits/'+n for n in ['README.md','firmware_lookup_tables.py','joint_soft_limits.py']])]
for vendor,repo,revision,paths in specs:
 records=[]
 for rel in paths:
  dest=ROOT/'assets/vendor'/vendor/rel;url=f'https://raw.githubusercontent.com/{repo}/{revision}/{rel}'
  if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(urllib.request.urlopen(url,timeout=30).read())
  records.append(dict(path=str(dest.relative_to(ROOT)),url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
 name='manifest.json' if vendor=='makehuman' else 'firmware_manifest.json'
 (ROOT/'assets/vendor'/vendor/name).write_text(json.dumps(dict(commit=revision,files=records),indent=2))
print('Pinned active v1 assets ready.')
