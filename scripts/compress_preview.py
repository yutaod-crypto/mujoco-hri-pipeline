"""Create a smaller browser playback derivative; retain the original GIF and timestamps."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageSequence,features
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
if not features.check('webp'):raise RuntimeError('Pillow WebP support unavailable')
with Image.open(out/'preview.gif') as src:
 frames=[];durations=[]
 for frame in ImageSequence.Iterator(src):frames.append(frame.convert('RGB'));durations.append(frame.info.get('duration',100))
frames[0].save(out/'preview.webp',save_all=True,append_images=frames[1:],duration=durations,loop=0,quality=90,method=3)
(out/'preview_encoding.json').write_text(json.dumps(dict(source='preview.gif',browser_derivative='preview.webp',frames=len(frames),duration_ms=sum(durations),quality=90,simulation_states_modified=False),indent=2));print(len(frames),'frames,',round((out/'preview.webp').stat().st_size/1e6,2),'MB',flush=True)
