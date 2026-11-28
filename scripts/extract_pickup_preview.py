"""Extract the pickup interval from a verified full recording; never resimulate."""
import argparse,hashlib,json
from pathlib import Path
from PIL import Image,ImageSequence

def extract(episode):
    out=Path(episode);events=json.loads((out/'events.json').read_text())
    end=next(e['time'] for e in events if e['after']=='present_handle')
    checks=json.loads((out/'handover_checks.json').read_text())
    end=max(end,checks.get('measurements',{}).get('pickup_hold_window_s',[0,end])[1])
    index=json.loads((out/'preview_frames.json').read_text());selected=[r for r in index if r['time']<end-1e-8]
    if not selected or selected[0]['time']!=0:raise ValueError('Missing pickup interval')
    frames=[];durations=[]
    with Image.open(out/'preview.gif') as source:
        for i,frame in enumerate(ImageSequence.Iterator(source)):
            if i>=len(selected):break
            frames.append(frame.convert('RGB'));durations.append(frame.info.get('duration',100))
    if len(frames)!=len(selected):raise ValueError('Preview/index length mismatch')
    # The audit window can end between 10 Hz frames; keep its true end time.
    durations[-1]=round(1000*(end-selected[-1]['time']))
    if durations[-1]<=0 or abs(sum(durations)/1000-end)>.001:raise ValueError('Excerpt playback clock differs from simulation')
    frames[0].save(out/'pickup_preview.webp',save_all=True,append_images=frames[1:],duration=durations,loop=0,quality=90,method=3)
    frames[0].save(out/'pickup_initial.png');frames[-1].save(out/'pickup_hold.png')
    measurements=json.loads((out/'measurements.json').read_text())
    lift_start=next(row['time'] for row in measurements if row['phase']=='lift')
    grip=min(range(len(selected)),key=lambda i:abs(selected[i]['time']-lift_start));frames[grip].save(out/'pickup_grip.png')
    names=['handover_checks.json','measurements.json','trajectory.h5','preview.gif','preview_frames.json','events.json','pickup_preview.webp','pickup_initial.png','pickup_hold.png','pickup_grip.png']
    result=dict(schema_version=1,role='Pickup excerpt of this complete recording',start_s=0.,end_s=end,
                duration_ms=sum(durations),frames=selected,grip_time_s=selected[grip]['time'],lift_start_s=lift_start,simulation_states_modified=False,
                artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in names})
    (out/'pickup_preview.json').write_text(json.dumps(result,indent=2)+'\n');print('Pickup excerpt:',len(frames),'frames',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');extract(p.parse_args().episode)
