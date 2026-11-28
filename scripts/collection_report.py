"""Show all sampled resets separately from the success-only motion review."""
import argparse,html,itertools,json
from pathlib import Path
import h5py,mujoco,numpy as np
from scipy.spatial import ConvexHull
from hri_benchmark.scene import ROOT


def build(destination):
    data=json.loads((destination/'summary.json').read_text());panels=[];all_points=[]
    for row in data['cases']:
        accepted=row.get('accepted');ep=ROOT/accepted['episode'] if accepted else None
        if ep is None:
            status=destination/'cases'/row['id']/'status.json'
            if status.exists():
                attempts=json.loads(status.read_text())['attempts']
                if attempts:
                    search=ROOT/attempts[-1]['search_record']
                    if search.exists():
                        candidates=json.loads(search.read_text())['candidates']
                        if candidates:ep=ROOT/candidates[0]['episode']
        polygons=[];recorded_position=None
        if ep and (ep/'trajectory.h5').exists():
            model=mujoco.MjModel.from_xml_path(str(ep/'scene.xml'));state=mujoco.MjData(model)
            with h5py.File(ep/'trajectory.h5') as f:
                for name in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(state,name)[:]=f['initial_'+name][()]
            mujoco.mj_forward(model,state)
            recorded_position=state.xpos[model.body('fork').id].tolist()
            for g in range(model.ngeom):
                name=model.geom(g).name or ''
                if not name.startswith(('fork_','fixture_fork_rest_')):continue
                if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Reset diagram needs a geometry adapter for non-box fork parts')
                corners=np.array(list(itertools.product([-1,1],repeat=3)))*model.geom_size[g]
                xy=(corners@state.geom_xmat[g].reshape(3,3).T+state.geom_xpos[g])[:,:2]
                xy=xy[ConvexHull(xy).vertices];all_points.extend(xy.tolist())
                color='#226da0' if name=='fork_handle_marker' else '#b4b7b8' if name.startswith('fixture_') else '#253d46'
                polygons.append((xy,color))
        panels.append((row,ep,polygons,recorded_position))
    points=np.array(all_points);low=np.min(points,axis=0)-.02 if len(points) else np.array([.2,-.4]);high=np.max(points,axis=0)+.02 if len(points) else np.array([.5,-.2])
    # Identical bounds, equal metric scaling and a scale bar in every panel.
    scale=min(340/(high[0]-low[0]),180/(high[1]-low[1]))
    def xy(p):return 30+(p[0]-low[0])*scale,30+(high[1]-p[1])*scale
    parts=['<!doctype html><meta charset="utf-8"><title>Fork reset collection</title><link rel="icon" href="data:,"><style>body{font:16px/1.5 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;background:#f7f8f7;color:#20343b}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}article{background:white;border:1px solid #cad5d8;border-radius:8px;padding:18px}svg{width:100%;height:auto}td,th{padding:8px;text-align:left;border-bottom:1px solid #cad5d8}a{color:#146c83}small{color:#536970}</style>']
    parts.append(f'<h1>Fork reset collection · development pilot</h1><p>Population: all {data["requested_resets"]} requested resets. {data["counts"]["succeeded"]} independently verified fresh executions. This small set does not establish broad reset robustness.</p><p>Top-down initial fork and support-rest geometry from saved states, at identical world bounds and metric scale. These diagrams are not motion recordings. Gray: support rests; dark: fork; blue: handle marker.</p><div class="grid">')
    for row,ep,polygons,recorded_position in panels:
        svg=['<svg viewBox="0 0 400 270" role="img" aria-label="Recorded top-down initial object geometry"><rect x="1" y="1" width="398" height="268" fill="#faf9f3" stroke="#d5ddd8"/>']
        for points,color in sorted(polygons,key=lambda p:0 if p[1]=='#b4b7b8' else 1 if p[1]=='#253d46' else 2):
            coordinates=' '.join(f'{x:.2f},{y:.2f}' for x,y in map(xy,points));svg.append(f'<polygon points="{coordinates}" fill="{color}"/>')
        length=.05*scale;svg.append(f'<path d="M30 232h{length:.2f}" stroke="#20343b" stroke-width="3"/><text x="30" y="254" font-size="12">50 mm · world +X →</text></svg>')
        actual=row.get('accepted',{});actual=actual or {};position=recorded_position if recorded_position is not None else row['requested_pose']['position'];origin_label='Recorded initial origin' if recorded_position is not None else 'Requested origin (no recorded reset)'
        parts.append(f'<article><h2>{html.escape(row["id"])}</h2><b>{html.escape(row["state"])}</b>'+''.join(svg)+f'<p>{origin_label}: {position} m</p>')
        if ep:parts.append(f'<small>Recorded geometry source: {html.escape(ep.name)}</small>')
        if actual:parts.append(f'<p>{actual["duration_s"]:.2f} s · exact replay and physical/human-motion checks passed · camera export pending.</p><a href="../../{actual["episode"]}/handover_checks.json">Physical checks</a>')
        elif row.get('error'):parts.append(f'<p>{html.escape(row["failure_stage"] or "failure")}: {html.escape(row["error"])}</p>')
        parts.append('</article>')
    parts.append('</div><p><a href="summary.json">All-reset summary and episode references</a> · <a href="manifest.json">Frozen cases and code/input hashes</a> · <a href="../../docs/scaling_pipeline.md">Scaling plan and limitations</a> · <a href="../../review.html">Curated motion review</a></p><p>State/action pilot only; no new RGB-D data in this collection. Visual acceptance remains pending.</p>')
    (destination/'report.html').write_text(''.join(parts));print(destination/'report.html')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection',type=Path);build(p.parse_args().collection.resolve())
