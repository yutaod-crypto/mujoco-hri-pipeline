"""Synthetic gate fixtures only; never used as demonstration evidence."""
import hashlib,importlib.util,json
from pathlib import Path
import pytest
from hri_benchmark.scene import ROOT

spec=importlib.util.spec_from_file_location('update_h103_review',ROOT/'scripts/update_h103_review.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)

def test_component_review_rejects_stale_or_failed_evidence(tmp_path):
    write=lambda p,v:p.write_text(json.dumps(v))
    study=tmp_path/'evaluations/study';episode=study/'revisions/fixed/nominal';episode.mkdir(parents=True)
    (tmp_path/'configs').mkdir();write(tmp_path/'configs/h103_review.json',dict(study='evaluations/study',revision='fixed'))
    write(study/'study.json',dict(admitted_revisions=['fixed'],cases=[dict(id='nominal',split='development')]))
    write(episode.parent/'revision.json',dict(admitted=True,paired_comparison=dict(strict_improvement=True)))
    hashes={}
    for filename in ('scene.xml','trajectory.h5','actions.json','robot_action.webp'):
        (episode/filename).write_bytes(b'synthetic fixture');hashes[filename]=hashlib.sha256(b'synthetic fixture').hexdigest()
    report=dict(component_passed=True,checks=dict(retention=True),duration_s=15.,peak_finger_force_n=3.,artifact_sha256=hashes)
    write(episode/'report.json',report);write(episode/'replay_report.json',dict(passed=True,artifact_sha256=hashes));write(episode/'review_manifest.json',dict(artifacts=hashes,playback_rate=1.))
    (tmp_path/'review.html').write_text('<html><title>Review</title><header>Existing</header><section id="handover">Preserve</section></html>')
    assert review.update(tmp_path);assert review.update(tmp_path)
    page=(tmp_path/'review.html').read_text();assert page.count('id="h103-cup"')==1 and 'id="handover"' in page
    report['checks']['retention']=False;write(episode/'report.json',report)
    with pytest.raises(ValueError,match='failed'):review.update(tmp_path)
    report['checks']['retention']=True;write(episode/'report.json',report)
    (episode/'trajectory.h5').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Stale'):review.update(tmp_path)
