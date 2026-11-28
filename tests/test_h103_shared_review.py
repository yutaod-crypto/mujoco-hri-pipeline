"""Synthetic review fixtures; never demonstration evidence."""
import hashlib,importlib.util,json
from pathlib import Path
import pytest
from hri_benchmark.scene import ROOT

spec=importlib.util.spec_from_file_location('h103_shared_review',ROOT/'scripts/h103_shared_review.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def test_context_review_keeps_scope_and_requires_all_evidence(tmp_path):
 out=tmp_path/'evaluations/context';out.mkdir(parents=True);(tmp_path/'configs').mkdir()
 (out/'scene.xml').write_text('synthetic fixture');hashes={'scene.xml':hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest()}
 reports=('dining_motion_report.json','dining_replay_report.json','anatomy_access_report.json')
 for name in reports:(out/name).write_text(json.dumps(dict(passed=True,checks={'synthetic':True},artifact_sha256=hashes)))
 (out/'review_manifest.json').write_text(json.dumps({'artifacts':hashes}))
 (tmp_path/'configs/h103_shared_review.json').write_text(json.dumps({'episode':'evaluations/context'}))
 (tmp_path/'review.html').write_text('<header><a href="#h103-cup">Cup</a></header><!-- H103 COMPONENT END --><section id="handover">Keep</section>')
 assert review.update(tmp_path) and review.update(tmp_path)
 page=(tmp_path/'review.html').read_text();assert page.count('id="h103-shared"')==1 and page.count('href="#h103-shared"')==1
 assert 'no plate pickup shown' in page and 'id="handover"' in page
 report=json.loads((out/reports[2]).read_text());report['checks']['synthetic']=False;(out/reports[2]).write_text(json.dumps(report))
 with pytest.raises(ValueError,match='checks failed'):review.update(tmp_path)
 report['checks']['synthetic']=True;(out/reports[2]).write_text(json.dumps(report));(out/'scene.xml').write_text('changed')
 with pytest.raises(ValueError,match='Stale'):review.update(tmp_path)
