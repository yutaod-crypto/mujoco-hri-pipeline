"""Synthetic review admission fixtures, never simulation evidence."""
import hashlib,importlib.util,json
import pytest
from hri_benchmark.scene import ROOT

spec=importlib.util.spec_from_file_location('success_review',ROOT/'scripts/h103_success_review.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def fixture(tmp_path):
 out=tmp_path/'demonstrations/synthetic';out.mkdir(parents=True)
 hashes={}
 for n in ('scene.xml','trajectory.h5','plate_action.webm'):
  (out/n).write_bytes(b'synthetic test fixture');hashes[n]=hashlib.sha256((out/n).read_bytes()).hexdigest()
 write=lambda n,v:(out/n).write_text(json.dumps(v))
 write('report.json',dict(component_passed=True,coordination=dict(swept_gate_enabled=True),scope='transfer',duration_s=50.,maxima=dict(force_n=12.),artifact_sha256=hashes))
 write('replay_report.json',dict(passed=True,artifact_sha256=hashes));write('review_manifest.json',dict(artifact_sha256=hashes))
 write('events.json',[dict(event='left_lower',time_s=18),dict(event='right_close',time_s=29),dict(event='right_lower_cart',time_s=44)])
 (tmp_path/'review.html').write_text('<nav></nav><!-- H103 COMPONENT START --><section>Keep cup</section>')
 return out,write,hashes,dict(episode='demonstrations/synthetic')


def test_harder_review_requires_recorded_human_and_independent_data_audits(tmp_path):
 out,write,hashes,selection=fixture(tmp_path)
 original=(tmp_path/'review.html').read_text()
 with pytest.raises(FileNotFoundError):review.build_selected(tmp_path,selection)
 assert (tmp_path/'review.html').read_text()==original
 for name in ('coordination_audit.json','dining_motion_report.json','data_quality.json'):
  write(name,dict(passed=True,checks=dict(verified=True),artifact_sha256=hashes,actual_entry_s=18.,pose_source='planned geometry only; no physics execution'))
 with pytest.raises(ValueError,match='Recorded human motion'):review.build_selected(tmp_path,selection)
 assert (tmp_path/'review.html').read_text()==original
 write('dining_motion_report.json',dict(passed=True,checks=dict(verified=True),artifact_sha256=hashes,pose_source='recorded physics execution'))
 write('data_quality.json',dict(passed=True,checks=dict(camera_complete=False)))
 with pytest.raises(ValueError,match='Harder-case audit rejected'):review.build_selected(tmp_path,selection)
 write('data_quality.json',dict(passed=True,checks=dict(camera_complete=True)))
 assert review.build_selected(tmp_path,selection)
 assert review.build_selected(tmp_path,selection)
 page=(tmp_path/'review.html').read_text()
 assert page.count('id="h103-bimanual"')==1 and 'Observe / wait' in page and '18.00 s' in page
 assert 'This is a plate component' in page and 'Keep cup' in page


def test_passing_flags_do_not_override_changed_audit_inputs(tmp_path):
 out,write,hashes,selection=fixture(tmp_path)
 for n in ('coordination_audit.json','dining_motion_report.json','data_quality.json'):
  write(n,dict(passed=True,checks=dict(verified=True),artifact_sha256={'scene.xml':'invalid'},actual_entry_s=18.,pose_source='recorded physics execution'))
 with pytest.raises(ValueError,match='Changed independent evidence'):review.build_selected(tmp_path,selection)


def test_food_render_binding_requires_unchanged_audit(tmp_path):
 out,write,hashes,selection=fixture(tmp_path)
 for n in ('coordination_audit.json','dining_motion_report.json','data_quality.json'):
  write(n,dict(passed=True,checks=dict(verified=True),artifact_sha256=hashes,actual_entry_s=18.,pose_source='recorded physics execution'))
 write('presentation.json',dict(mode='render_only'))
 with pytest.raises(FileNotFoundError):review.build_selected(tmp_path,selection)
 digest=hashlib.sha256((out/'presentation.json').read_bytes()).hexdigest()
 write('food_presentation_audit.json',dict(passed=True,checks=dict(centered=True),artifact_sha256={'presentation.json':digest}))
 assert review.build_selected(tmp_path,selection)
 write('presentation.json',dict(mode='render_only',bindings='changed'))
 with pytest.raises(ValueError,match='Changed food presentation'):review.build_selected(tmp_path,selection)
