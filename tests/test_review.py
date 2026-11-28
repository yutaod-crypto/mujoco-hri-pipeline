import hashlib
import json
from hri_benchmark.review import build_review, eligibility, REQUIRED_CHECKS, EVIDENCE_FILES


def save(path, value):
    path.write_text(json.dumps(value))


def test_positioning_and_assisted_success_do_not_appear(tmp_path):
    episodes = tmp_path / 'demonstrations'; episodes.mkdir()
    for name, report in [('positioning', dict(spatial_rendezvous_completed=True, sequence_completed=True)), ('assisted', dict(safe_slice_completion=True, object_attachment=True))]:
        p=episodes/name;p.mkdir();save(p/'report.json', report)
        (p/'preview.gif').write_bytes(b'diagnostic')
    result=build_review(tmp_path)
    page=(tmp_path/'review.html').read_text()
    assert result['displayed']==[] and result['reports_checked']==2
    assert 'No handover currently passes both physical and human-motion checks' in page
    assert '<img ' not in page and '<article>' not in page
    assert (episodes/'assisted/preview.gif').exists()


def candidate(tmp_path):
    # Synthetic schema fixture only; never copied to the project gallery.
    p=tmp_path/'fixture';p.mkdir()
    for name in EVIDENCE_FILES:(p/name).write_text('fixture')
    save(p/'report.json', dict(physical_handover_success=True, object_attachment=False))
    save(p/'replay.json',dict(passed=True))
    checks=dict(schema_version=1, **{k:True for k in REQUIRED_CHECKS},
                artifact_sha256={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in EVIDENCE_FILES},
                presentation={k:'Test fixture' for k in ('title','object','human_action','robot_action','outcome')})
    save(p/'handover_checks.json',checks);(p/'preview.gif').write_bytes(b'fixture')
    for name in ('execution.json','physics_audit.jsonl.gz'):(p/name).write_text('fixture')
    required=('complete_physics_audit','joint_limits','allowed_rotation_axes','connected_bones','joint_speed','joint_acceleration','wrist_speed','no_nonadjacent_arm_torso_penetration','no_human_fixture_contact','no_human_fixture_overlap')
    save(p/'human_motion_checks.json',dict(schema_version=1,passed=True,checks={k:True for k in required},artifact_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','execution.json','physics_audit.jsonl.gz')}))
    return p


def test_success_flag_without_complete_evidence_is_rejected(tmp_path):
    p=candidate(tmp_path)
    assert eligibility(p)[0]
    checks=json.loads((p/'handover_checks.json').read_text());checks['human_retention']=False
    save(p/'handover_checks.json',checks)
    assert not eligibility(p)[0]


def test_stale_checks_cannot_promote_a_different_recording(tmp_path):
    p=candidate(tmp_path)
    (p/'trajectory.h5').write_bytes(b'changed')
    assert not eligibility(p)[0]


def test_changed_human_inputs_invalidate_transfer_evidence(tmp_path):
    p=candidate(tmp_path)
    save(p/'human_inputs.json', [{'time': 0, 'parameters': [0]}])
    checks=json.loads((p/'handover_checks.json').read_text())
    checks['artifact_sha256']['human_inputs.json']=hashlib.sha256((p/'human_inputs.json').read_bytes()).hexdigest()
    save(p/'handover_checks.json',checks)
    assert eligibility(p)[0]
    save(p/'human_inputs.json', [{'time': 0, 'parameters': [1]}])
    assert not eligibility(p)[0]


def test_impossible_human_motion_cannot_be_promoted_by_physical_success(tmp_path):
    p=candidate(tmp_path)
    motion=json.loads((p/"human_motion_checks.json").read_text())
    motion["checks"]["allowed_rotation_axes"]=False
    save(p/"human_motion_checks.json",motion)
    assert not eligibility(p)[0]

def test_stale_human_motion_evidence_is_rejected(tmp_path):
    p=candidate(tmp_path)
    (p/"execution.json").write_text("different human")
    assert not eligibility(p)[0]


def test_old_human_motion_cannot_reappear_through_pickup_or_timing_selection(tmp_path):
    episode=tmp_path/'demonstrations'/'old';episode.mkdir(parents=True)
    save(episode/'report.json',dict(physical_pickup=True));(episode/'preview.gif').write_bytes(b'old')
    (tmp_path/'configs').mkdir();save(tmp_path/'configs/review_examples.json',dict(pickup='old',coordination='old'))
    build_review(tmp_path)
    assert '<img ' not in (tmp_path/'review.html').read_text()


def test_new_object_goal_is_required_even_with_old_physical_flags(tmp_path):
    p=candidate(tmp_path)
    save(p/'execution.json',{'planning':{'goal':{'final_owner':'human'}}})
    for name in ('handover_checks.json','human_motion_checks.json'):
        report=json.loads((p/name).read_text());report['artifact_sha256']['execution.json']=hashlib.sha256((p/'execution.json').read_bytes()).hexdigest();save(p/name,report)
    assert eligibility(p)==(False,'Declared object goal has not passed')
    checks=json.loads((p/'handover_checks.json').read_text());checks['declared_object_goal']=True;save(p/'handover_checks.json',checks)
    assert eligibility(p)[0]


def collection_fixture(root):
    episodes = root / 'demonstrations'; episodes.mkdir()
    pose = dict(position=[.34, -.3, .88], quaternion_wxyz=[1., 0., 0., 0.])
    for name, position in [('reference', [.32, -.3, .88]), ('changed', [.34, -.3, .88])]:
        episode = candidate(root); episode = episode.rename(episodes / name)
        reset = dict(position=position, quaternion_wxyz=[1., 0., 0., 0.])
        save(episode / 'execution.json', dict(planning=dict(initial_object_pose=reset)))
        save(episode / 'task_definition.json', dict(task_id='fork', planning=dict(initial_object_pose=reset)))
        report = json.loads((episode / 'report.json').read_text()); report['duration_s'] = 23.16
        save(episode / 'report.json', report)
        for filename in ('handover_checks.json', 'human_motion_checks.json'):
            checks = json.loads((episode / filename).read_text())
            checks['declared_object_goal'] = True
            checks['artifact_sha256']['execution.json'] = hashlib.sha256((episode / 'execution.json').read_bytes()).hexdigest()
            if filename == 'handover_checks.json':
                checks['artifact_sha256']['report.json'] = hashlib.sha256((episode / 'report.json').read_bytes()).hexdigest()
            save(episode / filename, checks)
        save(episode / 'preview_encoding.json', dict(simulation_states_modified=False, duration_ms=23160))
        (episode / 'preview.webp').write_bytes(b'fixture'); (episode / 'initial.png').write_bytes(b'fixture')
    episode = episodes / 'changed'
    case = dict(id='x_plus_20mm', state='succeeded', requested_pose=pose, accepted=dict(
        episode='demonstrations/changed', actual_initial_pose=pose,
        **{key: hashlib.sha256((episode / filename).read_bytes()).hexdigest() for filename, key in (
            ('task_definition.json', 'definition_sha256'), ('handover_checks.json', 'handover_checks_sha256'),
            ('human_motion_checks.json', 'human_motion_checks_sha256'))}))
    collection = root / 'collections' / 'pilot'; collection.mkdir(parents=True)
    frozen = collection / 'cases/x_plus_20mm/definition.json'; frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps(json.loads((episode / 'task_definition.json').read_text()), indent=2) + '\n')
    case['accepted']['definition_sha256'] = hashlib.sha256(frozen.read_bytes()).hexdigest()
    summary = dict(cases=[case]); save(collection / 'summary.json', summary)
    (root / 'configs').mkdir()
    save(root / 'configs/review_examples.json', dict(handover='reference', reset_variations=[dict(collection='pilot', case='x_plus_20mm')]))
    return episode, collection, summary


def test_verified_collection_variant_is_separate_from_reference(tmp_path):
    collection_fixture(tmp_path)
    audit = build_review(tmp_path)
    page = (tmp_path / 'review.html').read_text()
    assert audit['displayed'] == ['reference', 'changed']
    assert audit['reference'] == ['reference'] and audit['reports_checked'] == 2
    assert audit['excluded'] == [] and audit['rejected_reset_variations'] == []
    assert len(audit['reset_variations']) == 1
    assert 'Fork: +20 mm along world X' in page
    assert page.count('id="reset-variants"') == 1
    assert page.count('data-episode="changed"') == 1
    assert 'Mounted head/wrist camera export remains pending' in page


def test_collection_metadata_cannot_override_physical_failure(tmp_path):
    episode, _, _ = collection_fixture(tmp_path)
    report = json.loads((episode / 'report.json').read_text()); report['physical_handover_success'] = False
    save(episode / 'report.json', report)
    audit = build_review(tmp_path)
    assert audit['displayed'] == ['reference']
    assert len(audit['rejected_reset_variations']) == 1
    assert 'data-episode="changed"' not in (tmp_path / 'review.html').read_text()


def test_inconsistent_reset_or_stale_collection_evidence_is_rejected(tmp_path):
    from copy import deepcopy
    from hri_benchmark.review import reset_variation
    import pytest
    episode, collection, original = collection_fixture(tmp_path)
    reference = tmp_path / 'demonstrations/reference'
    verified = dict(reference=reference, changed=episode)
    spec = dict(collection='pilot', case='x_plus_20mm')
    for mutation in ('requested_reset', 'actual_reset', 'stale_hash', 'failed_case', 'forecast'):
        summary = deepcopy(original); case = summary['cases'][0]
        if mutation == 'requested_reset': case['requested_pose']['position'][0] = .5
        elif mutation == 'actual_reset': case['accepted']['actual_initial_pose']['position'][0] = .5
        elif mutation == 'stale_hash': case['accepted']['handover_checks_sha256'] = 'stale'
        elif mutation == 'failed_case': case['state'] = 'failed'
        elif mutation == 'forecast': case['accepted']['episode'] = 'demonstrations/forecast'
        save(collection / 'summary.json', summary)
        with pytest.raises(ValueError): reset_variation(tmp_path, spec, reference, verified)


def test_sped_up_preview_cannot_be_promoted_as_original_timing(tmp_path):
    episode, _, _ = collection_fixture(tmp_path)
    save(episode / 'preview_encoding.json', dict(simulation_states_modified=False, duration_ms=11580))
    audit = build_review(tmp_path)
    assert audit['displayed'] == ['reference']
    assert 'original-speed' in audit['rejected_reset_variations'][0]['reason']


def test_repeated_selection_does_not_duplicate_a_recording(tmp_path):
    collection_fixture(tmp_path)
    path = tmp_path / 'configs/review_examples.json'; selection = json.loads(path.read_text())
    selection['reset_variations'] *= 2; save(path, selection)
    audit = build_review(tmp_path)
    assert audit['displayed'] == ['reference', 'changed']
    assert audit['rejected_reset_variations'][0]['reason'] == 'Duplicate variant selection'
