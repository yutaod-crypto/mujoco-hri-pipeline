import itertools,json
from pathlib import Path
import mujoco,numpy as np,pytest
from hri_benchmark import improvement as I
from hri_benchmark.convex_clearance import ConvexClearance


def test_separation_survives_native_zero_without_inventing_overlap_distance(monkeypatch):
    vertices=' '.join(map(str,np.array(list(itertools.product((-.1,.1),repeat=3))).ravel()))
    m=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="cube" vertex="{vertices}"/></asset><worldbody><geom type="mesh" mesh="cube"/><geom type="box" size=".05 .05 .05" pos=".25 0 0"/></worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);query=ConvexClearance(m)
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *args:0.)
    assert query.distance(d,0,1,.2)==pytest.approx(.1,abs=1e-7)
    m.geom_pos[1,0]=.12;mujoco.mj_forward(m,d)
    assert query.separating_bound(d,0,1)<0
    assert query.distance(d,0,1,.2)==0  # Ambiguous native zero stays ambiguous.


def test_paired_admission_rejects_missing_cases_regressions_and_no_improvement():
    rows=lambda values:[dict(case=k,passed=v) for k,v in values.items()]
    baseline=rows(dict(a=True,b=False))
    assert I.paired_comparison(baseline,rows(dict(a=True,b=True)),['a','b'])['strict_improvement']
    assert not I.paired_comparison(baseline,rows(dict(a=True)),['a','b'])['strict_improvement']
    assert not I.paired_comparison(baseline,rows(dict(a=False,b=True)),['a','b'])['strict_improvement']
    assert not I.paired_comparison(baseline,baseline,['a','b'])['strict_improvement']


def test_study_counts_failures_requires_replay_and_freezes_inputs(tmp_path,monkeypatch):
    from hri_benchmark import h103_practice as P
    root=tmp_path/'project';root.mkdir();fixed=root/'contract.json';fixed.write_text('original')
    monkeypatch.setattr(I,'ROOT',root);monkeypatch.setattr(I,'frozen_inputs',lambda:['contract.json'])
    study=tmp_path/'study';I.create_study(study,budget=5)
    controller=tmp_path/'controller.py';controller.write_text('def action(*args): return {}, "test"\n')
    candidate=dict(id='test',kind='cup');outcomes=iter([False,True,True,True])
    def run(*args,**kwargs):
        out=Path(kwargs['out']);out.mkdir();passed=next(outcomes)
        return out,dict(component_passed=passed,checks=dict(unsupported_retention=passed),full_task_success=False)
    monkeypatch.setattr(P,'run',run);monkeypatch.setattr(P,'replay',lambda out:dict(passed=True))
    with pytest.raises(ValueError,match='baseline'):I.evaluate_revision(study,'premature',candidate,controller_path=controller)
    baseline=I.evaluate_revision(study,'baseline',candidate,controller_path=controller,baseline=True)
    assert len(baseline['case_results'])==1 and not baseline['admitted']
    revision=I.evaluate_revision(study,'fixed',candidate,controller_path=controller)
    assert revision['admitted'] and revision['paired_comparison']['strict_improvement']
    assert I.summary(study)['attempts']==3 and I.summary(study)['failed']==1
    assert I.summary(study)['full_task_collection_enabled'] is False
    monkeypatch.setattr(P,'replay',lambda out:dict(passed=False))
    rejected=I.evaluate_revision(study,'bad_replay',candidate,controller_path=controller)
    assert not rejected['admitted'] and I.summary(study)['attempts']==4
    with pytest.raises(ValueError,match='budget'):I.evaluate_revision(study,'over_budget',candidate,controller_path=controller)
    fixed.write_text('changed')
    with pytest.raises(ValueError,match='Frozen'):I.assert_frozen(json.loads((study/'study.json').read_text()))


def test_distributed_support_force_is_summed_before_thresholding():
    from hri_benchmark.h103_contact_summary import aggregate_contacts
    rows=[dict(other_body='world',other_geom='fixture_cart_top',normal_force_n=.7848/101,position_world=[.15,-.53,.76],fixture=True) for _ in range(101)]
    rows+=[dict(other_body='right_thumb_DP',other_geom='thumb_pad',normal_force_n=.004,position_world=[0,0,0],fixture=False) for _ in range(20)]
    contacts,supports,fingers=aggregate_contacts(rows)
    assert supports==['fixture_cart_top']
    assert contacts[0]['normal_force_n']==pytest.approx(.7848)
    assert contacts[0]['contact_points']==101
    assert contacts[0]['position_world']==pytest.approx([.15,-.53,.76])
    assert fingers['thumb']==pytest.approx(.08)
