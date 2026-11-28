"""Add only an admitted, hash-bound H1-03 component to the existing review."""
import hashlib,html,json,re
from pathlib import Path
from hri_benchmark.scene import ROOT


def update(root=ROOT):
    selection=root/'configs/h103_review.json'
    if not selection.exists():return False
    choice=json.loads(selection.read_text());study=root/choice['study'];name=choice['revision'];base=study/'revisions'/name
    ledger=json.loads((study/'study.json').read_text());revision=json.loads((base/'revision.json').read_text())
    if name not in ledger['admitted_revisions'] or not revision['admitted'] or not revision['paired_comparison']['strict_improvement']:raise ValueError('H1-03 revision not admitted')
    reports=[]
    for case in ledger['cases']:
        episode=base/case['id'];report=json.loads((episode/'report.json').read_text());replay=json.loads((episode/'replay_report.json').read_text())
        if not report['component_passed'] or not all(report['checks'].values()) or not replay['passed']:raise ValueError('Case evidence failed')
        for record in (report,replay):
            for filename,digest in record['artifact_sha256'].items():
                if hashlib.sha256((episode/filename).read_bytes()).hexdigest()!=digest:raise ValueError('Stale case evidence: '+filename)
        reports.append((case,episode,report))
    episode=base/choice.get('case','nominal');manifest=json.loads((episode/'review_manifest.json').read_text())
    for filename,digest in manifest['artifacts'].items():
        if hashlib.sha256((episode/filename).read_bytes()).hexdigest()!=digest:raise ValueError('Stale preview')
    if manifest['playback_rate']!=1.:raise ValueError('Review must use simulation speed')
    rel=episode.relative_to(root).as_posix();studyrel=study.relative_to(root).as_posix()
    rows=''.join(f'<tr><td>{html.escape(c["id"])}</td><td>{html.escape(c["split"])}</td><td>{r["duration_s"]:.2f} s</td><td>{r["peak_finger_force_n"]:.2f} N</td><td><a href="{p.relative_to(root).as_posix()}/report.json">Passed checks</a> · <a href="{p.relative_to(root).as_posix()}/replay_report.json">Fresh replay</a></td></tr>' for c,p,r in reports)
    block=f'''<!-- H103 COMPONENT START --><section id="h103-cup"><div class="eyebrow">H1-03 · Robot action component</div><h2>Returned cup → clearing cart</h2><span class="status passed">Pickup, carry, placement and release passed</span><span class="status partial">Full selective clearing still in development</span><p>The G1 closes thumb, index and middle fingers around the blue cup, lifts it about 10 cm, rotates the wrist while carrying, lowers it onto the cart, releases and retreats. Both diners continue moving with their incidental forks.</p><div class="playback"><img src="{rel}/robot_action.jpg" data-poster="{rel}/robot_action.jpg" data-animation="{rel}/robot_action.webp" alt="H1-03 cup pickup and cart placement, synchronized room and grasp views" width="1280" height="360"><div class="controls"><button type="button" class="play" aria-pressed="false">Play recording</button><span>15-second component · original simulation speed · visual review pending</span></div></div><div class="outcome"><p><b>What this validates:</b> physical cup manipulation, stable cart support, release and retreat. No sticky fingertips or cup attachments. Robot–human and robot–fixture contact checks pass; active tableware stays undisturbed.</p><p><b>Still missing from H1-03:</b> plate collection, physical later human return, reobservation and a second collection batch. This clip starts with the robot at an open pregrasp. It is not a complete table-clearing episode.</p></div><p class="evidence"><a href="{rel}/index.html">Action review and three-camera data</a><a href="docs/h103_action_improvement.md">Small improvement pipeline</a><a href="{studyrel}/study.json">All attempts and fixed budget</a></p><details><summary>Two tested initial states and improvement evidence</summary><div style="overflow-x:auto"><table><thead><tr><th>Case</th><th>Role</th><th>Duration</th><th>Peak finger load</th><th>Evidence</th></tr></thead><tbody>{rows}</tbody></table></div><p>One paired nominal improvement and one +3 mm validation reset. Both passed fresh command replay. This is a small development check, not broad robustness evidence. The archived baseline failed transport retention. Camera sequences are exported for the nominal case; the variation has state, action, oracle and contact records.</p><p class="evidence"><a href="{studyrel}/revisions/archived_baseline/revision.json">Baseline failure certificate</a><a href="{studyrel}/revisions/{name}/revision.json">Admission comparison</a></p></details></section><!-- H103 COMPONENT END -->'''
    path=root/'review.html';page=path.read_text();page=re.sub(r'<!-- H103 COMPONENT START -->.*?<!-- H103 COMPONENT END -->','',page,flags=re.S)
    page=page.replace('</header>','</header>\n'+block,1)
    page=re.sub(r'<title>.*?</title>','<title>HRI robot actions · Review</title>',page,count=1)
    page=re.sub(r'<header>.*?</header>','''<header><div class="eyebrow">G1 + Sharpa W01 · MuJoCo development review</div><h1>HRI robot actions</h1><p class="lede">H1-03 cup collection is a verified component. The fork examples below demonstrate complete handle-first handovers. Every section states its scope and remaining limitations.</p><nav aria-label="Review sections"><a href="#h103-cup">H1-03: cup to cart</a><a href="#pickup">Fork pickup</a><a href="#handover">Full fork handover</a><a href="#reset-variants">Fork initial-state variants</a></nav></header>''',page,count=1,flags=re.S)
    page=page.replace('The clearing cart is empty; plate collection has not run. No completed H1-03 task is shown.','The context-only clip has an empty cart. The cup-to-cart action above is separate; plate collection and full H1-03 remain incomplete.')
    path.write_text(page);return True

if __name__=='__main__':print('H1-03 component added:',update())
