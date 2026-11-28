"""Build a curated review; retain complete evidence checks for handover success."""
from hri_benchmark.scene import ROOT
from hri_benchmark.review import build_review
if __name__=='__main__':
    r=build_review(ROOT)
    from update_h103_review import update
    update(ROOT)
    from h103_shared_review import update as update_shared
    update_shared(ROOT)
    from h103_bimanual_review import build as update_bimanual
    if (ROOT/"experiments/h103_bimanual_20261126/attempts.json").exists():update_bimanual(ROOT)
    print(f"{ROOT / 'review.html'}: {len(r['displayed'])} verified handovers; {len(r['diagnostics'])} selected diagnostics")
