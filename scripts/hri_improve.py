"""Offline improvement harness: freeze -> propose -> practice -> diagnose -> admit."""
import argparse,json
from pathlib import Path
from hri_benchmark.improvement import create_study,evaluate_revision,summary,import_failed_baseline
from hri_benchmark.h103_practice import replay
if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 n=sub.add_parser('new');n.add_argument('study');n.add_argument('--budget',type=int,default=2);n.add_argument('--kind',choices=('cup','plate'),default='cup');n.add_argument('--lift-only',action='store_true')
 e=sub.add_parser('evaluate');e.add_argument('study');e.add_argument('name');e.add_argument('--candidates',required=True);e.add_argument('--index',type=int,default=0);e.add_argument('--effort',type=float,default=3.);e.add_argument('--controller');e.add_argument('--baseline',action='store_true')
 b=sub.add_parser('reuse-failed-baseline');b.add_argument('study');b.add_argument('episode')
 r=sub.add_parser('report');r.add_argument('study')
 r=sub.add_parser('replay');r.add_argument('episode')
 a=p.parse_args()
 if a.command=='new':result=create_study(a.study,a.budget,a.kind,not a.lift_only)
 elif a.command=='evaluate':
  candidates=json.loads(Path(a.candidates).read_text());candidate=candidates[a.index] if isinstance(candidates,list) else candidates
  result=evaluate_revision(a.study,a.name,candidate,a.effort,a.controller,a.baseline)
 elif a.command=='reuse-failed-baseline':result=import_failed_baseline(a.study,a.episode)
 elif a.command=='replay':result=replay(a.episode)
 else:result=summary(a.study)
 print(json.dumps(result,indent=2))
