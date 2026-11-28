"""Practice G1/W01 cup or plate actions; reports components separately from full H1-03."""
import argparse,json
from hri_benchmark.h103_practice import run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidates',required=True);p.add_argument('--index',type=int,default=0);p.add_argument('--effort',type=float,default=4.);p.add_argument('--place',action='store_true');p.add_argument('--out');a=p.parse_args()
 cs=json.load(open(a.candidates));c=cs[a.index] if isinstance(cs,list) else cs
 out,r=run(c,case=dict(id='nominal',kind=c['kind'],place=a.place),out=a.out,effort=a.effort)
 raise SystemExit(0 if r['component_passed'] else 1)
