"""Prepare or resume a versioned collection without changing the curated review."""
import argparse,json
from pathlib import Path
from hri_benchmark.collection import collect,prepare,read,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','run','status']);p.add_argument('config',type=Path)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--limit',type=int)
    p.add_argument('--render',action='store_true',help='Export all previews and robot camera arrays for each success; requires much more storage')
    p.add_argument('--retry-failed',action='store_true',help='Append attempts without discarding previous failures')
    p.add_argument('--timeout-s',type=float,default=1800)
    a=p.parse_args();config=read(a.config)
    if a.stage=='run':destination,result=collect(config,a.workers,a.limit,a.render,a.retry_failed,a.timeout_s)
    else:
        destination,manifest=prepare(config);result=summarize(destination,manifest)
    print(json.dumps(dict(summary=str(destination/'summary.json'),requested=result['requested_resets'],counts=result['counts']),indent=2))
    return 0 if a.stage!='run' or not (result['counts']['failed'] or result['counts']['corrupt']) else 1

if __name__=='__main__':raise SystemExit(main())
