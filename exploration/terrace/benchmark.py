"""Paired rubble variations. Both policy and planning baselines include ascent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from .run import simulate

METHODS=(('frontier','original'),('frontier','rule'),('nearest','fig3'),('frontier','fig3'))


def task(item):
    root,seed,mode,policy=item
    trial=root/f'{mode}-{policy}'/str(seed)
    stats=simulate(trial,mode=mode,policy=policy,seed=seed)
    with np.load(trial/'trace.npz') as log:
        # Failed or finished rolls no longer add any measured map cells.
        for second in [20,40,60,80]:
            idx=np.searchsorted(log['scan_ticks'],second*50,side='right')-1
            stats[f'coverage_{second}s']=round(float(log['coverage'][idx]),6)
    return stats


def summarize(rows):
    summary=[]
    for mode,policy in METHODS:
        trials=[r for r in rows if r['mode']==mode and r['policy']==policy]
        returned=[r for r in trials if r['result']=='returned']
        summary.append(dict(mode=mode,policy=policy,n=len(trials),returned=len(returned),
            ascents=sum(r['ascent_verified'] for r in trials),
            roof_hits=sum(r['roof_ticks']>0 for r in trials),
            wall_hits=sum(r['wall_ticks']>0 for r in trials),
            falls=sum(r['result']=='fall' for r in trials),
            final_coverage=round(float(np.mean([r['coverage'] for r in trials])),6),
            coverage_60s=round(float(np.mean([r['coverage_60s'] for r in trials])),6),
            mean_return_s=round(float(np.mean([r['elapsed_s'] for r in returned])),2) if returned else None))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(51,61)))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not args.seeds or len(set(args.seeds))!=len(args.seeds):
        parser.error('Select distinct seeds')
    tasks=[(args.root,seed,mode,policy) for seed in args.seeds for mode,policy in METHODS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(task,tasks))
    with (args.root/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary=summarize(rows)
    (args.root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
