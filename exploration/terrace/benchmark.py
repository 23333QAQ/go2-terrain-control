"""Paired rubble variations. Both policy and planning baselines include ascent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from .run import simulate

METHODS=(('frontier','original'),('frontier','rule'),('nearest','fig3'),('frontier','fig3'))
HARD_METHODS=METHODS+(('unaware','fig3'),)
VALIDATION_METHODS=METHODS[1:]+(('frontier','guarded'),)


def task(item):
    root,seed,mode,policy,hard,delay=item
    trial=root/f'{mode}-{policy}'/str(seed)
    ignore=mode=='unaware'
    guarded=policy=='guarded'
    stats=simulate(trial,mode='frontier' if ignore else mode,policy='fig3' if guarded else policy,
                   seed=seed,hard=hard,ignore_traffic=ignore,traffic_delay=delay,guarded=guarded)
    stats.update(mode=mode,policy=policy)
    with np.load(trial/'trace.npz') as log:
        # Failed or finished rolls no longer add any measured map cells.
        for second in [20,40,60,80]:
            idx=np.searchsorted(log['scan_ticks'],second*50,side='right')-1
            stats[f'coverage_{second}s']=round(float(log['coverage'][idx]),6)
    return stats


def summarize(rows,hard=False,validation=False):
    summary=[]
    methods=VALIDATION_METHODS if validation else HARD_METHODS if hard else METHODS
    for mode,policy in methods:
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
        if hard:
            summary[-1].update(traffic_contacts=sum(r['traffic_ticks']>0 for r in trials),
                               mean_wait_s=round(float(np.mean([r['wait_s'] for r in trials])),2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--hard',action='store_true')
    parser.add_argument('--validation',action='store_true',
                        help='Run the separate hard-course validation with the guarded controller')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.validation:
        args.hard=True
    if args.seeds is None:
        args.seeds=list(range(71,91) if args.validation else range(61,71) if args.hard else range(51,61))
    if not args.seeds or len(set(args.seeds))!=len(args.seeds):
        parser.error('Select distinct seeds')
    methods=VALIDATION_METHODS if args.validation else HARD_METHODS if args.hard else METHODS
    # The paired methods face the same geometry and the same traffic timing.
    def timing(seed):
        if args.validation:
            return round((((seed-71)*7)%20-9.5)*.13,3)
        return round((((seed-61)*7)%10-4.5)*.26,2) if args.hard else 0.
    tasks=[(args.root,seed,mode,policy,args.hard,timing(seed))
           for seed in args.seeds for mode,policy in methods]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(task,tasks))
    with (args.root/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary=summarize(rows,args.hard,args.validation)
    (args.root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
