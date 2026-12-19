"""Summarize terminal states and terrain under the actual base track for each trial."""
import argparse
import csv
from pathlib import Path

import numpy as np


def audit(base, folder, scene):
    ground, roof = np.memmap(base/f'{scene}.bin', dtype='<f4', mode='r', shape=(2,2000,2000))
    routes = np.loadtxt(base/f'{scene}.txt')
    for tag in ['initial','rule','best']:
        with np.load(folder/f'{tag}.npz', allow_pickle=False) as trace:
            if int(trace['scene']) != scene:
                raise ValueError('Trace scene mismatch')
            np.testing.assert_allclose(trace['routes'], routes)
            q, end = trace['q'], trace['terminal']
            for i, (start, count, terminal) in enumerate(zip(routes, trace['ticks'], end, strict=True)):
                xy = q[i, :count+1, :2]
                np.testing.assert_allclose(xy[0], start[:2], atol=1e-6)
                x,y = np.floor(xy*50).astype(int).T
                if min(x.min(),y.min())<0 or max(x.max(),y.max())>=2000:
                    raise ValueError('Base track outside scene')
                floor = ground[y,x]
                clearance = roof[y,x]-floor
                along = np.array([np.cos(start[2]),np.sin(start[2])])
                forward, lateral = (xy[-1]-xy[0])@np.stack([along,[-along[1],along[0]]]).T
                if abs(forward-terminal[12])>1e-5 or not terminal[1] or terminal[8]!=count:
                    raise ValueError('Terminal and replay disagree')
                if terminal[2] and (forward<start[3] or abs(lateral)>.30 or terminal[10] or terminal[11]):
                    raise ValueError('Invalid success')
                yield [scene,i,tag,int(start[4]),int(terminal[2]),int(terminal[10]),int(terminal[11]),
                       f'{count*.02:.2f}',f'{forward:.5f}',f'{lateral:.5f}',f'{floor[-1]-floor[0]:.5f}',
                       f'{np.ptp(floor):.5f}',f'{np.max(np.abs(np.diff(floor))):.5f}',
                       f'{clearance.min():.5f}' if clearance.min()<90 else '']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True, help='evaluate.py --save-traces output')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', type=int, default=[9,10,11,12])
    args = parser.parse_args()
    with args.out.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene','route','actor','level','success','roof_contact','fall','seconds',
                         'progress_m','lateral_m','base_ground_rise_m','base_ground_range_m',
                         'max_base_ground_delta_20ms_m','min_base_clearance_m'])
        for scene_id in args.ids:
            writer.writerows(audit(args.data, args.traces/str(scene_id), scene_id))
