"""Compare exported actors and both frozen baselines on independent scenes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import train
    from .batch import single_scene
else:
    import train
    from batch import single_scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', nargs='+', type=int, default=[9, 10, 11, 12])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--actor', type=Path, required=True)
    p.add_argument('--iteration', type=int, required=True)
    p.add_argument('--original', type=Path, default=Path(__file__).resolve().parents[1]/'turn_actor.npz')
    p.add_argument('--device', choices=['cpu', 'cuda:0'], default='cpu')
    p.add_argument('--threads', type=int, default=20)
    p.add_argument('--save-traces', action='store_true')
    args = p.parse_args()
    if args.device != 'cpu' and torch.cuda.device_count() != 1:
        p.error('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
    train.DEVICE = args.device
    torch.set_num_threads(1)
    original = train.Policy().to(args.device)
    original.transfer(args.original)
    policy = train.Policy().to(args.device)
    with np.load(args.actor, allow_pickle=False) as src:
        policy.actor.load_state_dict({k: torch.from_numpy(src[k]) for k in src.files})
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for scene in args.ids:
        base = args.data/str(scene)
        routes = np.loadtxt(base.with_suffix('.txt'), ndmin=2)
        if args.save_traces:
            train.LOG = train.TEST = args.out/str(scene)
            train.TEST.mkdir(exist_ok=False)
        batch = single_scene(base, len(routes), args.threads)
        for tag, agent in [('initial', original), ('rule', original), ('best', policy)]:
            step = args.iteration if tag == 'best' else 0
            row = train.evaluate(agent, batch, routes, step, tag, scene, args.save_traces)
            records.append(dict(tag=tag, **row))
            print(scene, tag, row['reached'], '/', row['n'], flush=True)
    (args.out/'scores.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in records))


if __name__ == '__main__':
    main()
