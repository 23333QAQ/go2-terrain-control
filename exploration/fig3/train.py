"""Transfer the Go2 actor, train on scenes 0–7, select on 8 and test on 9."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn

if __package__:
    from .batch import ACT, DATA, FIELDS, HORIZON, INFO, NQ, OBS, P, Batch, init
else:
    from batch import ACT, DATA, FIELDS, HORIZON, INFO, NQ, OBS, P, Batch, init

CK, LOG, TEST = P/'checkpoints', P/'logs', P/'test'
DEVICE = 'cuda:0'
H = 32


def net(outputs):
    return nn.Sequential(nn.Linear(OBS, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                         nn.Linear(128, 64), nn.ELU(), nn.Linear(64, outputs))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = net(ACT)
        self.critic = net(1)
        self.logstd = nn.Parameter(torch.tensor([-1.8]*12 + [-1.2]))

    @torch.no_grad()
    def transfer(self, path):
        # Exact actor warm start. A fresh critic learns the new terminal rewards.
        with np.load(path, allow_pickle=False) as source:
            for name, dest in self.actor.state_dict().items():
                src = torch.from_numpy(source[name])
                expected = {'0.weight': (256, 80), '6.weight': (12, 64),
                            '6.bias': (12,)}.get(name, tuple(dest.shape))
                if tuple(src.shape) != expected or not torch.isfinite(src).all():
                    raise ValueError(f'Invalid actor array {name} in {path}')
                dest.zero_()
                dest[tuple(slice(0, n) for n in expected)].copy_(src)

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)


def logp(action, mu, logstd):
    return (-.5*((action-mu)*torch.exp(-logstd)).square()-logstd).sum(-1)


def write(path, obj):
    tmp = path.with_suffix('.part')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    elif path.suffix == '.npz':
        with tmp.open('wb') as f:
            np.savez_compressed(f, **obj)
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def log(name, obj):
    line = json.dumps(obj, allow_nan=False)
    with (LOG/f'{name}.jsonl').open('a') as f:
        print(line, file=f)
    print(name, line, flush=True)


def rows(scene):
    routes = np.loadtxt(DATA/f'{scene}.txt', ndmin=2)
    if routes.shape[1] != 5 or not np.isfinite(routes).all():
        raise ValueError(f'Expected x,y,yaw,length,difficulty in scene {scene}')
    return routes


@torch.no_grad()
def evaluate(policy, batch, routes, iteration, tag=None, scene=None, save=True):
    """Each route is scored once. Ignore all auto-reset steps after its terminal state."""
    obs = batch.reset(2)
    n = len(routes)
    if n != batch.n or not np.allclose(batch.q[:, :2], routes[:, :2]):
        raise ValueError('Simulation starts must match the route file')
    active = np.ones(n, bool)
    end = np.zeros_like(batch.info)
    totals = np.zeros((n, 3))
    peak = np.zeros(n)
    if tag and save:
        q = np.full((n, HORIZON+1, NQ), np.nan)
        q[:, 0] = batch.q
        steps = np.full((n, HORIZON, INFO), np.nan, np.float32)
        actions = np.full((n, HORIZON, ACT), np.nan, np.float32)
    for tick in range(HORIZON):
        a = policy.actor(torch.as_tensor(obs, device=DEVICE)).cpu().numpy()
        if tag == 'rule':
            a[:, 12] = obs[:, 80:105].max(axis=1)
        obs, info = batch.step(a, 2)
        if not np.isfinite(info[active]).all():
            raise FloatingPointError('Invalid evaluation state')
        end[active] = info[active]
        totals[active, :2] += info[active, 5:7]
        totals[active, 2] += info[active, 4]**2
        peak[active] = np.maximum(peak[active], info[active, 4])
        if tag and save:
            q[active, tick+1] = batch.q[active]
            steps[active, tick] = info[active]
            actions[active, tick] = a[active]
        active &= info[:, 1] == 0
        if not active.any():
            break
    if active.any() or not np.allclose(end[:, 13:15], routes[:, 3:5]):
        raise ValueError('Incorrect terminal steps or route labels')
    totals /= end[:, 8:9]
    successes = end[:, 2].astype(bool)
    progress = np.clip(end[:, 12]/end[:, 13], 0., 1.)
    metrics = dict(iteration=iteration, scene=7+batch.test if scene is None else scene, n=n,
                   reached=int(successes.sum()), success=float(successes.mean()),
                   mean_progress=float(progress.mean()), roof_hits=int(end[:, 10].sum()),
                   falls=int(end[:, 11].sum()), travel_m=float(end[:, 3].mean()),
                   speed_mae=float(totals[:, 0].mean()), yaw_mae=float(totals[:, 1].mean()),
                   tilt_rms_deg=float(np.degrees(np.sqrt(totals[:, 2])).mean()),
                   peak_tilt_deg=float(np.degrees(peak.max())), by_level={})
    for level in range(3):
        mask = end[:, 14] == level
        metrics['by_level'][level] = dict(n=int(mask.sum()), reached=int(successes[mask].sum()),
                                          roof_hits=int(end[mask, 10].sum()),
                                          falls=int(end[mask, 11].sum()))
    if tag and save:
        write(TEST/f'{tag}.npz', dict(q=q, info=steps, fields=np.array(FIELDS), actions=actions,
                                      ticks=end[:, 8].astype(int), routes=routes, terminal=end,
                                      dt=np.array(.02), scene=metrics['scene'], iteration=iteration))
        write(TEST/f'{tag}.json', metrics)
        log('test', dict(tag=tag, **metrics))
    elif not tag:
        log('validation', metrics)
    return metrics


def best_record(agent, metrics):
    write(CK/'best.pt', dict(policy=agent.state_dict(), iteration=metrics['iteration']))
    write(CK/'fig3_actor.npz', {k: v.detach().cpu().numpy() for k, v in agent.actor.state_dict().items()})
    write(LOG/'best.json', metrics)


def test_selected(agent, n, routes):
    """Never call this function for model selection. No optimizer step follows it."""
    ev = Batch(len(routes), n, 2)
    TEST.mkdir(exist_ok=True)
    for tag in ('initial', 'rule', 'best'):
        ck = torch.load(CK/('best.pt' if tag == 'best' else 'initial.pt'),
                        weights_only=True, map_location=DEVICE)
        agent.load_state_dict(ck['policy'])
        evaluate(agent, ev, routes, ck['iteration'], tag)


def curriculum(it, total):
    if it <= min(30, int(total*.08)):
        return 0
    if it <= min(150, int(total*.30)):
        return 1
    return 2


def main():
    repo = Path(os.environ.get('REPO', Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, default=repo/'exploration'/'turn_actor.npz')
    parser.add_argument('--n', type=int, default=192)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--iters', type=int, default=600)
    parser.add_argument('--eval-every', type=int, default=60)
    parser.add_argument('--seed', type=int, default=7193)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--refine', type=Path, help='Start from the first run best.pt and train on reweighted routes')
    parser.add_argument('--validation-only', action='store_true', help='Stop after selection on scene 8')
    args = parser.parse_args()
    n = args.n
    if n < 8 or min(args.threads, args.iters, args.eval_every) < 1:
        parser.error('Need at least 8 environments and positive loop counts')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (torch.cuda.device_count() != 1 or not mask.startswith('GPU-')
            or str(torch.cuda.get_device_properties(0).uuid).lower() != mask[4:].lower()):
        raise RuntimeError('Expected one GPU selected by UUID in CUDA_VISIBLE_DEVICES')
    print('device', mask, torch.cuda.get_device_name(0), torch.__version__, 'pid', os.getpid(), flush=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    CK.mkdir(exist_ok=True)
    LOG.mkdir(exist_ok=True)
    agent = Policy().to(DEVICE)
    anchor = None
    if args.refine:
        agent.load_state_dict(torch.load(args.refine, weights_only=True, map_location=DEVICE)['policy'])
        anchor = copy.deepcopy(agent.actor).requires_grad_(False)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-4, eps=1e-5, fused=True)
    val_routes, test_routes = rows(8), rows(9)
    start = 1
    if args.resume and not args.test_only:
        ck = torch.load(CK/'latest.pt', weights_only=True, map_location=DEVICE)
        agent.load_state_dict(ck['policy'])
        opt.load_state_dict(ck['optimizer'])
        start = ck['iteration']+1
        metrics = json.loads((LOG/'best.json').read_text())
    elif not args.test_only:
        if (CK/'initial.pt').exists():
            parser.error('Use --resume or a new P directory to keep earlier checkpoints')
        if anchor is None:
            agent.transfer(args.actor)
    # One reserved evaluation block is used sequentially on scenes 8 and 9.
    init(n+max(len(val_routes), len(test_routes)), args.threads, args.seed+start)
    if args.test_only:
        test_selected(agent, n, test_routes)
        return
    env = Batch(n)
    ev = Batch(len(val_routes), n, 1)
    if start == 1:
        write(LOG/'settings.json', {**vars(args), 'actor': str(args.actor),
                                    'refine': str(args.refine) if args.refine else None, 'gpu': mask,
                                    'obs': OBS, 'act': ACT, 'horizon': H})
        write(CK/'initial.pt', dict(policy=agent.state_dict(), iteration=0))
        metrics = evaluate(agent, ev, val_routes, 0)
        best_record(agent, metrics)
    # Lexicographic validation only: route completions first, progress breaks ties.
    best = (metrics['reached'], metrics['mean_progress'])
    obs = torch.as_tensor(env.reset(2 if anchor is not None else curriculum(start, args.iters)), device=DEVICE)

    def buf(*shape):
        return torch.empty(H, n, *shape, device=DEVICE)

    x, actions, oldlp, values, rewards, masks, adv = buf(OBS), buf(ACT), buf(), buf(), buf(), buf(), buf()
    lr = opt.param_groups[0]['lr']
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    stamp, count, episodes = time.monotonic(), 0, []
    for it in range(start, args.iters+1):
        level = 2 if anchor is not None else curriculum(it, args.iters)
        with torch.no_grad():
            for t in range(H):
                x[t] = obs
                mu, values[t] = agent(obs)
                actions[t] = mu + torch.randn_like(mu)*agent.logstd.exp()
                oldlp[t] = logp(actions[t], mu, agent.logstd)
                o, info = env.step(actions[t].cpu().numpy(), level)
                obs = torch.as_tensor(o, device=DEVICE)
                r = torch.as_tensor(info[:, :2].copy(), device=DEVICE)
                rewards[t] = r[:, 0]
                masks[t] = 1-r[:, 1]
                episodes.extend(info[info[:, 1] > 0].tolist())
            last = agent.critic(obs).squeeze(-1)
            gae = 0
            for t in reversed(range(H)):
                delta = rewards[t]+.99*masks[t]*last-values[t]
                gae = delta+.99*.95*masks[t]*gae
                adv[t] = gae
                last = values[t]
            targets = (adv+values).flatten()
            normadv = ((adv-adv.mean())/(adv.std()+1e-6)).flatten()
        kls = []
        for epoch in range(4):
            epochkl = []
            for b in torch.randperm(n*H, device=DEVICE).chunk(4):
                samples = x.flatten(0, 1)[b]
                mu, v = agent(samples)
                diff = logp(actions.flatten(0, 1)[b], mu, agent.logstd)-oldlp.flatten()[b]
                ratio = diff.exp()
                a = normadv[b]
                pl = -torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a).mean()
                vl = (v-targets[b]).square().mean()
                # Dense self-supervision from the local clearance probes. At
                # inference the network alone selects the crouch reference.
                pressure = samples[:, 80:105].amax(dim=1)
                aux = ((mu[:, 12]-pressure).square()*(1+2*pressure)).mean()
                loss = (pl+.5*vl-.002*agent.logstd.sum()+.4*aux
                        +.02*torch.relu(mu[:, :12].abs()-.95).square().mean())
                if anchor is not None:
                    # Retain the first policy in smooth areas. Free the residuals
                    # on steps using only the measured ground-height range.
                    z = samples[:, 55:80]
                    span = (z.amax(1)-z.amin(1))/6
                    flat = (1-span/.09).clamp(0., 1.)
                    loss = loss + 2.*(flat*(mu-anchor(samples)).square().mean(1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    agent.logstd.clamp_(-2.9, -.9)
                    epochkl.append((ratio-1-diff).mean())
            kl = torch.stack(epochkl).mean().item()
            kls.append(kl)
            if kl > .045:
                break
        lr = max(2e-5, min(.00018, lr*(.78 if kl > .03 else 1.08 if kl < .009 else 1)))
        for g in opt.param_groups:
            g['lr'] = lr
        count += n*H
        stop = stop or (P/'PAUSE').exists()
        final = it == args.iters
        validate = it in (10, 30) or it % args.eval_every == 0 or final
        if it <= 5 or it % 10 == 0 or validate or stop:
            row = dict(iteration=it, total_steps=it*n*H, level=level, reward=rewards.mean().item(),
                       std=agent.logstd.exp().mean().item(), KL=float(np.mean(kls)), lr=lr,
                       value_loss=vl.item(), aux=aux.item(), steps_s=round(count/(time.monotonic()-stamp)),
                       episodes=len(episodes))
            if episodes:
                z = np.array(episodes)
                row.update(success=z[:, 2].mean(), distance=z[:, 3].mean(),
                           roof_hits=int(z[:, 10].sum()), falls=int(z[:, 11].sum()))
            log('train', row)
            stamp, count, episodes = time.monotonic(), 0, []
        if validate:
            r = evaluate(agent, ev, val_routes, it)
            key = (r['reached'], r['mean_progress'])
            if key > best:
                best = key
                best_record(agent, r)
        if it == 1 or it % 25 == 0 or validate or stop:
            write(CK/'latest.pt', dict(policy=agent.state_dict(), optimizer=opt.state_dict(), iteration=it))
        if stop:
            print('PAUSED', it, flush=True)
            return
    if not args.validation_only:
        test_selected(agent, n, test_routes)
    print('FINISHED', args.iters, flush=True)


if __name__ == '__main__':
    main()
