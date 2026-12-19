"""Train residual Go2 joint control on real MuJoCo contacts using GPU PPO."""
import os,time,json,argparse,signal
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from batch import R,Batch,init

CK=R/'checkpoints'
D='cuda:0'
def net(n):
    return nn.Sequential(nn.Linear(80,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),
                         nn.Linear(128,64),nn.ELU(),nn.Linear(64,n))

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=net(12)
        self.critic=net(1)
        nn.init.orthogonal_(self.actor[-1].weight,.03)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd=nn.Parameter(torch.full((12,),-1.35))
    def forward(self,obs):
        return self.actor(obs),self.critic(obs).squeeze(-1)

def logp(action,mu,logstd):
    return (-.5*((action-mu)*torch.exp(-logstd)).square()-logstd).sum(-1)

def atomic_save(p,path):
    tmp=path.with_suffix('.part')
    torch.save(p,tmp)
    tmp.replace(path)

@torch.no_grad()
def evaluate(net,ev,it):
    obs=ev.reset(0)
    active=np.ones(ev.n,bool)
    end=np.zeros_like(ev.info)
    scores=np.zeros((ev.n,3))
    for _ in range(500):
        a=net.actor(torch.as_tensor(obs,device=D)).cpu().numpy()
        obs,info=ev.step(a,0)
        scores[active,:2]+=info[active,5:7]
        scores[active,2]+=info[active,4]**2
        end[active]=info[active]
        active &= info[:,1]==0
        if not active.any():break
    assert not active.any()
    scores/=end[:,8:9]
    metrics=dict(iteration=it, survival=float(end[:,2].mean()),
                 speed_mae=scores[:,0].mean(),yaw_mae=scores[:,1].mean(),
                 tilt_deg=np.degrees(np.sqrt(scores[:,2])).mean())
    metrics["score"]=(metrics["survival"] - metrics["speed_mae"]
                      -.35*metrics["yaw_mae"]-.005*metrics["tilt_deg"])
    with (R/'logs'/'eval.jsonl').open('a') as f:f.write(json.dumps(metrics)+chr(10))
    print('EVAL',metrics,flush=True)
    return metrics


def export(agent,r):
    serial={k:v.item() if isinstance(v,np.generic) else v for k,v in r.items()}
    atomic_save(dict(policy=agent.state_dict(),**serial),CK/'best.pt')
    tmp=CK/'export.npz'
    np.savez(tmp,**{k:v.cpu().numpy() for k,v in agent.actor.state_dict().items()})
    tmp.replace(CK/'turn_actor.npz')
    (R/'logs'/'best.json').write_text(json.dumps(r,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=192)
    p.add_argument('--iters',type=int,default=1600)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--seed',type=int,default=9132)
    args=p.parse_args()
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    print('device',torch.cuda.get_device_properties(0),'torch',torch.__version__,'pid',os.getpid(),flush=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    n=args.n
    h=32
    seed=args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent=Policy().to(D)
    opt=torch.optim.Adam(agent.parameters(),lr=5e-4,eps=1e-5,fused=True)
    start=1
    best=-1e9
    CK.mkdir(exist_ok=True)
    (R/'logs').mkdir(exist_ok=True)
    if not args.resume:
        folder=Path(__file__).resolve().parent
        with np.load(folder.parent/'go2_actor.npz',allow_pickle=False) as actor, np.load(
                folder/'initial_extra.npz',allow_pickle=False) as other:
            state={f'actor.{k}':torch.from_numpy(v) for k,v in actor.items()}
            state.update({k:torch.from_numpy(v) for k,v in other.items()})
        agent.load_state_dict(state)
        print('starting from stage 2, iteration 1800',flush=True)
        opt.param_groups[0]['lr']=.00010
    if args.resume:
        c=torch.load(CK/'latest.pt',weights_only=True,map_location=D)
        agent.load_state_dict(c['policy'])
        opt.load_state_dict(c['optimizer'])
        start=c['iteration']+1
        best=c['best_score']
    init(n+64,args.threads,seed+start)
    env=Batch(n)
    ev=Batch(64,n,True)
    if start==1:
        r=evaluate(agent,ev,0)
        best=r['score']
        export(agent,r)
    obs=torch.as_tensor(env.reset(0),device=D)
    def buf(*shape):return torch.empty(h,n,*shape,device=D)
    x,actions,oldlp,values,rewards,masks,adv=buf(80),buf(12),buf(),buf(),buf(),buf(),buf()
    lr=opt.param_groups[0]['lr']
    stop=[False]
    def done(*a):stop[0]=True
    signal.signal(signal.SIGTERM,done)
    signal.signal(signal.SIGINT,done)
    stamp=time.monotonic()
    count=0
    for it in range(start,args.iters+1):
        if (Path(os.environ.get("WORK_ROOT",str(R)))/"PAUSE").exists():break
        lvl=0
        eps=[]
        with torch.no_grad():
            for t in range(h):
                x[t]=obs
                mu,values[t]=agent(obs)
                actions[t]=mu+torch.randn_like(mu)*agent.logstd.exp()
                oldlp[t]=logp(actions[t],mu,agent.logstd)
                o,info=env.step(actions[t].cpu().numpy(),lvl)
                obs=torch.as_tensor(o,device=D)
                r=torch.as_tensor(info[:,:2].copy(),device=D)
                rewards[t]=r[:,0];masks[t]=1-r[:,1]
                ends=info[info[:,1]>0]
                if len(ends):eps.extend(ends.tolist())
            last=agent.critic(obs).squeeze(-1)
            gae=0
            for t in reversed(range(h)):
                delta=rewards[t]+.99*masks[t]*last-values[t]
                gae=delta+.99*.95*masks[t]*gae
                adv[t]=gae
                last=values[t]
            targets=(adv+values).flatten()
            normadv=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
        kls=[]
        for epoch in range(4):
            epochkl=[]
            for b in torch.randperm(n*h,device=D).chunk(4):
                mu,v=agent(x.flatten(0,1)[b])
                diff=logp(actions.flatten(0,1)[b],mu,agent.logstd)-oldlp.flatten()[b]
                ratio=diff.exp()
                a=normadv[b]
                pl=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
                vl=(v-targets[b]).square().mean()
                loss=pl+.5*vl-.002*agent.logstd.sum()+.02*torch.relu(mu.abs()-.95).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    agent.logstd.clamp_(-2.9,-.9)
                    epochkl.append((ratio-1-diff).mean())
            kl=torch.stack(epochkl).mean().item()
            kls.append(kl)
            if kl>.045:break
        lr=max(2e-5,min(.00018,lr*(.78 if kl>.03 else 1.08 if kl<.009 else 1)))
        for g in opt.param_groups:g['lr']=lr
        count+=n*h
        if it<=5 or it%10==0:
            log=dict(iteration=it,total_steps=it*n*h,level=lvl,reward=round(rewards.mean().item(),5),
                     std=round(agent.logstd.exp().mean().item(),4),KL=round(kl,5),lr=round(lr,7),
                     value_loss=round(vl.item(),4),sps=round(count/(time.monotonic()-stamp)),episodes=len(eps))
            if eps:
                z=np.array(eps);log.update(success=round(z[:,2].mean(),3),distance=round(z[:,3].mean(),3))
            print(json.dumps(log),flush=True)
            count=0;stamp=time.monotonic()
        end=stop[0] or it==args.iters
        test=(it in [20,60,120,220] or it%200==0 or end)
        if test:
            r=evaluate(agent,ev,it)
            if r["score"]>best:
                best=r["score"]
                export(agent,r)
        if it==1 or it%50==0 or test:
            atomic_save(dict(policy=agent.state_dict(),optimizer=opt.state_dict(),iteration=it,best_score=best),CK/'latest.pt')
        if stop[0]:break
    print('FINISHED',it,flush=True)
if __name__=='__main__':main()
