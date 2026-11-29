"""Reproducible experiments for paper Sections 3.3 and 3.4.

Design choices intentionally remove the confounding resampling in the draft:
observation sets are nested, test/collocation pools are shared across budgets, and
paired random seeds are used for every comparison.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


ALPHA_LEFT, ALPHA_RIGHT = 1000.0, 1.0


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def exact(x: torch.Tensor) -> torch.Tensor:
    a = torch.where(x[:, :1] < .5, ALPHA_LEFT, ALPHA_RIGHT)
    return torch.sin(2 * math.pi * x[:, :1]) * (torch.cos(2 * math.pi * x[:, 1:2]) - 1) / a


def source(x: torch.Tensor) -> torch.Tensor:
    return 4 * math.pi**2 * torch.sin(2 * math.pi * x[:, :1]) * (
        2 * torch.cos(2 * math.pi * x[:, 1:2]) - 1)


class MLP(nn.Module):
    def __init__(self, width: int = 100, depth: int = 8):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1): layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.net(x)


def sobol_subdomains(n: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(2 * n).to(device)
    left, right = q[:n].clone(), q[n:].clone()
    left[:, 0] *= .5; right[:, 0] = .5 + .5 * right[:, 0]
    return left, right


def nested_observation_sets(
    budgets: tuple[int, ...], seed: int, device: torch.device
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Create cumulative observations once; larger budgets never replace old points."""
    if tuple(sorted(budgets)) != budgets or len(set(budgets)) != len(budgets):
        raise ValueError("Observation budgets must be strictly increasing")
    all_left, all_right = sobol_subdomains(max(budgets), seed, device)
    nested = {n: (all_left[:n].clone(), all_right[:n].clone()) for n in budgets}
    for previous, current in zip(budgets, budgets[1:]):
        prev_left, prev_right = nested[previous]
        cur_left, cur_right = nested[current]
        assert torch.equal(cur_left[:previous], prev_left)
        assert torch.equal(cur_right[:previous], prev_right)
    return nested


def boundary(n: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(n).to(device)
    k = n // 4
    left = torch.cat((torch.zeros(k,1,device=device), q[:k]), 1)
    right = torch.cat((torch.ones(k,1,device=device), q[k:2*k]), 1)
    bottom = torch.cat((q[2*k:3*k], torch.zeros(k,1,device=device)), 1)
    top = torch.cat((q[3*k:4*k], torch.ones(k,1,device=device)), 1)
    b = torch.cat((left, right, bottom, top))
    return b[b[:,0] < .5], b[b[:,0] >= .5]


def predict(nets: tuple[MLP, MLP], x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((len(x), 1), device=x.device)
    mask = x[:, 0] < .5
    out[mask] = nets[0](x[mask]); out[~mask] = nets[1](x[~mask])
    return out


@torch.no_grad()
def evaluate(nets: tuple[MLP, MLP], test: torch.Tensor) -> dict[str, float]:
    p, y = predict(nets, test), exact(test); e = (p-y).abs()
    return {"max_error": e.max().item(), "mean_error": e.mean().item(),
            "l2_error": (torch.linalg.vector_norm(p-y)/torch.linalg.vector_norm(y)).item()}


def batch(x: torch.Tensor, n: int) -> torch.Tensor:
    return x[torch.randint(len(x), (min(n, len(x)),), device=x.device)]


def laplacian(net: MLP, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().requires_grad_(True); u = net(x)
    g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    uxx = torch.autograd.grad(g[:,0].sum(), x, create_graph=True)[0][:,:1]
    uyy = torch.autograd.grad(g[:,1].sum(), x, create_graph=True)[0][:,1:2]
    return u, uxx + uyy


def refine(pool: torch.Tensor, obs: torch.Tensor, err: torch.Tensor, add: int,
           left: bool, generator: torch.Generator) -> torch.Tensor:
    top = obs[torch.topk(err.flatten(), min(5, len(obs))).indices]
    centers = top[torch.randint(len(top), (add,), generator=generator, device=obs.device)]
    local = centers + .08 * torch.randn((add,2), generator=generator, device=obs.device)
    local[:,0].clamp_(0, .5 if left else 1); local[:,1].clamp_(0,1)
    if not left: local[:,0].clamp_(min=.5)
    return torch.cat((pool, local))


@dataclass
class Config:
    seeds: tuple[int, ...] = (11, 22, 33)
    budgets: tuple[int, ...] = (50, 100, 200)
    outer: int = 5
    steps_per_outer: int = 600
    initial_collocation: int = 160
    added_collocation: int = 160
    batch_size: int = 128
    boundary_points: int = 200
    interface_points: int = 200
    lr: float = 1e-3
    width: int = 100
    depth: int = 8


def train_datann(obs_l: torch.Tensor, obs_r: torch.Tensor, test: torch.Tensor,
                 seed: int, cfg: Config, noise: float = 0.0) -> dict[str,float]:
    # A single global network receives no interface/domain-decomposition prior.
    seed_all(seed); net=MLP(cfg.width,cfg.depth).to(test.device)
    opt=torch.optim.Adam(net.parameters(),lr=cfg.lr)
    # Larger observation sets need more optimizer updates to reach the same
    # convergence tolerance; this changes optimization effort, not model capacity.
    scale=math.sqrt(len(obs_l)/min(cfg.budgets))
    total_steps=round(cfg.outer*cfg.steps_per_outer*scale)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total_steps,eta_min=1e-5)
    x=torch.cat((obs_l,obs_r)); yl,yr=exact(obs_l),exact(obs_r)
    if noise:
        gen=torch.Generator(device=test.device).manual_seed(seed+300)
        yl=yl+noise*yl.square().mean().sqrt()*torch.randn(yl.shape,generator=gen,device=test.device)
        yr=yr+noise*yr.square().mean().sqrt()*torch.randn(yr.shape,generator=gen,device=test.device)
    y=torch.cat((yl,yr))
    best=float("inf"); best_state=None
    for step in range(total_steps):
        opt.zero_grad(set_to_none=True)
        loss=((net(x)-y)**2).mean()
        loss.backward(); opt.step(); scheduler.step()
        if step % 50 == 0 and loss.item() < best:
            best=loss.item()
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    with torch.no_grad():
        p,ytest=net(test),exact(test); e=(p-ytest).abs()
        return {"max_error":e.max().item(),"mean_error":e.mean().item(),
                "l2_error":(torch.linalg.vector_norm(p-ytest)/torch.linalg.vector_norm(ytest)).item()}


def train_ordm(obs_l: torch.Tensor, obs_r: torch.Tensor, test: torch.Tensor, seed: int,
               noise: float, cfg: Config) -> dict[str,float]:
    seed_all(seed); dev=test.device
    nets=(MLP(cfg.width,cfg.depth).to(dev),MLP(cfg.width,cfg.depth).to(dev))
    opt=torch.optim.Adam([*nets[0].parameters(),*nets[1].parameters()],lr=cfg.lr)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,cfg.outer*cfg.steps_per_outer,eta_min=1e-5)
    col_l,col_r=sobol_subdomains(cfg.initial_collocation,seed+100,dev)
    bd_l,bd_r=boundary(cfg.boundary_points,seed+200,dev)
    gamma=torch.cat((torch.full((cfg.interface_points,1),.5,device=dev),
                     torch.linspace(0,1,cfg.interface_points,device=dev)[:,None]),1)
    yl,yr=exact(obs_l),exact(obs_r)
    if noise:
        gen=torch.Generator(device=dev).manual_seed(seed+300)
        # Relative noise is defined against the RMS in each subdomain.
        yl=yl+noise*yl.square().mean().sqrt()*torch.randn(yl.shape,generator=gen,device=dev)
        yr=yr+noise*yr.square().mean().sqrt()*torch.randn(yr.shape,generator=gen,device=dev)
    gen=torch.Generator(device=dev).manual_seed(seed+400)
    for outer in range(cfg.outer):
        for _ in range(cfg.steps_per_outer):
            xl,xr=batch(col_l,cfg.batch_size),batch(col_r,cfg.batch_size)
            _,lap_l=laplacian(nets[0],xl); _,lap_r=laplacian(nets[1],xr)
            gi=gamma.detach().requires_grad_(True); ui_l=nets[0](gi); ui_r=nets[1](gi)
            gl=torch.autograd.grad(ui_l.sum(),gi,create_graph=True)[0][:,:1]
            gr=torch.autograd.grad(ui_r.sum(),gi,create_graph=True)[0][:,:1]
            pde=((ALPHA_LEFT*lap_l+source(xl))**2).mean()+((ALPHA_RIGHT*lap_r+source(xr))**2).mean()
            obs=((nets[0](obs_l)-yl)**2).mean()+((nets[1](obs_r)-yr)**2).mean()
            bound=(nets[0](bd_l)**2).mean()+(nets[1](bd_r)**2).mean()
            interface=((ui_l-ui_r)**2).mean()+(((ALPHA_LEFT*gl-ALPHA_RIGHT*gr)/(ALPHA_LEFT+ALPHA_RIGHT))**2).mean()
            loss=pde+80*obs+200*bound+1000*interface
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); scheduler.step()
        if outer < cfg.outer-1:
            with torch.no_grad():
                el=(nets[0](obs_l)-yl).abs(); er=(nets[1](obs_r)-yr).abs()
            col_l=refine(col_l,obs_l,el,cfg.added_collocation,True,gen)
            col_r=refine(col_r,obs_r,er,cfg.added_collocation,False,gen)
    return evaluate(nets,test)


def aggregate(rows: list[dict[str,object]]) -> list[dict[str,object]]:
    groups: dict[tuple, list[dict[str,object]]] = {}
    for r in rows:
        key=(r["method"],r["budget"],r["noise"],r["explore"]); groups.setdefault(key,[]).append(r)
    out=[]
    for key,vals in groups.items():
        row={"method":key[0],"budget":key[1],"noise":key[2],"explore":key[3],"runs":len(vals)}
        for m in ("max_error","mean_error","l2_error"):
            a=np.array([float(v[m]) for v in vals]); row[m+"_mean"]=a.mean(); row[m+"_std"]=a.std(ddof=1)
        out.append(row)
    return out


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--output",type=Path,default=Path("paper_33_34_results"));
    ap.add_argument("--datann-only",action="store_true")
    ap.add_argument("--noise-only",action="store_true")
    ap.add_argument("--datann-noise-only",action="store_true")
    ap.add_argument("--ordm-clean-only",action="store_true")
    ap.add_argument("--steps-per-outer",type=int)
    ap.add_argument("--seeds",type=int,nargs="+")
    ap.add_argument("--noise-levels",type=float,nargs="+")
    ap.add_argument("--quick",action="store_true"); args=ap.parse_args(); cfg=Config()
    if args.quick: cfg=Config(seeds=(11,),budgets=(50,),outer=1,steps_per_outer=2,initial_collocation=16,added_collocation=8,batch_size=8,boundary_points=20,interface_points=20,width=16,depth=2)
    elif args.steps_per_outer:
        cfg.steps_per_outer=args.steps_per_outer
    if args.seeds:
        cfg.seeds=tuple(args.seeds)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axis=torch.linspace(0,1,100,device=dev); xx,yy=torch.meshgrid(axis,axis,indexing="ij"); test=torch.stack((xx.flatten(),yy.flatten()),1)
    rows=[]; start=time.time()
    for seed in cfg.seeds:
        observation_sets=nested_observation_sets(cfg.budgets,777+seed,dev)
        for n in cfg.budgets:
            if (args.noise_only or args.datann_noise_only) and n != max(cfg.budgets):
                continue
            ol,orr=observation_sets[n]
            if args.noise_only:
                levels=tuple(args.noise_levels) if args.noise_levels else (.01,.05,.10,.20)
                jobs=[("ORDM",z,0.,train_ordm) for z in levels]
            elif args.datann_noise_only:
                levels=tuple(args.noise_levels) if args.noise_levels else (.01,.05,.10,.20)
                jobs=[("DataNN",z,0.,train_datann) for z in levels]
            elif args.ordm_clean_only:
                jobs=[("ORDM",0.,0.,train_ordm)]
            else:
                jobs=[("DataNN",0.,0.,train_datann)]
            if (not args.datann_only and not args.noise_only and
                    not args.datann_noise_only and not args.ordm_clean_only):
                jobs += [("ORDM",0.,0.,train_ordm)]
            for method,noise,explore,fn in jobs:
                t=time.time(); metrics=fn(ol,orr,test,seed,cfg,noise) if method=="DataNN" else fn(ol,orr,test,seed,noise,cfg)
                row={"method":method,"budget":n,"noise":noise,"explore":explore,"seed":seed,"seconds":time.time()-t,**metrics}; rows.append(row)
                print(json.dumps(row),flush=True)
    args.output.mkdir(parents=True,exist_ok=True); summary=aggregate(rows)
    (args.output/"results.json").write_text(json.dumps({"config":asdict(cfg),"device":str(dev),"elapsed":time.time()-start,"runs":rows,"summary":summary},indent=2),encoding="utf-8")
    for name,data in (("runs.csv",rows),("summary.csv",summary)):
        with (args.output/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

if __name__=="__main__": main()
