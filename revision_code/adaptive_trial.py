"""Paired sunflower trial: paper-style local collocation, no new observations."""
from train_paired import t, nn, data, grad, exact, outer, H, OUT, SEEDS
from pathlib import Path
import numpy as np
import json, sys, time, hashlib

def network():
    layers=[]
    for i in range(8):
        layers.extend([nn.Linear(100 if i else 2,100),nn.Tanh()])
    return nn.Sequential(*layers,nn.Linear(100,1))

@t.no_grad()
def refine(m,d,k,rng,policy="ORDM",seed=0,stage=0,existing=None):
    obs=d[f"obs{k}"]
    err=(m(obs)[:,0]-d[f"target{k}"]).square()
    ids=err.topk(5).indices
    if policy=="Coverage":
        ids=(err.sqrt()*t.cdist(obs,existing).amin(1)).topk(5).indices
    offsets=H*t.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
    if policy=="RandomCenter":
        ids=t.randperm(len(obs),generator=t.Generator().manual_seed(seed*100+stage*2+k))[:5]
    if policy in ("Random","Sobol","ResidualTop"):
        q=(t.quasirandom.SobolEngine(2,True,seed*100+stage*2+k).draw(4096,dtype=t.float64)
           if policy=="Sobol" else t.rand(4096,2,generator=rng))*2-1
        patches=q[:,None,:]+offsets
        q=q[((outer(patches)==(k==0)) & (patches.abs().amax(-1)<1)).all(1)]
        if policy=="ResidualTop":
            with t.enable_grad():
                z=q[:512].detach().requires_grad_()
                g=grad(m(z)[:,0],z)
                lap=sum(grad(g[:,j],z)[:,j] for j in (0,1))
                score=(10*lap-16*z.square().sum(1) if k==0 else lap-4).abs()
                return q[score.topk(40).indices],t.empty(0,dtype=t.long)
        return q[:40],t.empty(0,dtype=t.long)
    # Intersect local balls with the set of valid stencil centers.
    u=t.rand(5,1024,2,generator=rng)
    phi=2*t.pi*u[:,:,0]
    candidates=obs[ids,None,:]+.1*u[:,:,1:].sqrt()*t.stack((phi.cos(),phi.sin()),-1)
    patches=candidates[:,:,None,:]+offsets
    valid=((outer(patches)==(k==0)) & (patches.abs().amax(-1)<1)).all(-1)
    assert valid.sum(1).min()>=8
    if policy=="MinDist":
        pool=existing
        for i in range(5):
            accepted=0
            for scale in (1.,1.5,2.,3.,5.,10.,20.):
                q=obs[ids[i]]+scale*(candidates[i]-obs[ids[i]])
                patch=q[:,None,:]+offsets
                ok=((outer(patch)==(k==0)) & (patch.abs().amax(-1)<1)).all(1)
                for pt in q[ok]:
                    if (pool-pt).norm(dim=1).min()>=.02:
                        pool=t.cat([pool,pt[None]])
                        accepted+=1
                        if accepted==8:break
                if accepted==8:break
            assert accepted==8
        return pool[len(existing):],ids
    return t.cat([p[v][:8] for p,v in zip(candidates,valid)]),ids

DEFAULT_STRATEGY="Hybrid50"

@t.no_grad()
def hybrid50(m,d,k,local_rng,global_rng,policy="ORDM",seed=0,stage=0):
    # Separate streams reproduce the local and random arms without loading their results.
    local,ids=refine(m,d,k,local_rng,policy,seed,stage)
    glob,_=refine(m,d,k,global_rng,"Random")
    return t.cat([local.reshape(5,8,2)[:,:4].reshape(20,2),glob[:20]]),ids

def run(seed,model=None,full=True,draw=None,*,output=None,observations=200,short_sun=False):
    from train_paired import pde
    if model is None:
        model=DEFAULT_STRATEGY
        if output is None:
            output=OUT.parent/"ordm_selected"
    branch=model in ("Random","RandomCenter","Sobol","ResidualTop","Hybrid50","Global80","Coverage")
    pilot=not full and model in ("MinDist","Coverage","Random")
    branch=branch and not pilot
    standalone=output is not None and model in ("Hybrid50","HybridHCP","HybridRandom","Random","ORDM","ResidualTop","Sobol")
    assert standalone or (seed in SEEDS and (model in ("ORDM","OHCRDM") or branch or pilot))
    if output is not None:
        assert standalone and full and draw is None
        branch=False
    epochs=[5000+1000*i for i in range(5)] if full else [140,170,200,230,260]
    if short_sun:
        assert standalone and full and draw is None
        epochs=[600]*5
    folder=OUT.parent/("adaptive_full" if full else "adaptive_trial_v2")/str(seed)/model
    if standalone:
        folder=Path(output)/str(seed)/model
    if pilot:
        folder=OUT.parent/"spacing_pilot"/str(seed)/model
    if draw is not None:
        assert seed==202 and model=="Random" and full
        folder=OUT.parent/"resample202"/str(draw)
    assert observations==200 or (standalone and observations==50)
    folder.mkdir(parents=True,exist_ok=False)
    t.manual_seed(seed)
    d=data()
    # Slice after generation to preserve the original RNG stream and nested sensors.
    for key in ("obs0","obs1","target0","target1"):
        d[key]=d[key][:observations].clone()
    col=[d.pop(f"pde{k}")[:40].clone() for k in (0,1)]
    nets=nn.ModuleList([network(),network()])
    init=hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in nets.parameters())).hexdigest()
    rng=t.Generator().manual_seed(seed+5000 if draw is None else draw)
    global_rng=t.Generator().manual_seed(seed+5000)
    opts=[t.optim.Adam(m.parameters(),lr=.001) for m in nets]
    digest=lambda:hashlib.sha256(b"".join(v.numpy().tobytes() for v in d.values())).hexdigest()
    fixed=digest()
    np.savez(folder/"fixed.npz",**{k:v.numpy() for k,v in d.items()})
    log=[]
    start=time.perf_counter()
    if branch:
        assert full
        base=OUT.parent/"adaptive_full"/str(seed)/"ORDM"
        ck=t.load(base/"checkpoint1.pt",map_location="cpu",weights_only=True)
        first=json.loads((base/"log.json").read_text())[0]
        assert first["init"]==init and first["fixed"]==fixed and first["epochs_per_subdomain"]==5000
        nets.load_state_dict(ck["nets"])
        for opt,state in zip(opts,ck["opts"]):
            opt.load_state_dict(state)
            assert all(int(v["step"])==5000 for v in state["state"].values())
        with np.load(base/"stage1.npz") as original:
            assert all(np.array_equal(col[k].numpy(),original[key]) for k,key in enumerate(("outside","inside")))
        start-=first["elapsed"]
    for stage,steps in enumerate(epochs,1):
        assert all(len(z)==40*stage for z in col)
        assert all(len(t.unique(z,dim=0))==len(z) for z in col)
        np.savez(folder/f"stage{stage}.npz",outside=col[0].numpy(),inside=col[1].numpy())
        for k in (() if branch and stage==1 else (1,0)):
            m=nets[k]
            z=d["interface"].detach().requires_grad_()
            if k:
                target=(nets[0](z)[:,0]-d["jump"]).detach()
            else:
                target=(d["flux"]+(grad(nets[1](z)[:,0],z)*d["normal"]).sum(1)).detach()
            for step in range(steps):
                opts[k].zero_grad(set_to_none=True)
                z.grad=None
                v=m(z)[:,0]
                obs=(m(d[f"obs{k}"])[:,0]-d[f"target{k}"]).square().mean()
                eq=pde(m,col[k],k,model in ("OHCRDM","HybridHCP"))
                if k:
                    jump=(v-target).square().mean()
                    bc=0.
                else:
                    jump=(10*(grad(v,z)*d["normal"]).sum(1)-target).square().mean()
                    bc=(m(d["edge"])[:,0]-exact(d["edge"],0)).square().mean()
                loss=obs+eq/80+2.5*bc+12.5*jump
                loss.backward()
                opts[k].step()
            assert digest()==fixed and t.isfinite(loss)
        record=dict(stage=stage,epochs_per_subdomain=steps,points=len(col[0]),obs=len(d["obs0"]),
                    fixed=fixed,init=init,elapsed=time.perf_counter()-start)
        if draw is not None:
            record.update(draw=draw,seed=seed)
        if stage<5:
            for k in (0,1):
                if model in ("Hybrid50","HybridHCP","HybridRandom"):
                    mode="RandomCenter" if model=="HybridRandom" else "ORDM"
                    fresh,ids=hybrid50(nets[k],d,k,rng,global_rng,mode,seed,stage)
                    record.update(split=[20,20],per_center=[4]*5)
                else:
                    fresh,ids=refine(nets[k],d,k,rng,model,seed,stage,col[k])
                if model=="Global80":
                    counts=[4]*5 if model=="Hybrid50" else [2,2,2,1,1]
                    n=sum(counts)
                    with np.load(folder.parent/"Random"/f"stage{stage+1}.npz") as baseline:
                        global_pts=t.tensor(baseline[("outside","inside")[k]][-40:-n])
                    local=t.cat([block[:count] for block,count in zip(fresh.reshape(5,8,2),counts)])
                    fresh=t.cat([local,global_pts])
                    record["split"]=[n,40-n]
                    record["per_center"]=counts
                record[f"centers{k}"]=ids.tolist()
                col[k]=t.cat([col[k],fresh])
        log.append(record)
        (folder/"log.json").write_text(json.dumps(log,indent=2))
        print(seed,model,stage,round(record["elapsed"],2),flush=True)
        for j,m in enumerate(nets,1):
            t.save({"net."+key:v for key,v in m.state_dict().items()},folder/f"net{j}.pth")
        if full:
            t.save(dict(nets=nets.state_dict(),opts=[o.state_dict() for o in opts],
                        col=col,rng=rng.get_state(),global_rng=global_rng.get_state(),stage=stage),folder/f"checkpoint{stage}.pt")

if __name__=="__main__":
    if len(sys.argv)==2:
        run(int(sys.argv[1]),output=OUT.parent/"ordm_selected")
    else:
        run(int(sys.argv[1]),sys.argv[2],"--full" in sys.argv)
