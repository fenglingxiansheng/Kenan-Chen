"""Predefined controlled projection experiment, no archived weights or image inputs."""
import copy, time, hashlib, json, sys
from pathlib import Path
import torch as t
from torch import nn
import numpy as np

OUT=Path(__file__).parent/"paired_run"
SEEDS=(101,202,303)
STEPS=1000
H=.01
t.set_num_threads(1)
t.set_default_dtype(t.float64)

def outer(z):
    return z.norm(dim=-1)>.5+t.sin(10*t.atan2(z[...,1],z[...,0]))/7

def exact(z,k):
    r=z.square().sum(-1)
    return (r.square()+.05*t.log(4*r))/10 if k==0 else r

def sample(k,n,stencil=False):
    z=t.rand(4096,2)*2-1
    if stencil:
        p=z[:,None,:]+H*t.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
        z=z[((outer(p)==(k==0)) & (p.abs().amax(-1)<1)).all(1)]
    else:
        z=z[outer(z)==(k==0)]
    assert len(z)>=n
    return z[:n].clone()

def data():
    d={}
    for k in (0,1):
        d[f"obs{k}"]=sample(k,200)
        d[f"target{k}"]=exact(d[f"obs{k}"],k)
        d[f"pde{k}"]=sample(k,100,True)
    v=t.rand(50)*2-1
    one=t.ones_like(v)
    d["edge"]=t.cat([t.stack(pair,1) for pair in [(v,one),(v,-one),(one,v),(-one,v)]])
    a=t.rand(200)*2*t.pi
    r=.5+t.sin(10*a)/7
    dr=10*t.cos(10*a)/7
    e=t.stack((a.cos(),a.sin()),1)
    z=r[:,None]*e
    n=z-dr[:,None]*t.stack((-a.sin(),a.cos()),1)
    n=n/n.norm(dim=1,keepdim=True)
    d.update(interface=z,normal=n,jump=exact(z,0)-exact(z,1),
             flux=(4*r**3+.1/r-2*r)*(e*n).sum(1))
    return d

def net():
    return nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),
                         nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))

def grad(u,z):
    return t.autograd.grad(u.sum(),z,create_graph=True)[0]

def pde(net,z,k,hcp):
    z=z.detach().requires_grad_()
    a=10 if k==0 else 1
    rhs=16*z.square().sum(1) if k==0 else 4.
    if hcp:
        offsets=H*z.new_tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
        u=net((z[:,None,:]+offsets).reshape(-1,2)).view(-1,5)
        # Center component of the Euclidean projection, with A scaled by h²/alpha.
        center=u[:,0]+.2*(u[:,1:].sum(1)-4*u[:,0]-rhs*(H**2/a))
    else:
        center=net(z)[:,0]
    g=grad(center,z)
    lap=sum(grad(g[:,j],z)[:,j] for j in (0,1))
    return (a*lap-rhs).square().mean()

def train(seed):
    assert seed in SEEDS
    t.manual_seed(seed)
    root=OUT/str(seed)
    root.mkdir(exist_ok=False,parents=True)
    d=data()
    np.savez(root/"points.npz",**{k:v.numpy() for k,v in d.items()})
    init=nn.ModuleList([net(),net()])
    t.save(init.state_dict(),root/"init.pt")
    digest=lambda:hashlib.sha256(b"".join(x.numpy().tobytes() for x in d.values())).hexdigest()
    fingerprint=digest()
    for model in ("PINN","HCP"):
        nets=copy.deepcopy(init)
        opt=t.optim.Adam(nets.parameters(),lr=.001)
        start=time.perf_counter()
        log=[]
        for i in range(1,STEPS+1):
            opt.zero_grad(set_to_none=True)
            z=d["interface"].detach().requires_grad_()
            u,v=[m(z)[:,0] for m in nets]
            flux=((10*grad(u,z)-grad(v,z))*d["normal"]).sum(1)
            bc=(nets[0](d["edge"])[:,0]-exact(d["edge"],0)).square().mean()
            jump=(u-v-d["jump"]).square().mean()+(flux-d["flux"]).square().mean()
            obs=sum((m(d[f"obs{k}"])[:,0]-d[f"target{k}"]).square().mean() for k,m in enumerate(nets))
            eq=sum(pde(m,d[f"pde{k}"],k,model=="HCP") for k,m in enumerate(nets))
            loss=obs+eq/80+2.5*bc+12.5*jump
            loss.backward()
            opt.step()
            if i==1 or i%100==0:
                assert digest()==fingerprint and t.isfinite(loss)
                log.append(dict(step=i,loss=loss.item(),obs=obs.item(),pde=eq.item(),bc=bc.item(),jump=jump.item()))
                print(seed,model,i,loss.item(),flush=True)
        folder=root/model
        folder.mkdir()
        for j,m in enumerate(nets,1):
            t.save({"net."+k:v for k,v in m.state_dict().items()},folder/f"net{j}.pth")
        (folder/"train.json").write_text(json.dumps(dict(seed=seed,points=fingerprint,
            steps=STEPS,seconds=time.perf_counter()-start,history=log),indent=2))

if __name__=="__main__":
    train(int(sys.argv[1]))
