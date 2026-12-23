"""Paired full-budget reruns for R2-4 and R2-5. CPU float64."""
import hashlib, json, time
from pathlib import Path
import numpy as np
from adaptive_trial import network, hybrid50, refine, nn, t, data, grad, exact, outer, H
from train_paired import pde
from smooth_suite import phi, sobol_subdomains, source, boundary

STEPS=(5000,6000,7000,8000,9000)
OFF=H*t.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])

def digest(*v):
    return hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in v)).hexdigest()

def valid(x,k,sun):
    q=x[...,None,:]+OFF
    if sun:
        return ((outer(q)==(k==0)) & (q.abs().amax(-1)<1)).all(-1)
    return ((q[...,0]>k/2)&(q[...,0]<(k+1)/2)&(q[...,1]>0)&(q[...,1]<1)).all(-1)

def setup(seed,sun,n,b):
    t.manual_seed(seed)
    if sun:
        d=data()
        col=[d.pop(f'pde{k}')[:40].clone() for k in (0,1)]
        if b==800:
            for k in (0,1):
                q=t.rand(4096,2,generator=t.Generator().manual_seed(seed+9200+k))*2-1
                col[k]=t.cat([col[k],q[valid(q,k,True)][:120]])
    else:
        d={}
        col=[]
        obs=sobol_subdomains(200,seed,'cpu')
        bd=boundary(200,seed+200,'cpu')
        for k,q in enumerate(sobol_subdomains(1024,seed+100,'cpu')):
            d[f'obs{k}']=obs[k][:n].clone()
            d[f'target{k}']=phi(obs[k][:n])[:,0]/(1 if k else 1000)
            d[f'edge{k}']=bd[k]
            col.append(q[valid(q,k,False)][:b//5].clone())
        d['interface']=t.stack([t.full((200,),.5),t.linspace(0,1,200)],1)
    nets=nn.ModuleList([network(),network()])
    return d,col,nets

def residual(m,x,k,sun,hcp=False):
    z=x.detach().requires_grad_()
    a=(10 if sun else 1000) if not k else 1
    rhs=(16*z.square().sum(1) if not k else 4.) if sun else -source(z)[:,0]
    if hcp:
        u=m((z[:,None,:]+OFF).reshape(-1,2)).view(-1,5)
        center=u[:,0]+.2*(u[:,1:].sum(1)-4*u[:,0]-rhs*(H**2/a))
    else:
        center=m(z)[:,0]
    g=grad(center,z)
    return a*sum(grad(g[:,j],z)[:,j] for j in (0,1))-rhs

def add(m,d,k,sun,method,inc,seed,stage,rng,glob):
    if sun and inc==40 and method in ('ORDM','OHCRDM'):
        return hybrid50(m,d,k,rng,glob,'ORDM',seed,stage)[0]
    if sun and inc==40 and method=='RAR-G':
        return refine(m,d,k,glob,'ResidualTop',seed,stage)[0]
    q=t.rand(4096,2,generator=glob)
    if sun:
        q=q*2-1
    else:
        q[:,0]=(q[:,0]+k)/2
    q=q[valid(q,k,sun)]
    if method in ('RDM','HCPRDM'):
        return q[:inc]
    if method in ('RAR-G','RAD'):
        q=q[:512]
        assert len(q)==512
        score=residual(m,q,k,sun).detach().square()
        if method=='RAR-G':
            return q[score.topk(inc).indices]
        return q[t.multinomial(score,inc,replacement=False,generator=rng)]
    assert method in ('ORDM','OHCRDM')
    with t.no_grad():
        obs=d[f'obs{k}']
        ids=(m(obs)[:,0]-d[f'target{k}']).abs().topk(5).indices
        if sun:
            u=t.rand(5,1024,2,generator=rng)
            ang=2*t.pi*u[:,:,0]
            shift=.1*u[:,:,1:].sqrt()*t.stack((ang.cos(),ang.sin()),-1)
        else:
            shift=.08*t.randn(5,1024,2,generator=rng)
        pts=obs[ids,None,:]+shift
        ok=valid(pts,k,sun)
        assert ok.sum(1).min()>=inc//10
        return t.cat([p[v][:inc//10] for p,v in zip(pts,ok)]+[q[:inc//2]])

@t.no_grad()
def evaluate(nets,sun):
    axis=t.linspace(-1 if sun else 0,1,200 if sun else 100)
    z=t.cartesian_prod(axis,axis)
    mask=outer(z) if sun else z[:,0]<.5
    u=t.empty(len(z))
    pred=t.empty_like(u)
    for k,i in enumerate((mask,~mask)):
        u[i]=exact(z[i],k) if sun else phi(z[i])[:,0]/(1 if k else 1000)
        pred[i]=nets[k](z[i])[:,0]
    e=(pred-u).abs()
    assert t.isfinite(e).all()
    return [float(e.norm()/u.norm()),float(e.mean()),float(e.max())],pred.view(len(axis),-1)

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)

def train(path,case,b,n,seed,method,smoke=False):
    sun=case=='sun'
    d,col,nets=setup(seed,sun,n,b)
    only=method=='DataNN'
    hcp=method in ('HCPRDM','OHCRDM')
    steps=(2,)*5 if smoke else STEPS
    pair=[digest(*nets.parameters()),digest(*d.values()),digest(*col)]
    opts=[t.optim.Adam(m.parameters(),lr=.001) for m in nets]
    rng=t.Generator().manual_seed(seed+5000)
    glob=t.Generator().manual_seed(seed+5000)
    rows=[]
    start=time.perf_counter()
    if path:
        path.mkdir(parents=True,exist_ok=True)
        np.savez(path/'fixed.npz',**{k:x.numpy() for k,x in d.items()})
    for stage,total in enumerate(steps,1):
        for k in (0,1):
            assert len(col[k])==len(col[k].unique(dim=0))==(1 if only else stage)*b//5
            assert valid(col[k],k,sun).all() and len(d[f'obs{k}'])==n
        if path and not only:
            np.savez(path/f'stage{stage}.npz',outside=col[0].numpy(),inside=col[1].numpy())
        for k in ((1,0) if sun else (0,1)):
            m=nets[k]
            if not only:
                z=d['interface'].detach().requires_grad_()
                if k:
                    target=(nets[0](z)[:,0]-(d['jump'] if sun else 0)).detach()
                else:
                    g=grad(nets[1](z)[:,0],z)
                    target=(d['flux']+(g*d['normal']).sum(1) if sun else g[:,0]).detach()
            for step in range(total):
                opts[k].zero_grad(set_to_none=True)
                obs=(m(d[f'obs{k}'])[:,0]-d[f'target{k}']).square().mean()
                loss=obs
                if not only:
                    z.grad=None
                    v=m(z)[:,0]
                    eq=pde(m,col[k],k,hcp) if sun else residual(m,col[k],k,False,hcp).square().mean()
                    if k:
                        jump=(v-target).square().mean()
                    else:
                        g=grad(v,z)
                        flux=10*(g*d['normal']).sum(1) if sun else 1000*g[:,0]
                        jump=((flux-target)/(1 if sun else 1001)).square().mean()
                    if sun:
                        bc=0. if k else (m(d['edge'])[:,0]-exact(d['edge'],0)).square().mean()
                    else:
                        bc=m(d[f'edge{k}']).square().mean()
                    loss=obs+eq/80+2.5*bc+12.5*jump
                loss.backward()
                opts[k].step()
                if path and (step+1)%1000==0:
                    assert t.isfinite(loss)
                    save(path/'progress.json',dict(stage=stage,k=k,step=step+1,seconds=time.perf_counter()-start))
        assert pair[1]==digest(*d.values())
        assert all(int(v['step'])==sum(steps[:stage]) for o in opts for v in o.state.values())
        if smoke and stage<5: metrics,pred=[],None
        else: metrics,pred=evaluate(nets,sun)
        rows.append(dict(stage=stage,epochs_per_subdomain=total,obs=n,points=0 if only else len(col[0]),
                         metrics=metrics,seconds=time.perf_counter()-start))
        if path:
            save(path/'log.json',rows)
            np.save(path/f'field{stage}.npy',pred.numpy())
            tmp=path/'state.tmp'
            t.save(dict(stage=stage,nets=nets.state_dict(),opts=[o.state_dict() for o in opts]),tmp)
            tmp.replace(path/'latest.pt')
        if stage<5 and not only:
            for k in (0,1):
                fresh=add(nets[k],d,k,sun,method,b//5,seed,stage,rng,glob)
                col[k]=t.cat([col[k],fresh])
    return dict(pair=pair,values=metrics,source='new',steps=sum(steps),seconds=rows[-1]['seconds'])

def archive(path,case,b,n,seed,method,check=False):
    # Match the exact adaptive_trial protocol, never a name-only match.
    mapping={'ORDM':'Hybrid50','OHCRDM':'HybridHCP','RAR-G':'ResidualTop','RDM':'Random'}
    if case!='sun' or b!=200 or n!=200 or method not in mapping:return
    src=Path(__file__).parent/'night_validation'/str(seed)/mapping[method]
    if not (src/'summary.json').exists():return
    d,col,nets=setup(seed,True,n,b)
    pair=[digest(*nets.parameters()),digest(*d.values()),digest(*col)]
    old=json.loads((src/'summary.json').read_text())
    assert pair==old['pair']
    logs=json.loads((src/'log.json').read_text())
    assert [r['epochs_per_subdomain'] for r in logs]==list(STEPS)
    assert all(r['obs']==n and r['points']==40*r['stage'] and r['fixed']==pair[1] for r in logs)
    ck=t.load(src/'checkpoint5.pt',weights_only=True,map_location='cpu')
    assert all(int(v['step'])==35000 for o in ck['opts'] for v in o['state'].values())
    nets.load_state_dict(ck['nets'])
    vals,_=evaluate(nets,True)
    assert np.allclose(vals,old['values'][:3],rtol=1e-6,atol=1e-10)
    if not check:
        import shutil
        path.mkdir(parents=True,exist_ok=True)
        for name in ['fixed.npz','log.json','evaluation.npz']+[f'stage{i}.npz' for i in range(1,6)]:
            shutil.copyfile(src/name,path/name)
        shutil.copyfile(src/'checkpoint5.pt',path/'latest.pt')
    return dict(pair=pair,values=vals,source=str(src),steps=35000,seconds=logs[-1]['elapsed'])
