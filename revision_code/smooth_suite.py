"""Supplementary smooth-problem tests. Standalone, not a replacement for Tables 1-4."""
from pathlib import Path
import sys, time, json, hashlib
import torch as t
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'reproducibility'))
from run_paper_sections_33_34 import MLP, sobol_subdomains, boundary, source, laplacian

t.set_num_threads(1)
t.set_default_dtype(t.float64)
out=Path(__file__).parent/'smooth_results'
seeds=(101,202,303,404,505)

def phi(z):
    return t.sin(2*t.pi*z[:,:1])*(t.cos(2*t.pi*z[:,1:])-1)

def gp(x,y,z):
    # Zero-mean GP, length and nugget chosen by leave-one-out squared error.
    dist=t.cdist(x,x)**2
    best=float('inf')
    for ell in (.08,.16,.32,.64):
        K=(-dist/(2*ell**2)).exp()
        for ridge in (1e-8,1e-5,.001,.01,.1,1.):
            inv=t.cholesky_inverse(t.linalg.cholesky(K+ridge*t.eye(len(x))))
            w=inv@y
            score=float((w[:,0]/inv.diag()).square().mean())
            if score<best:
                best=score
                params=(ell,ridge,w)
    ell,ridge,w=params
    return t.cat([(-t.cdist(b,x)**2/(2*ell**2)).exp()@w for b in z.split(1024)]),[ell,ridge]

def run(seed,method,n=200,noise=0.,a=1000,inv=False,steps=600,budget=800,scaled=False,global_offset=400):
    assert budget in (100,200,400,800)
    inc=budget//5
    start=time.perf_counter()
    t.manual_seed(seed)
    coef=(a,1.)
    truth=1.5 if inv else 1.
    gen=t.Generator().manual_seed(seed+7)
    obs=[x[:n] for x in sobol_subdomains(200,seed,'cpu')]
    ys=[]
    for x,c in zip(obs,coef):
        clean=truth*phi(x)/c
        ys.append(clean+noise*clean.square().mean().sqrt()*t.randn(200,1,generator=gen)[:n])
    digest=hashlib.sha256(b''.join(v.numpy().tobytes() for v in obs+ys)).hexdigest()
    test=t.cartesian_prod(*[t.linspace(0,1,100)]*2)
    grids=[test[test[:,0]<.5],test[test[:,0]>.5]]
    gamma=t.stack((t.full((200,),.5),t.linspace(0,1,200)),1)
    targets=[truth*phi(x)/c for x,c in zip(grids,coef)]
    learn=inv and method not in ('GP','DataNN','Nominal')
    theta=t.tensor(1.,requires_grad=learn and not scaled)
    history=[]
    params=[]
    if method=='GP':
        pred=[]
        for x,y,z in zip(obs,ys,grids):
            p,h=gp(x,y,t.cat([z,gamma]))
            pred.append(p)
            params.append(h)
    else:
        nets=t.nn.ModuleList([MLP(48,3),MLP(48,3)])
        opt=t.optim.Adam([{'params':nets.parameters()},{'params':[theta],'lr':.003 if scaled else .001}],lr=.001)
        sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,5*steps,eta_min=1e-5)
        pools=sobol_subdomains(800,seed+100,'cpu')
        col=[q[:inc] for q in pools]
        bd=boundary(200,seed+200,'cpu')
        rng=t.Generator().manual_seed(seed+400)
        global_rng=t.Generator().manual_seed(seed+global_offset)
        center_rng=t.Generator().manual_seed(seed+900)
        scale=coef if scaled else (1.,1.)
        src_scale=[source(q).square().mean().detach() if scaled else 1. for q in pools]
        for stage in range(5):
            if scaled and learn and stage==1:theta.requires_grad_(True)
            assert all(len(q)==inc*(stage+1) and len(t.unique(q,dim=0))==len(q) for q in col)
            for _ in range(steps):
                loss=0.
                if method!='Nominal':
                    loss=(1 if scaled else 80)*sum((m(x)-c*y).square().mean() for m,x,y,c in zip(nets,obs,ys,scale))
                if method!='DataNN':
                    g=gamma.detach().requires_grad_()
                    u,v=[m(g)/c for m,c in zip(nets,scale)]
                    flux=t.autograd.grad((a*u-v).sum(),g,create_graph=True)[0][:,:1]
                    loss=loss+(1 if scaled else 1000)*((u-v).square().mean()+(flux/(2*t.pi if scaled else a+1)).square().mean())
                    for i,(m,c,q,b) in enumerate(zip(nets,coef,col,bd)):
                        z=q[t.randint(len(q),(128,))]
                        _,lap=laplacian(m,z)
                        loss=loss+(c/scale[i]*lap+theta*source(z)).square().mean()/src_scale[i]+(1 if scaled else 200)*m(b).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            history.append(float(theta.detach()))
            if stage<4 and method in ('ORDM','Hybrid50','HybridRandom'):
                with t.no_grad():
                    for k,(m,x,y) in enumerate(zip(nets,obs,ys)):
                        ids=(m(x)/scale[k]-y).abs()[:,0].topk(5).indices
                        if method=='HybridRandom':
                            ids=t.randperm(len(x),generator=center_rng)[:5]
                        centers=x[ids]
                        q=centers[:,None]+.08*t.randn(5,1024,2,generator=rng)
                        ok=(q[:,:,0]>k/2)&(q[:,:,0]<(k+1)/2)&(q[:,:,1]>0)&(q[:,:,1]<1)
                        count=inc//5 if method=='ORDM' else inc//10
                        parts=[p[v][:count] for p,v in zip(q,ok)]
                        if method!='ORDM':
                            g=t.rand(inc,2,generator=global_rng)[:inc//2]
                            g[:,0]=(g[:,0]+k)/2
                            parts.append(g)
                        col[k]=t.cat([col[k]]+parts)
            elif stage<4 and method=='Random':
                for k in (0,1):
                    q=t.rand(inc,2,generator=global_rng)
                    q[:,0]=(q[:,0]+k)/2
                    col[k]=t.cat([col[k],q])
            elif stage<4:
                col=[q[:inc*(stage+2)] for q in pools]
        with t.no_grad():
            pred=[m(t.cat([z,gamma]))/c for m,z,c in zip(nets,grids,scale)]
    err=[(p[:-200]-y).abs() for p,y in zip(pred,targets)]
    e=t.cat(err)
    assert t.isfinite(e).all()
    return dict(seed=seed,method=method,n=n,noise=noise,a=a,inverse=inv,hash=digest,scaled=scaled,history=history,
        used_obs=0 if method=='Nominal' else n,steps=0 if method=='GP' else steps*5,
        col=0 if method in ('GP','DataNN') else budget,gp=params,seconds=time.perf_counter()-start,
        theta=float(theta.detach()) if inv and method!='GP' else None,
        theta_error=abs(float(theta.detach())-truth) if inv and method!='GP' else None,
        interface_mae=float(t.cat([p[-200:] for p in pred]).abs().mean()),
        maximum=float(e.max()),mae=float(e.mean()),l2=float(e.norm()/t.cat(targets).norm()),
        sub_l2=[float(r.norm()/y.norm()) for r,y in zip(err,targets)])

def block(case):
    n,noise,a,inv,methods=case
    tag=f'n{n}_noise{noise}_a{a}_inverse{int(inv)}'
    records=[]
    for seed in seeds:
        paired=[]
        for m in methods:
            path=out/f'{tag}_{seed}_{m}.json'
            if path.exists():
                r=json.loads(path.read_text())
            else:
                r=run(seed,m,n,noise,a,inv)
                path.write_text(json.dumps(r,indent=2,allow_nan=False))
            paired.append(r)
        assert len({r['hash'] for r in paired})==1
        records+=paired
        print(tag,seed,[(r['method'],round(r['l2'],5)) for r in paired],flush=True)
    lines=[tag,'','|方法|相对 L²|MAE|Max|左域相对 L²|右域相对 L²|界面 MAE|参数绝对误差|',
           '|---|---|---|---|---|---|---|---|']
    for m in methods:
        rows=[r for r in records if r['method']==m]
        vals=np.array([[r['l2'],r['mae'],r['maximum'],*r['sub_l2'],r['interface_mae']] for r in rows])
        if rows[0]['theta_error'] is not None:
            vals=np.column_stack([vals,[r['theta_error'] for r in rows]])
        lines.append('|'+m+'|'+'|'.join(f'{v:.5g} ± {sd:.3g}' for v,sd in zip(vals.mean(0),vals.std(0,ddof=1)))+('|' if vals.shape[1]==7 else '|—|'))
    (out/(tag+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    out.mkdir(exist_ok=True)
    cases=[(50,.05,1000,True,['Nominal','Sobol','ORDM','GP']),
           (200,0,1000,False,['GP','DataNN','ORDM','Sobol']),
           (200,0,10,False,['ORDM','Sobol','GP']),
           (50,0,1000,False,['ORDM','Sobol','DataNN','GP']),
           (100,0,1000,False,['ORDM','DataNN','GP'])]
    cases.extend((200,v,1000,False,['GP','ORDM']) for v in (.5,.1,.2,.05,.01))
    with (out/'queue.log').open('a',encoding='utf8') as log, ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(block,c) for c in cases]
        for case,j in zip(cases,jobs):
            try:
                j.result()
                print('done',case,file=log,flush=True)
            except Exception:
                import traceback
                traceback.print_exc(file=log)
                log.flush()
