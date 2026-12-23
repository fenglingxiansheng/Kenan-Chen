"""Paired PINN/HCP, fixed geometry, five alternating stages, final iterate."""
from adaptive_trial import network,t,nn,grad,exact,data,H,SEEDS,OUT,np,json,time,hashlib
from train_paired import pde
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback

root=OUT.parent/'fixed35'
schedule=[5000,6000,7000,8000,9000]

def train(seed,method):
    p=root/str(seed)/method
    p.mkdir(parents=True,exist_ok=False)
    t.manual_seed(seed)
    d=data()
    nets=nn.ModuleList([network(),network()])
    opts=[t.optim.Adam(m.parameters(),lr=.001) for m in nets]
    digest=lambda:hashlib.sha256(b''.join(v.numpy().tobytes() for v in d.values())).hexdigest()
    fixed=digest()
    init=hashlib.sha256(b''.join(w.detach().numpy().tobytes() for w in nets.parameters())).hexdigest()
    np.savez(p/'points.npz',**{k:v.numpy() for k,v in d.items()})
    t.save(nets.state_dict(),p/'init.pt')
    with (p/'progress.log').open('x') as log:
        start=time.perf_counter()
        print(seed,method,init,fixed,file=log,flush=True)
        for stage,steps in enumerate(schedule,1):
            for k in (1,0):
                m=nets[k]
                z=d['interface'].detach().requires_grad_()
                if k:
                    target=(nets[0](z)[:,0]-d['jump']).detach()
                else:
                    target=(d['flux']+(grad(nets[1](z)[:,0],z)*d['normal']).sum(1)).detach()
                for step in range(1,steps+1):
                    opts[k].zero_grad(set_to_none=True)
                    z.grad=None
                    v=m(z)[:,0]
                    obs=(m(d[f'obs{k}'])[:,0]-d[f'target{k}']).square().mean()
                    eq=pde(m,d[f'pde{k}'],k,method=='HCP')
                    if k:
                        jump=(v-target).square().mean()
                        bc=0.
                    else:
                        jump=(10*(grad(v,z)*d['normal']).sum(1)-target).square().mean()
                        bc=(m(d['edge'])[:,0]-exact(d['edge'],0)).square().mean()
                    loss=obs+eq/80+2.5*bc+12.5*jump
                    loss.backward()
                    opts[k].step()
                    if step==1 or step%500==0:
                        assert t.isfinite(loss) and digest()==fixed
                        print(stage,k,step,loss.item(),eq.item(),round(time.perf_counter()-start,1),file=log,flush=True)
            t.save(dict(nets=nets.state_dict(),opts=[o.state_dict() for o in opts],stage=stage),p/f'checkpoint{stage}.pt')
        assert all(int(v['step'])==35000 for o in opts for v in o.state.values())
        for j,m in enumerate(nets,1):
            t.save({'net.'+key:w for key,w in m.state_dict().items()},p/f'net{j}.pth')
        (p/'done.json').write_text(json.dumps(dict(seed=seed,method=method,init=init,fixed=fixed,
            schedule=schedule,seconds=time.perf_counter()-start,torch=t.__version__,h=H)))
    return seed,method

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with (root/'queue.log').open('x') as log, ProcessPoolExecutor(6) as pool:
        tasks=[pool.submit(train,s,m) for s in SEEDS for m in ('PINN','HCP')]
        ok=[]
        for task in as_completed(tasks):
            try:
                ok.append(task.result())
                print('done',ok[-1],file=log,flush=True)
            except Exception:
                traceback.print_exc(file=log)
                log.flush()
        if len(ok)==6:
            try:
                from evaluate_fixed35 import report
                report(root)
                print('report complete',file=log,flush=True)
            except Exception:
                traceback.print_exc(file=log)
                raise
