from residual_diagnostics import evaluate,load_model,SEEDS,torch as t,np,json,Path
from train_paired import H,outer

def verify(root):
    for seed in SEEDS:
        p=root/str(seed)
        a,b=[p/m for m in ('PINN','HCP')]
        x,y=[np.load(f/'points.npz') for f in (a,b)]
        assert all(np.array_equal(x[key],y[key]) for key in x.files)
        for k in (0,1):
            assert x[f'obs{k}'].shape==(200,2) and x[f'pde{k}'].shape==(100,2)
        m,n=[t.load(f/'init.pt',weights_only=True,map_location='cpu') for f in (a,b)]
        assert all(t.equal(m[key],n[key]) for key in m)
        assert sum(key.endswith('weight') for key in m)==18

@t.no_grad()
def stencil(p):
    off=H*t.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
    A=t.tensor([-4.,1.,1.,1.,1.])
    d=np.load(p/'points.npz')
    raw=[];post=[]
    for k in (0,1):
        z=t.tensor(d[f'pde{k}'])
        q=z[:,None,:]+off
        assert ((outer(q)==(k==0)) & (q.abs().amax(-1)<1)).all()
        a=10 if k==0 else 1
        rhs=16*z.square().sum(1) if k==0 else 4.
        u=load_model(p,k+1).double()(q.reshape(-1,2)).view(-1,5)
        before=a*(u@A)/H**2-rhs
        raw.append(float(before.abs().max()))
        if p.name=='HCP':
            projected=u-(before*H**2/a/20)[:,None]*A
            post.append(float((a*(projected@A)/H**2-rhs).abs().max()))
    return max(raw),max(post) if post else None

def report(root):
    verify(root)
    stats={}
    methods=('PINN','HCP')
    for seed in SEEDS:
        runs={}
        for m in methods:
            p=root/str(seed)/m
            meta=json.loads((p/'done.json').read_text())
            assert meta['schedule']==[5000,6000,7000,8000,9000]
            d=evaluate(p)
            runs[m]=d
            np.savez_compressed(p/'evaluation.npz',**d)
        axis=runs['PINN']['axis']
        j=np.nanargmax(runs['PINN']['res'])%len(axis)
        old=np.argmin(abs(axis+.6))
        stats[seed]={}
        for m,d in runs.items():
            r=d['res']
            v=r[np.isfinite(r)]
            assert len(v)==39204
            raw,post=stencil(root/str(seed)/m)
            stats[seed][m]=dict(rel_l2=float(np.linalg.norm(d['error'])/np.linalg.norm(d['exact'])),
                mae=float(d['error'].mean()),max_error=float(d['error'].max()),maximum=float(v.max()),
                rms=float(np.mean(v**2)**.5),p95=float(np.percentile(v,95)),
                original=float(np.nanmax(r[:,old])),peak_line=float(np.nanmax(r[:,j])),
                peak_y=float(axis[j]),raw=raw,projected=post)
    (root/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    rows=['# PINN / HCP：固定配点、每域 35000 步','',
          '太阳花界面，三对种子；每域固定 100 个内部中心、200 个观测，8×100 tanh，Adam 0.001，内域再外域，五轮 5000–9000 步。仅 HCP 的 PDE 损失采用投影中心，h=0.01。评估末态原始网络，不选择最优轮次。','',
          '解误差：200×200 网格；连续残差：39204 个内部点自动微分计算 |−αΔu−f|。原截线 y≈−0.598；峰值线取每个 PINN 全域最大残差所在行，对 HCP 使用同一行。末两列均为训练中心处的离散残差最大值。','',
          '|指标|PINN 均值 ± 样本标准差|HCP 均值 ± 样本标准差|HCP 较低次数|','|---|---:|---:|---:|']
    keys=['rel_l2','mae','max_error','maximum','rms','p95','original','peak_line','raw']
    for key,label in zip(keys,['相对 L²','MAE','最大解误差','连续最大值','连续 RMS','连续 P95','原截线最大值','峰值线最大值','投影前离散最大值']):
        a=np.array([[stats[s][m][key] for s in SEEDS] for m in methods])
        rows.append('|'+label+'|'+''.join(f'{v.mean():.6g} ± {v.std(ddof=1):.3g}|' for v in a)+f'{(a[1]<a[0]).sum()}/3|')
    rows+=['','|种子|方法|相对 L²|连续最大值|RMS|原截线|峰值 y|峰值线|离散投影前|离散投影后|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        for m in methods:
            v=stats[s][m]
            rows.append(f'|{s}|{m}|'+''.join('—|' if v[k] is None else f'{v[k]:.6g}|' for k in
                ['rel_l2','maximum','rms','original','peak_y','peak_line','raw','projected']))
    (root/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf8')

if __name__=='__main__':
    report(Path(__file__).parent/'fixed35')
