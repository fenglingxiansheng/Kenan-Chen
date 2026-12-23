"""Rebuild interim/final report on completed checkpoints; never rank partial pairs."""
from night_queue import root,seeds,methods,jobs,json,datetime
import numpy as np,hashlib,traceback

def inspect(p, observations=200, *, schedule=(5000,6000,7000,8000,9000)):
    from residual_diagnostics import evaluate,torch
    torch.set_num_threads(1)
    log=json.loads((p/'log.json').read_text())
    assert [r['epochs_per_subdomain'] for r in log]==list(schedule)
    with np.load(p/'fixed.npz') as d:
        fp=hashlib.sha256(b''.join(d[k].tobytes() for k in d.files)).hexdigest()
        assert all(r['obs']==observations and r['fixed']==fp for r in log)
        assert all(d[f'obs{k}'].shape==(observations,2) for k in (0,1))
        prev={}
        for stage in range(1,6):
            with np.load(p/f'stage{stage}.npz') as q:
                for k,key in enumerate(('outside','inside')):
                    z=q[key]
                    assert len(z)==len(np.unique(z,axis=0))==stage*40
                    if stage>1:
                        assert np.array_equal(prev[key],z[:-40])
                        if p.name.startswith('Hybrid'):
                            ids=log[stage-2][f'centers{k}']
                            assert len(set(ids))==5 and log[stage-2]['split']==[20,20]
                            assert np.linalg.norm(z[-40:-20].reshape(5,4,2)-d[f'obs{k}'][ids,None,:],axis=2).max()<=.1
                    prev[key]=z
                if stage==1:
                    first=hashlib.sha256(b''.join(prev[k].tobytes() for k in prev)).hexdigest()
    ck=torch.load(p/'checkpoint5.pt',weights_only=True,map_location='cpu')
    assert all(int(v['step'])==sum(schedule) for o in ck['opts'] for v in o['state'].values())
    f=evaluate(p)
    e=f['error']
    r=f['res'][np.isfinite(f['res'])]
    assert len(r)==39204 and np.isfinite(e).all()
    np.savez_compressed(p/'evaluation.npz',**f)
    return dict(pair=[log[0]['init'],fp,first],values=[float(x) for x in
        [np.linalg.norm(e)/np.linalg.norm(f['exact']),e.mean(),e.max(),np.mean(r**2)**.5,r.max(),log[-1]['elapsed']]])

def save(p,content):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(content,encoding='utf8')
    tmp.replace(p)

def main():
    result={}; errors=[]; live=[]
    for s,m in jobs:
        p=root/str(s)/m
        if not (p/'checkpoint5.pt').exists():
            if p.exists(): live.append(f'{s} {m}：已保存 {len(list(p.glob("checkpoint*.pt")))}/5 轮')
            continue
        try:
            cache=p/'summary.json'
            if not cache.exists():save(cache,json.dumps(inspect(p),allow_nan=False))
            r=json.loads(cache.read_text())
            assert all(y['pair']==r['pair'] for (i,_),y in result.items() if i==s)
            if m.startswith('Hybrid') and (s,'Random') in result:
                for j in range(2,6):
                    with np.load(p/f'stage{j}.npz') as q,np.load(p.parent/'Random'/f'stage{j}.npz') as b:
                        assert all(np.array_equal(q[k][-20:],b[k][-40:-20]) for k in q.files)
            result[s,m]=r
        except Exception:
            traceback.print_exc()
            errors.append(f'{s} {m}')
    rows=['# 返修验收｜太阳花独立验证', '', f'刷新：{datetime.datetime.now():%Y-%m-%d %H:%M:%S}。通过核查 {len(result)}/35。核查异常：{errors or "无"}。未齐五个种子不做方法排名。','',
        '种子 1201–1205，与筛选用 101/202/303 分开。每域固定 200 观测，配点 40→200，五轮每域 35000 步；8×100 tanh，取末态。主指标：200×200 网格相对 L²。残差为 39204 个内部点的未投影连续残差。时间为并发运行墙钟秒，不作公平测速。','',
        'Hybrid50：20 个高失配邻域点 + 20 个全域随机点；HybridRandom 仅将五个中心改为随机观测点；HybridHCP 加局部投影。ORDM 指原纯局部方法。ResidualTop 是候选残差排序，不是 FI-PINN。','',
        '|策略|完成|相对 L²|MAE|最大误差|残差 RMS|残差最大值|秒|','|---|---|---|---|---|---|---|---|']
    complete={}
    for m in methods:
        a=np.array([result[s,m]['values'] for s in seeds if (s,m) in result])
        desc='—|'*6
        if len(a)==5:
            complete[m]=a[:,0]
            desc=''.join(f'{v:.5g} ± {d:.3g}|' for v,d in zip(a.mean(0),a.std(0,ddof=1)))
        rows.append(f'|{m}|{len(a)}/5|'+desc)
    rows+=['','## 配对分析','', '以下按种子配对，不删除异常值。区间为配对均值差的探索性 95% t 区间，未作多重校正。负差表示前者误差低。','']
    for m in methods[1:]:
        a,b=('HybridHCP','Hybrid50') if m=='HybridHCP' else ('Hybrid50',m)
        if a not in complete or b not in complete: continue
        x,y=complete[a],complete[b]
        diff=x-y
        delta=diff.mean();hw=2.77645*diff.std(ddof=1)/np.sqrt(5)
        loo=(diff.sum()-diff)/4
        note='去掉任一种子后方向稳定' if (loo>0).all() or (loo<0).all() else '去掉一个种子即可改变方向，需谨慎'
        rows.append(f'- {a} 对 {b}：均值相对变化 {100*(x.mean()/y.mean()-1):+.1f}%，前者更低 {sum(diff<0)}/5；配对差 {delta:.5g} [{delta-hw:.5g}, {delta+hw:.5g}]；{note}。')
        if b=='HybridRandom':
            rows.append('  此项单独检验按观测失配选中心的贡献。'+('方向支持失配选点，仍限本算例。' if delta+hw<0 else '证据不足以主张失配选中心稳定优于随机中心。'))
    rows+=['','## 逐种子相对 L²','','|方法|1201|1202|1203|1204|1205|','|---|---|---|---|---|---|']
    for m in methods:
        rows.append('|'+m+'|'+''.join((f"{result[s,m]['values'][0]:.6g}" if (s,m) in result else '—')+'|' for s in seeds))
    rows+=['','## 尚未生成末轮检查点的已启动任务','',*live]
    save(root/'report.md','\n'.join(rows)+'\n')
    print(len(result),'verified',errors)
if __name__=='__main__':main()
