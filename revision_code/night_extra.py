from night_queue import root,seeds,json,datetime,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback, numpy as np

out=root/'extra'
cases={
 'inverse':(50,.05,True,['Nominal','Sobol','Hybrid50','GP','OriginalHybrid','OriginalSobol']),
 'clean':(200,0,False,['Hybrid50','Random','HybridRandom','Sobol','GP','DataNN']),
 'noise50':(200,.5,False,['Hybrid50','Random','HybridRandom','Sobol','GP']),
 'noise20':(200,.2,False,['Hybrid50','Random','HybridRandom','Sobol','GP']),
 'sparse':(50,0,False,['Hybrid50','Random','HybridRandom','Sobol','GP','DataNN']),
 'noise05':(200,.05,False,['Hybrid50','Random','HybridRandom','Sobol','GP']),
 'noise10':(200,.1,False,['Hybrid50','Random','HybridRandom','Sobol','GP']),
}
def trial(tag,s,m):
    from smooth_suite import run
    n,noise,inv,_=cases[tag]
    method={'OriginalHybrid':'Hybrid50','OriginalSobol':'Sobol'}.get(m,m)
    if shutil.disk_usage(root).free<1000000000:raise RuntimeError('disk reserve')
    r=run(s,method,n,noise,inv=inv,budget=200,scaled=inv and not m.startswith('Original') and m!='GP',global_offset=800)
    r['arm']=m
    (out/f'{tag}_{s}_{m}.json').write_text(json.dumps(r,allow_nan=False,indent=2))
    return r

def report(results,fail):
    rows=['# 连续界面补充实验（非主表）','',f'更新 {datetime.datetime.now():%H:%M:%S}，完成 {len(results)}，失败 {len(fail)}。种子 1201–1205。每域最终 200 配点，3×48 tanh，五轮联合更新共 3000 步，100×100 测试网格。GP 仅用观测做分域留一选参。噪声按分域观测 RMS 定义。','',
          '反演真实倍数 1.5，初值 1。OriginalHybrid、OriginalSobol 为原始直接联合训练。新配置用网络输出 αu、归一化源项损失、调整界面与边界权重、第一轮冻结系数、其后参数初始学习率 0.003。Nominal 固定系数为 1 且不用观测。此为组合诊断，不能把改善单独归因于采样。GP 不反演系数。']
    for tag,(n,noise,inv,arms) in cases.items():
        pairs=[s for s in seeds if all((tag,s,m) in results for m in arms)]
        rows+=['',f'## {tag}：每域 {n} 个观测，噪声 {noise:.0%}，配齐 {len(pairs)}/5','']
        if len(pairs)<5:continue
        assert all(len({results[tag,s,m]['hash'] for m in arms})==1 for s in seeds)
        rows+=['|方法|相对 L²|MAE|最大误差|系数绝对误差|','|---|---|---|---|---|']
        scores={}
        for m in arms:
            keys=['l2','mae','maximum']+(['theta_error'] if inv and m!='GP' else [])
            a=np.array([[results[tag,s,m][k] for k in keys] for s in seeds])
            scores[m]=a[:,0]
            rows.append('|'+m+'|'+''.join(f'{v:.5g} ± {d:.3g}|' for v,d in zip(a.mean(0),a.std(0,ddof=1)))+('—|' if len(keys)==3 else ''))
        rows+=['','Hybrid50 配对相对 L²（负差为混合组更低）：','']
        for m in arms:
            if m=='Hybrid50':continue
            delta=scores['Hybrid50']-scores[m]
            rows.append(f'- 对 {m}：均差 {delta.mean():+.5g}，较低 {sum(delta<0)}/5。')
        if inv:
            rows+=['','逐轮平均系数（真值 1.5）：','']
            for m in arms:
                if m!='GP':rows.append(f"- {m}: "+' → '.join(f'{x:.4f}' for x in np.mean([results[tag,s,m]['history'] for s in seeds],axis=0)))
            rows.append('反演组优于标称源项的平均场误差。' if scores['Hybrid50'].mean()<scores['Nominal'].mean() else '反演组未改善标称源项平均场误差，不能主张重建增益。')
    if fail:rows+=['',str(fail)]
    tmp=out/'report.tmp'
    tmp.write_text('\n'.join(rows)+'\n',encoding='utf8')
    tmp.replace(out/'report.md')

if __name__=='__main__':
    out.mkdir(exist_ok=False)
    results={};failed=[]
    report(results,failed)
    with (out/'queue.log').open('x') as log,ProcessPoolExecutor(3) as pool:
        jobs={pool.submit(trial,k,s,m):(k,s,m) for k,v in cases.items() for s in seeds for m in v[3]}
        for f in as_completed(jobs):
            job=jobs[f]
            try:results[job]=f.result()
            except Exception:
                traceback.print_exc(file=log)
                failed.append(job)
            print(len(results),job,len(failed),file=log,flush=True)
            report(results,failed)
