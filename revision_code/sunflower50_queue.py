from pathlib import Path
import sys, subprocess, json, shutil, datetime, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

here=Path(__file__).resolve().parent
root=here/'sunflower50'
seeds=range(1201,1206)
methods=('Hybrid50','HybridRandom','Random','Sobol')
jobs=[(s,m) for s in seeds for m in methods]

def verify(s,m):
    p=root/str(s)/m
    old=here/'night_validation'/str(s)/m
    with np.load(p/'fixed.npz') as d,np.load(old/'fixed.npz') as ref:
        for key in ref.files:
            expected=ref[key][:50] if key.startswith(('obs','target')) else ref[key]
            assert np.array_equal(d[key],expected), key
    with np.load(p/'stage1.npz') as d,np.load(old/'stage1.npz') as ref:
        assert all(np.array_equal(d[k],ref[k]) for k in ref.files)

def worker(s,m):
    if shutil.disk_usage(root).free<1000000000:
        raise RuntimeError('Free space below 1 GB')
    with (root/f'{s}_{m}.log').open('x') as log:
        subprocess.run([sys.executable,'-X','utf8','-u',__file__,str(s),m],cwd=here,
                       stdout=log,stderr=subprocess.STDOUT,check=True)

def report():
    from night_report import save
    results={}
    for s,m in jobs:
        p=root/str(s)/m
        if not (p/'verified.json').exists():continue
        results[s,m]=json.loads((p/'verified.json').read_text())
    rows=['# 太阳花界面｜50 个固定观测点/域','',f'核验完成 {len(results)}/20；{datetime.datetime.now():%Y-%m-%d %H:%M:%S}',
          '每域 35000 步，40→200 配点，取末态；Hybrid50 = ORDM，HybridRandom = 随机中心，二者均为 20 局部 + 20 全域。','',
          '|种子|'+ '|'.join(methods)+'|','|---|---|---|---|---|']
    for s in seeds:
        subset=[results[s,m] for m in methods if (s,m) in results]
        assert all(r['pair']==subset[0]['pair'] for r in subset)
        for m in methods[:2]:
            if (s,m) in results and (s,'Random') in results:
                for j in range(2,6):
                    with np.load(root/str(s)/m/f'stage{j}.npz') as q,np.load(root/str(s)/'Random'/f'stage{j}.npz') as b:
                        assert all(np.array_equal(q[k][-20:],b[k][-40:-20]) for k in q.files)
        rows.append(f'|{s}|'+ '|'.join(f"{results[s,m]['values'][0]:.7g}" if (s,m) in results else '—' for m in methods)+'|')
    if len(results)==20:
        rows+=['','|方法|相对 L²|MAE|最大绝对误差|残差 RMS|残差最大值|ORDM 相对 L² 更低次数|','|---|---|---|---|---|---|---|']
        for m in methods:
            a=np.array([results[s,m]['values'][:5] for s in seeds])
            wins=sum(results[s,methods[0]]['values'][0]<results[s,m]['values'][0] for s in seeds)
            rows.append('|'+m+'|'+''.join(f'{v:.6g} ± {sd:.4g}|' for v,sd in zip(a.mean(0),a.std(0,ddof=1)))+(f'{wins}/5|' if m!=methods[0] else '—|'))
    save(root/'report.md','\n'.join(rows)+'\n')

if __name__=='__main__':
    if len(sys.argv)==3:
        from adaptive_trial import run
        from night_report import inspect,save
        s,m=int(sys.argv[1]),sys.argv[2]
        assert (s,m) in jobs
        run(s,m,output=root,observations=50)
        verify(s,m)
        p=root/str(s)/m
        r=inspect(p,50)
        assert r['pair'][0]==json.loads((here/'night_validation'/str(s)/m/'summary.json').read_text())['pair'][0]
        save(p/'verified.json',json.dumps(r,allow_nan=False))
    elif sys.argv[1:]==['report']:
        report()
    else:
        root.mkdir(exist_ok=False)
        (root/'plan.json').write_text(json.dumps(dict(jobs=jobs,obs=50,steps=[5000,6000,7000,8000,9000],primary='final relative L2'),indent=2))
        report()
        with ThreadPoolExecutor(8) as pool:
            fs={pool.submit(worker,*j):j for j in jobs}
            for f in as_completed(fs):
                print(datetime.datetime.now(),fs[f],f.exception() or 'done',flush=True)
                try:report()
                except Exception:traceback.print_exc()
