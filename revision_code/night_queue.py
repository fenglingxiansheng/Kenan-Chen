"""Prespecified paired sunflower validation. No tuning on validation seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,sys,shutil,datetime,json

here=Path(__file__).resolve().parent
root=here/'night_validation'
seeds=(1201,1202,1203,1204,1205)
methods=('Hybrid50','Random','HybridRandom','ORDM','ResidualTop','HybridHCP','Sobol')
jobs=[(s,m) for s in seeds for m in methods[:2]]
jobs+=[(s,m) for m in ('HybridHCP','HybridRandom','ORDM','ResidualTop','Sobol') for s in seeds]

def worker(s,m):
    if shutil.disk_usage(root).free<1300000000:
        raise RuntimeError('disk reserve reached')
    suffix='.retry' if '--retry-missing' in sys.argv else ''
    with (root/f'{s}_{m}{suffix}.log').open('x') as out:
        subprocess.run([sys.executable,'-u',__file__,str(s),m],cwd=here,
                       stdout=out,stderr=subprocess.STDOUT,check=True)

def command(script,log):
    code=subprocess.call([sys.executable,'-X','utf8','-u',script],cwd=here,stdout=log,stderr=subprocess.STDOUT)
    if code:print(script,'FAILED',code,file=log,flush=True)

if __name__=='__main__' and sys.argv[1:]==['--retry-missing']:
    missing=[(s,m) for s,m in jobs if not (root/str(s)/m).exists()]
    assert all(m in ('HybridRandom','HybridHCP') for s,m in missing)
    with (root/'retry.log').open('x',encoding='utf8') as log, ThreadPoolExecutor(10) as pool:
        fs={pool.submit(worker,*job):job for job in missing}
        for f in as_completed(fs):
            print(datetime.datetime.now(),fs[f],f.exception() or 'done',file=log,flush=True)
            command('night_report.py',log)
elif __name__=='__main__' and len(sys.argv)>1:
    from adaptive_trial import run
    run(int(sys.argv[1]),sys.argv[2],output=root)
elif __name__=='__main__':
    root.mkdir(exist_ok=False)
    (root/'plan.json').write_text(json.dumps(dict(seeds=seeds,jobs=jobs,primary='final relative L2',
        schedule=[5000,6000,7000,8000,9000],obs=200,centers=[40,80,120,160,200]),indent=2))
    with (root/'queue.log').open('x',encoding='utf8') as log, ThreadPoolExecutor(9) as pool:
        fs={pool.submit(worker,*job):job for job in jobs}
        for f in as_completed(fs):
            print(datetime.datetime.now(),fs[f],f.exception() or 'done',file=log,flush=True)
            command('night_report.py',log)
        command('night_report.py',log)
        print('queue ended',file=log,flush=True)
