"""Exploratory inverse stress test added after the first 5% pilot result."""
import night_extra as extra
from night_queue import seeds,root
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback

def trial(s,m):
    extra.out=root/'stress'
    extra.cases={'inverse20':(50,.2,True,['Nominal','Sobol','Hybrid50','GP','OriginalHybrid','OriginalSobol'])}
    return extra.trial('inverse20',s,m)

if __name__=='__main__':
    extra.out=root/'stress'
    extra.out.mkdir(exist_ok=False)
    arms=['Nominal','Sobol','Hybrid50','GP','OriginalHybrid','OriginalSobol']
    extra.cases={'inverse20':(50,.2,True,arms)}
    results={};failed=[]
    extra.report(results,failed)
    with (extra.out/'queue.log').open('x') as log,ProcessPoolExecutor(1) as pool:
        jobs={pool.submit(trial,s,m):('inverse20',s,m) for s in seeds for m in arms}
        for f in as_completed(jobs):
            job=jobs[f]
            try:results[job]=f.result()
            except Exception:
                traceback.print_exc(file=log)
                failed.append(job)
            print(len(results),job,len(failed),file=log,flush=True)
            extra.report(results,failed)
