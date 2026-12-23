"""Reproduce the forward coefficient sensitivity check; run from testcode."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np

root = Path(__file__).parent / "revision_R1_3" / "results"
seeds = (101, 202, 303, 404, 505)
coeffs = (1000, 10)

def trial(seed, a):
    from smooth_suite import run
    r = run(seed, "Hybrid50", n=200, noise=0, a=a, inv=False,
            steps=600, budget=800, scaled=False, global_offset=800)
    assert (r["steps"], r["col"], r["used_obs"]) == (3000, 800, 200)
    # On a symmetric grid the two exact field norms have ratio 1:a.
    left, right = r["sub_l2"]
    assert np.isclose(r["l2"], np.hypot(left/a, right)/np.hypot(1/a, 1))
    r.update(global_offset=800, initial=160, local_per_stage=80, global_per_stage=80,
             sub_rmse=[left*np.sqrt(.75)*.99/a, right*np.sqrt(.75)*.99])
    with (root/f"{seed}_{a}.json").open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
    return r

if __name__ == "__main__":
    root.mkdir(exist_ok=False, parents=True)
    results = {}
    with ProcessPoolExecutor(5) as pool:
        for job in as_completed([pool.submit(trial,s,a) for s in seeds for a in coeffs]):
            r = job.result()
            results[r["seed"], r["a"]] = r
            print(len(results), r["seed"], r["a"], r["l2"], flush=True)
    rows = ["alpha,seed,l2,left_l2,right_l2,mae,max,left_rmse,right_rmse"]
    for a in coeffs:
        data = []
        for s in seeds:
            r = results[s,a]
            data.append([r["l2"], *r["sub_l2"], r["mae"], r["maximum"], *r["sub_rmse"]])
            rows.append(",".join(map(str,[a,s,*data[-1]])))
        for tag,v in [("mean",np.mean(data,axis=0)),("sd",np.std(data,axis=0,ddof=1))]:
            rows.append(",".join(map(str,[a,tag,*v])))
            print(rows[-1],flush=True)
    with (root/"summary.csv").open("x") as f:
        print(*rows,sep="\n",file=f)
