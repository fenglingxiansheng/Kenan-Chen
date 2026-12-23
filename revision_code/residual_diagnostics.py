"""Re-evaluate the returned, unprojected subnetworks on the same interior grid."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from recover_verified_fields import load_model, fields
from train_paired import SEEDS, OUT as RUN

OUT=Path(__file__).parent/"paired_revision"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(3)
torch.set_default_dtype(torch.float64)
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.titleweight":"bold"})


def lap(u,z):
    grad=torch.autograd.grad(u.sum(),z,create_graph=True)[0]
    return sum(torch.autograd.grad(grad[:,k].sum(),z,retain_graph=True)[0][:,k] for k in (0,1))


def evaluate(folder):
    axis,pred,exact=fields(folder,True)
    x,y=np.meshgrid(axis,axis,indexing="ij")
    dist=np.hypot(x,y)-.5-np.sin(10*np.arctan2(y,x))/7
    mask=(np.maximum(abs(x),abs(y))<1)&(abs(dist)>1e-10)
    res=np.full_like(pred,np.nan,dtype=float)
    for i,region in enumerate((dist>0,dist<0),1):
        net=load_model(folder,i).double()
        pts=np.column_stack([x[mask&region],y[mask&region]])
        values=[]
        for batch in torch.tensor(pts,dtype=torch.float64).split(2048):
            z=batch.clone().requires_grad_()
            r2=z.square().sum(1)
            a,f,u=(10,-16*r2,(r2.square()+.05*torch.log(4*r2))/10) if i==1 else (1,-4,r2)
            assert (-a*lap(u,z)-f).abs().max()<1e-10
            values.append((-a*lap(net(z),z)-f).abs().detach().numpy())
        res[mask&region]=np.concatenate(values)
    assert np.isfinite(res[mask]).all()
    return dict(axis=axis,pred=pred,exact=exact,error=abs(pred-exact),res=res,folder=folder.name)


def main(seed):
    root=RUN/str(seed)
    records=[json.loads((root/m/"train.json").read_text()) for m in ("HCP","PINN")]
    assert records[0]["points"]==records[1]["points"] and all(r["steps"]==1000 for r in records)
    runs=[evaluate(root/m) for m in ("HCP","PINN")]
    stats={}
    limits={key:max(np.nanmax(run[key]) for run in runs) for key in ("error","res")}
    lo=min(min(d["pred"].min(),d["exact"].min()) for d in runs)
    hi=max(max(d["pred"].max(),d["exact"].max()) for d in runs)
    for i,d in enumerate(runs):
        a=d["axis"]
        j=np.argmin(abs(a+.6))
        r=d["res"]
        vals=r[np.isfinite(r)]
        stats[d["folder"]]=dict(n=len(vals),maximum=float(vals.max()),p95=float(np.percentile(vals,95)),
            rms=float(np.mean(vals**2)**.5),slice_y=float(a[j]),slice_max=float(np.nanmax(r[:,j])),
            error_max=float(d["error"].max()),relative_l2=float(np.linalg.norm(d["error"])/np.linalg.norm(d["exact"])))
        np.savez_compressed(root/d["folder"]/"evaluation.npz",**d)
        if seed!=SEEDS[0]: continue
        fig,axes=plt.subplots(2,2,figsize=(5.25,4.85),layout="constrained")
        for ax,key,title in zip(axes.flat,("pred","exact","error","res"),
                ("Predicted solution","Exact solution","Absolute error","PDE residual")):
            low,high=(0,limits[key]) if key in limits else (lo,hi)
            im=ax.imshow(d[key].T,extent=(-1,1,-1,1),origin="lower",vmin=low,vmax=high,
                         cmap="magma" if key=="res" else "viridis",interpolation="nearest")
            ax.set(title=title,xlabel="x",ylabel="y",xticks=[-1,-.5,0,.5,1],yticks=[-1,-.5,0,.5,1])
            ax.tick_params(labelsize=7)
            ax.title.set_fontsize(9)
            cb=fig.colorbar(im,ax=ax,shrink=.57,pad=.035,aspect=16)
            cb.ax.tick_params(labelsize=7)
            cb.set_label({"res":"Residual","error":"Error"}.get(key,"Solution value"),fontsize=8)
        fig.savefig(OUT/f"fig{5+i}.pdf")
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(5.2,2.1),layout="constrained")
        right=ax.twinx()
        for side,key,col,title,ls in [(ax,"error","#114f9c","Absolute error","-"),(right,"res","#a62919","Absolute PDE residual","--")]:
            side.plot(a,d[key][:,j],ls,color=col,lw=1.4)
            side.set_ylabel(title,color=col)
            side.tick_params(axis="y",labelcolor=col)
            side.set_ylim(0,1.08*max(np.nanmax(q[key][:,j]) for q in runs))
        ax.set(xlabel="x",xlim=(-1,1),title=f"Cross-section at y = {a[j]:.4f}")
        ax.grid(alpha=.22)
        fig.savefig(OUT/f"fig{7+i}.pdf")
        plt.close(fig)
    print(json.dumps(stats,indent=2))
    return stats


if __name__=="__main__":
    results={s:main(s) for s in SEEDS}
    (OUT/"metrics.json").write_text(json.dumps(results,indent=2))
