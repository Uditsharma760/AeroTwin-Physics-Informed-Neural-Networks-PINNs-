"""Reproducible CPU experiment. Evaluation coordinates never enter the optimizer."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .domain import exact, sample, sensors, BASE, SCALE, SECONDS, ALPHA
from .sample import generate
from .model import torch, heat, network


def tensor(a):
    return torch.tensor(a,dtype=torch.float32)


def scores(model,test,alpha):
    q = tensor(test).requires_grad_()
    y = model(q)
    err = (y.detach().numpy()-exact(test))*SCALE
    residual = heat(q,y,alpha).detach().numpy()
    return dict(mae_C=float(np.abs(err).mean()),rmse_C=float(np.sqrt(np.mean(err**2))),
                p95_C=float(np.percentile(np.abs(err),95)),max_C=float(np.abs(err).max()),
                residual_rms=float(np.sqrt(np.mean(residual**2))))


def run(steps=5000,seed=42,out="results",inverse=False):
    path = Path(out)
    path.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    colloc = tensor(generate(8192,seed,path/"collocation.csv"))
    # Use separate streams for labels and test points.
    rng = np.random.default_rng(seed+1)
    obs,y = sensors(rng)
    np.savetxt(path/"sensors.csv",np.column_stack((np.repeat(np.arange(1,9),9),
               obs[:,:3],obs[:,3]*SECONDS,BASE+SCALE*y)),delimiter=",",
               header="sensor,x,y,z,time_s,temperature_C",comments="",fmt="%.9g")
    ic,bc = sample(rng,512,"initial"),sample(rng,1024,"boundary")
    test = sample(np.random.default_rng(seed+2),4096)
    x0,b0,xb,bb,xs,bs = map(tensor,[ic,exact(ic),bc,exact(bc),obs,y])
    stats = dict(seed=seed,steps=steps,test_count=len(test),collocation=len(colloc),
                 sensor_min_C=float(BASE+SCALE*y.min()),sensor_max_C=float(BASE+SCALE*y.max()),
                 sensor_mean_C=float(BASE+SCALE*y.mean()),mode="inverse" if inverse else "forward")
    rows = []
    for kind in ("baseline","pinn"):
        torch.manual_seed(seed)
        model = network()
        learn = inverse and kind=="pinn"
        a = torch.tensor(-4.6,requires_grad=learn)
        params = list(model.parameters())+([a] if learn else [])
        opt = torch.optim.Adam(params,lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
        for step in range(1,steps+1):
            i,j,k = [torch.randint(length,(size,)) for length,size in
                     [(len(ic),96),(len(bc),128),(len(colloc),160)]]
            opt.zero_grad()
            pred = model(torch.cat([x0[i],xb[j],xs]))
            diff = (pred-torch.cat([b0[i],bb[j],bs])).square()
            initial,boundary,data = [part.mean() for part in diff.split([len(i),len(j),len(xs)])]
            phys = torch.zeros(())
            alpha = a.exp() if learn else ALPHA
            if kind=="pinn":
                q = colloc[k].requires_grad_()
                phys = heat(q,model(q),alpha).square().mean()
            loss = initial+boundary+data+.25*phys
            loss.backward()
            opt.step()
            schedule.step()
            if step==1 or step%100==0 or step==steps:
                rows.append([kind,step,*[v.item() for v in (initial,boundary,data,phys,loss)]])
                if step%500==0:
                    print(kind,step,loss.item(),flush=True)
        alpha = a.exp().item() if learn else ALPHA
        stats[kind] = scores(model,test,alpha)
        print(kind,stats[kind],flush=True)
        if kind=="pinn":
            stats["alpha"] = alpha
            torch.save(model.state_dict(),path/"thermal.pt")
            with torch.no_grad():
                pred = model(tensor(test)).numpy()
            np.savetxt(path/"test.csv",np.column_stack((test,BASE+SCALE*exact(test),BASE+SCALE*pred)),
                       delimiter=",",comments="",header="x,y,z,t,true_C,predicted_C",fmt="%.9g")
    with (path/"history.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["model","step","ic","bc","sensor","physics_term","total"])
        writer.writerows(rows)
    (path/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=5000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",default="results")
    p.add_argument("--inverse",action="store_true")
    run(**vars(p.parse_args()))
