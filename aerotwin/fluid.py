"""Separate incompressible Taylor-Green vortex on a unit box, constant in z."""
import json
from pathlib import Path
from .model import torch, network, flow


def vortex(q):
    x,y,_,t = q.split(1,1)
    a = torch.exp(-.03*t)
    return torch.cat([x.sin()*y.cos()*a,-x.cos()*y.sin()*a,x*0,
                     .25*((2*x).cos()+(2*y).cos())*a.square()],1)


def main(steps=1500,out="results"):
    torch.set_num_threads(2)
    torch.manual_seed(21)
    model = network(4)
    opt = torch.optim.Adam(model.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    wall = torch.rand(640,4)
    for j in range(6):
        wall[j:600:6,j//2] = j%2
    wall[600:,3] = 0.
    target = vortex(wall)
    for _ in range(steps):
        opt.zero_grad()
        q = torch.rand(96,4,requires_grad=True)
        loss = (model(wall)-target).square().mean()+.1*flow(q,model(q)).square().mean()
        loss.backward()
        opt.step()
        schedule.step()
    q = torch.rand(1024,4,requires_grad=True)
    pred = model(q)
    result = dict(steps=steps,test_count=len(q),
                  fields_rmse=(pred-vortex(q)).square().mean().sqrt().item(),
                  residual_rms=flow(q,pred).square().mean().sqrt().item())
    path = Path(out)
    path.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(),path/"flow.pt")
    (path/"flow.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
