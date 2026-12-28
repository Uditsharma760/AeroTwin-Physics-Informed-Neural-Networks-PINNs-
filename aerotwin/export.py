"""Export the trained network on a closed mesh. Temperatures stored in tenths of °C."""
from pathlib import Path
import json
import numpy as np
from .domain import mesh, BASE, SCALE, SECONDS
from .model import network,torch


def load(path=Path("results")):
    torch.set_num_threads(2)
    net = network()
    net.load_state_dict(torch.load(path/"thermal.pt",map_location="cpu",weights_only=True))
    return net.eval()


@torch.no_grad()
def predict(net,xyz,seconds):
    q = np.column_stack((xyz,np.full(len(xyz),seconds/SECONDS)))
    return BASE+SCALE*net(torch.tensor(q,dtype=torch.float32)).numpy().ravel()


def export(path=Path("results")):
    net = load(path)
    vertices,faces = mesh()
    sensor = np.loadtxt(path/"sensors.csv",delimiter=",",skiprows=1).reshape(8,9,6)
    times = np.linspace(0,SECONDS,41)
    field = np.array([predict(net,vertices,t) for t in times])
    probes = np.array([predict(net,sensor[:,0,1:4],t) for t in times])
    data = dict(vertices=vertices.round(6).tolist(),faces=faces.flatten().tolist(),
                times=times.tolist(),values=np.rint(10*field).astype(int).tolist(),
                readings=sensor[:,:,5].round(2).tolist(),probes=probes.T.astype(float).round(2).tolist(),
                locations=sensor[:,0,1:4].tolist(),
                stats=json.loads((path/"metrics.json").read_text()))
    dest = Path("frontend/src/data.json")
    dest.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(dest,len(vertices),"vertices,",len(faces),"triangles",field.min(),field.max())


if __name__ == "__main__":
    export()
