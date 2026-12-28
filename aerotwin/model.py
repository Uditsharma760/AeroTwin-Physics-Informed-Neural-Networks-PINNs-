"""DeepXDE networks and autograd operators in dimensionless Cartesian coordinates."""
import os
os.environ["DDE_BACKEND"] = "pytorch"
import torch
import deepxde as dde
from .domain import ALPHA


def network(outputs=1):
    net = dde.nn.FNN([4,48,48,48,outputs],"tanh","Glorot uniform")
    def transform(q):
        return torch.cat((q[:,:2]*2,2*q[:,2:]-1),dim=1)
    net.apply_feature_transform(transform)
    return net


def grad(y,q):
    return torch.autograd.grad(y,q,torch.ones_like(y),create_graph=True)[0]


def laplacian(d,q):
    return sum(grad(d[:,j:j+1],q)[:,j:j+1] for j in range(3))


def heat(q,theta,alpha=ALPHA):
    d = grad(theta,q)
    return d[:,3:4]-alpha*laplacian(d,q)


def flow(q,fields,nu=.015):
    """Incompressible momentum and continuity for an independent fluid benchmark."""
    u,v,w,p = fields.split(1,dim=1)
    velocity = fields[:,:3]
    pressure = grad(p,q)
    derivatives = [grad(component,q) for component in (u,v,w)]
    momentum = [d[:,3:4]+(velocity*d[:,:3]).sum(1,keepdim=True)
                +pressure[:,j:j+1]-nu*laplacian(d,q)
                for j,d in enumerate(derivatives)]
    divergence = sum(d[:,j:j+1] for j,d in enumerate(derivatives))
    return torch.cat(momentum+[divergence],1)
