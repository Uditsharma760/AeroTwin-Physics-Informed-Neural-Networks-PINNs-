"""Generate the exact training collocation set as a portable CSV."""
import argparse
from pathlib import Path
import numpy as np
from .domain import sample


def generate(count=8192, seed=42, path="results/collocation.csv"):
    if count<1:
        raise ValueError("count must be positive")
    points = sample(np.random.default_rng(seed),count)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(path,points,delimiter=",",header="x,y,z,t",comments="",fmt="%.10g")
    return points


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count",type=int,default=8192)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--path",default="results/collocation.csv")
    generate(**vars(p.parse_args()))
