"""Recompute the two B-series reference scans in a separate output directory."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import numpy as np
import pyscf
from pyscf import gto, scf
from molml.surfaces import formaldehyde, ethanol

KCAL = 627.509474
basis = "6-31g*"


def compute(job):
    name, params = job
    if name == "formaldehyde":
        atoms, R = "COHH", formaldehyde(*params)
    else:
        atoms, R = "CCOHHHHHH", ethanol(*params)
    mol = gto.M(atom=list(zip(atoms,R)), basis=basis, unit="Angstrom",
                charge=0, spin=0, verbose=0, cart=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 100
    energy = mf.kernel()
    return float(energy), bool(mf.converged), int(mf.cycles)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("recomputed"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(pyscf=pyscf.__version__, basis=basis, spherical=True, method="RHF",
                conv_tol=1e-11, max_cycle=100, kcal_per_hartree=KCAL, failures=[])
    definitions = [
        ("formaldehyde",["r","h"],[(i/1000,j/1000) for i in range(1080,1381,15)
                                   for j in range(-350,351,35)], (1.2,0.)),
        ("ethanol",["phi"],[(i,) for i in range(-180,180,5)], (-180,))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name,cols,grid,anchor in definitions:
            values=list(pool.map(compute,[(name,point) for point in grid]))
            e0=values[grid.index(anchor)][0]
            meta[name] = dict(anchor=anchor, E0_hartree=e0, points=len(values))
            with (args.out/f"{name}.csv").open('w', newline='') as f:
                writer=csv.writer(f,lineterminator='\n')
                writer.writerow(["id",*cols,"E_hartree","E","cycles","converged"])
                for i,(point,(e,ok,cycles)) in enumerate(zip(grid,values)):
                    if not ok:
                        meta['failures'].append([name,i])
                    writer.writerow([i,*point,f"{e:.14f}",f"{(e-e0)*KCAL:.10f}",cycles,ok])
            print(name, len(values), "E0",e0,flush=True)
    (args.out/"scans.json").write_text(json.dumps(meta,indent=2)+"\n")
    if meta["failures"]:
        raise RuntimeError("Unconverged entries recorded. Do not use as reference data.")


if __name__ == "__main__":
    main()
