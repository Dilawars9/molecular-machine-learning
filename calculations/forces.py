"""Generate the Part D energy/gradient records with PySCF. See data/forces/README.md."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import gto, scf, lib
from pyscf.hessian import thermo
from scipy.optimize import root

from molml.surfaces import ethanol

KCAL = 627.509474
BOHR = lib.param.BOHR
SEED = 20261226


def reference(x):
    symbols = {4: "COHH", 9: "CCOHHHHHH"}[len(x)]
    mol = gto.M(atom=list(zip(symbols, x)), unit="Angstrom", basis="6-31g*",
                charge=0, spin=0, cart=False, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.max_cycle = 1e-11, 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Unconverged RHF at {x!r}")
    return mf


def label(x):
    mf = reference(x)
    return mf.e_tot, mf.nuc_grad_method().kernel(), mf.cycles


def minimum():
    # Fix translation/rotation and exploit C2v symmetry. Check ALL components below.
    def coordinates(q):
        r, x, y = q
        return np.array([[0., 0., 0.], [r, 0., 0.], [x, y, 0.], [x, -y, 0.]])

    def residual(q):
        _, g, _ = label(coordinates(q))
        return np.array([g[1, 0], g[2, 0]+g[3, 0], g[2, 1]-g[3, 1]]) / BOHR

    sol = root(residual, [1.19, -.58, .93], tol=1e-9)
    if not sol.success and np.linalg.norm(sol.fun) > 1.e-7:
        raise RuntimeError(sol.message)
    x0 = coordinates(sol.x)
    mf = reference(x0)
    g0 = mf.nuc_grad_method().kernel()
    if abs(g0).max() > 1.e-7:
        raise ValueError("Residual gradient at minimum")
    mass = mf.mol.atom_mass_list(isotope_avg=True)
    hess = mf.Hessian().kernel()
    ha = thermo.harmonic_analysis(mf.mol, hess, mass=mass)
    k = ha["force_const_au"]
    if len(k) != 6 or min(k) <= 0:
        raise ValueError("The reference must be a vibrational minimum")
    modes = ha["norm_mode"] * np.sqrt(mass)[None, :, None]
    # Use a deterministic sign, including for symmetry-related equal components.
    for mode in modes:
        first = mode.flat[np.flatnonzero(abs(mode) > 1.e-5)[0]]
        mode *= np.sign(first)
    return dict(R0=x0, E0=mf.e_tot, G0=g0, mass=mass, modes=modes, k=k,
                freq=ha["freq_wavenumber"], hessian=hess)


def sample(m):
    """16 batches of 16 normal-coordinate draws with paired opposite displacements."""
    rngs = np.random.SeedSequence(SEED).spawn(16)
    a = np.stack([np.random.default_rng(s).normal(size=(16, 6)) for s in rngs])
    a = np.stack([a, -a], axis=2).reshape(512, 6)
    # Scale of 1 kcal/mol in k q^2. Normal coordinates in bohr sqrt(amu).
    q = a / np.sqrt(KCAL * m["k"])
    dx = np.einsum("nj,jac->nac", q, m["modes"]) * BOHR / np.sqrt(m["mass"])[None, :, None]
    batch = np.repeat(np.arange(16), 32)
    role = np.where(batch < 12, "train", np.where(batch < 14, "valid", "test"))
    return dict(R=m["R0"] + dx, q=q, batch=batch, split=role)


def collect(pool, positions):
    energy, gradients, cycles = map(np.array, zip(*pool.map(label, positions)))
    if not np.isfinite(energy).all() or not np.isfinite(gradients).all():
        raise ValueError("Nonfinite record")
    return dict(Eh=energy, G=gradients, cycles=cycles)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out", type=Path, default=Path("recomputed/forces"))
    cmd.add_argument("--workers", type=int, default=1)
    args = cmd.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m = minimum()
    print("Minimum", m["E0"], m["R0"], "cm^-1", m["freq"], flush=True)
    m.update(sample(m))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        m.update(collect(pool, m["R"]))
        step = 1.e-4
        offsets = step * np.eye(12).reshape(12, 1, 4, 3) * np.array([-1., 1.])[None, :, None, None]
        displaced = (m["R"][0] + offsets).reshape(24, 4, 3)
        fd = collect(pool, displaced)["Eh"].reshape(4, 3, 2)
        np.testing.assert_allclose((fd[..., 1]-fd[..., 0])*BOHR/(2*step), m["G"][0], atol=2.e-7)
        np.savez_compressed(args.out/"formaldehyde.npz", **m, step=step, fdEh=fd)
        print("Formaldehyde", len(m["Eh"]), "geometries and 24 FD probes", flush=True)
        phi = np.arange(-180, 180, 15)
        x = np.array([ethanol(p) for p in phi])
        np.savez_compressed(args.out/"ethanol.npz", phi=phi, R=x, **collect(pool, x))
        print("Ethanol", len(x), "geometries", flush=True)


if __name__ == "__main__":
    main()
