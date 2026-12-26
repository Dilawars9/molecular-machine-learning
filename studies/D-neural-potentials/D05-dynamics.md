# D05 · Put a learned potential into motion

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.md) · [Part D](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/README.md)

Give a formaldehyde hydrogen a push along its bond. It travels outward, slows down, then transfers energy to the rest of the molecule. A small error in the restoring force changes the time of its return. Over repeated vibrations we can end up at the wrong turning point while reporting excellent energy conservation.

We will run 80 fs of classical ground-state dynamics from one reproducible initial condition. We will implement velocity Verlet as three array operations, then pass the same force to the Atomic Simulation Environment (ASE) for an independent implementation check. A separate PySCF trajectory and fresh gradients on the learned path let us tell integration error from error in the potential.

## Reproduce the calculation

Select a CPU runtime and run the cells in order. This notebook is self-contained. Its loader verifies the SHA-256 digest of each input, using a local checkout when available and a pinned Git revision otherwise. Numerical results go to `runs/` in a checkout or to the current session directory in Colab. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [reference records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/forces) come from spherical RHF/6-31G* calculations with PySCF. The formaldehyde sample covers six vibrational modes in 16 batches with opposite displacements kept together. Batches 0–11 train, 12–13 validate and 14–15 test. This chapter loads the archived D03 network and runs fresh PySCF calculations, including a 6 fs reference trajectory.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ipywidgets>=8", "torch>=2.5", "pyscf==2.12.1", "ase==3.27.0"])
    from google.colab import output
    output.enable_custom_widget_manager()

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display

from pyscf import lib
if lib.num_threads() != 1:
    lib.num_threads(1)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
teal, orange, ink = "#007970", "#cb531c", "#243b61"
plt.rcParams.update({"figure.dpi":110, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "axes.labelcolor":"#20364b", "font.size":10})
rev = "8f6a46e8fda453a855ad449e42faafb469c4b990"
url = "https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
root = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p/"tools/replay.py").is_file() and (p/"data/forces").is_dir()), None)
OUT = root/"runs" if root else Path.cwd()
OUT.mkdir(exist_ok=True)

def load_npz(name, checksum):
    if root:
        payload = (root/name).read_bytes()
    else:
        with urlopen(url+rev+"/"+name, timeout=120) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError("Unexpected file contents for "+name)
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        return dict(data)

z = load_npz("data/forces/formaldehyde.npz", "a14e640c214369ef37dd804794ce8ebcd3378d24a0a36798a001796ef6bcf680")
KCAL, BOHR = 627.509474, 0.52917721092
R = z["R"]                                  # Å, atom order C O H H
E = (z["Eh"] - z["E0"]) * KCAL              # kcal/mol
F = -z["G"] * (KCAL / BOHR)                 # kcal/mol/Å
train, valid, test = (z["split"] == s for s in ("train", "valid", "test"))
assert R.shape == F.shape == (512,4,3) and E.shape == (512,)
assert [int(mask.sum()) for mask in (train, valid, test)] == [384,64,64]
print("NumPy", np.__version__, "PyTorch", torch.__version__, "CPU", torch.get_default_dtype())
print("Independent batches by split", [len(np.unique(z["batch"][s])) for s in (train,valid,test)])
```

```text
NumPy 2.4.3 PyTorch 2.9.1 CPU torch.float64
Independent batches by split [12, 2, 2]
```

## 1 · Freeze the function before the first step

Use the joint energy and force model from [D03](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md). Keep the fit fixed throughout propagation. With changing weights the energy can change even at fixed nuclei. In that case the usual energy-conservation argument would acquire an explicit time derivative.

The model builds six internal coordinates from the three carbon-centered bond lengths, two angle cosines and the signed volume spanned by three unit bond vectors. It subtracts the equilibrium features and scales the differences to give a vector $x$. The local energy has the form

$$
U(q)=\frac14\sum_{g}\left\Vert
W_2\big[\tanh(W_1g(x)+b_1)-\tanh(b_1)\big]
\right\Vert _2^2 .
$$

The four transformations $g$ cover swapping hydrogen labels and reversing the signed volume, separately and together. The sum of squares makes the energy nonnegative. At the symmetric reference geometry all centered inputs are zero. Both the energy and its first derivative then vanish. This does **not** fix the curvatures, which depend on learned weights.

Here `potential` accepts a batch of Cartesian geometries in Å. It returns one relative energy in kcal/mol for each geometry. The atom order is C, O, H₁, H₂, with array indices 0 through 3. The reference zero is the optimized RHF/6-31G* structure. A constant energy offset has no effect on the motion.

```python
def internal(x):
    # Unit vectors from C to O, Ha, Hb.
    v = x[:, 1:] - x[:, :1]
    r = torch.linalg.vector_norm(v, dim=2)
    a, b, c = (v / r[:, :, None]).unbind(dim=1)
    ab, ac = (a*b).sum(1), (a*c).sum(1)
    volume = (a*torch.linalg.cross(b, c)).sum(1)
    return torch.column_stack((r, ab, ac, volume))

class LocalWell(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.register_buffer("origin", internal(reference[None]))
        self.register_buffer("scale", reference.new_tensor([.1, .1, .1, .2, .2, .3]))
        self.hidden = nn.Linear(6, 24)
        self.readout = nn.Linear(24, 8, bias=False)

    def forward(self, x):
        s = (internal(x) - self.origin) / self.scale
        reflected = s * s.new_tensor([1., 1., 1., 1., 1., -1.])
        swapped = [0, 2, 1, 4, 3, 5]
        orbit = torch.stack((s, reflected, s[:, swapped], reflected[:, swapped]))
        h = torch.tanh(self.hidden(orbit)) - torch.tanh(self.hidden.bias)
        return self.readout(h).square().sum(-1).mean(0)

frozen = load_npz("runs/D03-well.npz", "5c48aecf59defd5b0e1b8d67cbe4ea86309bc540642c21e3fbc0e224a8aa6e7a")
potential = LocalWell(torch.tensor(z["R0"]))
potential.load_state_dict({k:torch.tensor(v) for k,v in frozen.items()})
potential.eval().requires_grad_(False)
print("Fixed parameters", sum(p.numel() for p in potential.parameters()))
```

```text
Fixed parameters 360
```

### One energy and twelve derivatives

Choose the initial coordinates $q_0$ by lifting H₁ by 0.04 Å along the normal to the C–O–H₁ plane. The small distortion lets the molecule leave the plane even with a perfectly reflection-symmetric potential. The other coordinates can respond freely. An exactly planar launch with in-plane velocities would hide out-of-plane errors by symmetry.

Write $U(q)$ for the learned energy. As in [D02](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md), $F_{i\alpha}=-\partial U/\partial q_{i\alpha}$ with $i$ an atom and $\alpha$ a Cartesian component. Add a singleton batch dimension, extract a scalar, then request gradients with respect to the four-by-three coordinate array. We keep no computation graph between time steps. The integrator needs derivatives **at** the current point, without differentiating the whole trajectory.

```python
def unit(x):
    return x / np.linalg.norm(x)

q0 = z["R0"].copy()
normal = unit(np.cross(q0[1]-q0[0], q0[2]-q0[0]))
q0[2] += 0.04 * normal

def learned(q):
    x = torch.tensor(q, dtype=torch.float64, requires_grad=True)
    u = potential(x[None])[0]
    grad, = torch.autograd.grad(u, x)
    return u.item(), -grad.detach().numpy()

u0, f0 = learned(q0)
axis = unit(q0[2]-q0[0])
delta = np.zeros_like(q0)
delta[2] = 1e-5 * axis
fd = -(learned(q0+delta)[0]-learned(q0-delta)[0]) / 2e-5
print("Initial energy (kcal/mol)", round(u0, 6))
print("H₁ outward force, autograd and difference (kcal/mol/Å)",
      round(f0[2] @ axis, 6), round(fd, 6))
np.testing.assert_allclose(f0[2] @ axis, fd, atol=2e-5, rtol=0)
```

```text
Initial energy (kcal/mol) 0.043346
H₁ outward force, autograd and difference (kcal/mol/Å) -0.576847 -0.576847
```

The finite difference displaces only H₁ along the original bond axis. A positive force component there favors extension with carbon fixed. Here the force is already slightly inward, about −0.577 kcal/mol/Å, and opposes the outward kick we are about to apply. This comparison tests the derivative of our implementation against **its own** energies. We will check the derivative against quantum mechanics later.

## 2 · Make the units close

Use coordinates in Å, time in fs, masses in unified atomic mass units (u), energies in kcal/mol and forces in kcal/mol/Å. The numerical values of acceleration and kinetic energy then obey

$$
a_i = c\ F_i/m_i,\qquad
K(v)=\frac{1}{2c}\sum_i m_i\ v_i\cdot v_i .
$$

To derive $c$, one force unit gives $4184/(N_A\ 10^{-10})$ newtons per molecule, where $N_A$ is the Avogadro constant. Divide by the mass $m_u$ of one u in kg. Finally multiply by $10^{-30}/10^{-10}$ to express acceleration in Å/fs². This gives

$$
c=\frac{4184\ 10^{-10}}{N_A\ m_u}\simeq 4.184\times10^{-4}.
$$

The reciprocal factor in $K$ is essential. Substitute Newton's equation into the time derivative of the total energy $H=K+U$.

$$
\frac{dH}{dt}=\sum_i v_i\cdot
\left(\frac{m_i a_i}{c}+\nabla_i U\right)=0.
$$

We can reproduce $c$ using [ASE's unit definitions](https://docs.ase-lib.org/ase/units.html). Let $b$ be the eV per molecule in 1 kcal/mol and $s$ the number of ASE time units per femtosecond. ASE uses Å, u and eV, so converting the force and both time factors gives $c=bs^2$. Use the library constants for consistency to the last significant digits.

```python
from ase import units
b = units.kcal / units.mol
s = units.fs
c = b * s**2
np.testing.assert_allclose(c, 4.184e-4, rtol=1e-7, atol=0)
m = z["mass"].reshape(4, 1)
print("Masses (u)", m.ravel())
print("eV per kcal/mol, ASE time units per fs, acceleration factor", b, s, c)

def kinetic(v):
    return (m * v**2).sum(axis=(-2,-1)) / (2*c)
```

```text
Masses (u) [12.011 15.999  1.008  1.008]
eV per kcal/mol, ASE time units per fs, acceleration factor 0.04336410390059322 0.09822694788464063 0.000418400000107631
```

### Start with a known amount of kinetic energy

Transfer a numerical momentum $p\ e$ to H₁ and $-p\ e$ to C, where $e$ points from C to H₁. The net momentum is zero. The net angular momentum is $(q_{\mathrm H_1}-q_{\mathrm C})\times p\ e=0$ because the two vectors are parallel. These equal and opposite kicks excite internal motion. The velocity changes differ because the masses differ.

$$
K_0=\frac{p^2}{2c}
\left(\frac{1}{m_{\mathrm C}}+\frac{1}{m_{\mathrm H_1}}\right),
\qquad
p=\sqrt{2c\ \mu K_0},\qquad
\mu=\frac{m_{\mathrm C}m_{\mathrm H_1}}{m_{\mathrm C}+m_{\mathrm H_1}}.
$$

We choose $K_0=1.5$ kcal/mol. This is a directed excitation in an isolated molecule. It has no assigned temperature. A local bond impulse generally projects onto several normal modes.

```python
mu = 1 / (1/m[0,0] + 1/m[2,0])
p = np.sqrt(2*c*mu*1.5)
v0 = np.zeros_like(q0)
v0[2] = p * axis / m[2]
v0[0] = -p * axis / m[0]
np.testing.assert_allclose(kinetic(v0), 1.5, atol=1e-12, rtol=0)
np.testing.assert_allclose((m*v0).sum(axis=0), 0, atol=1e-12)
np.testing.assert_allclose(np.cross(q0,m*v0).sum(axis=0), 0, atol=1e-12)
print("Initial velocities (Å/fs)\n", v0.round(6))
print("Initial C–H₁ extension speed (Å/fs)", round((v0[2]-v0[0]) @ axis, 6))
```

```text
Initial velocities (Å/fs)
 [[ 0.001512 -0.002407 -0.000104]
 [ 0.        0.        0.      ]
 [-0.01802   0.028681  0.001241]
 [ 0.        0.        0.      ]]
Initial C–H₁ extension speed (Å/fs) 0.036739
```

## 3 · Build one time step from two simple flows

The positions obey $\dot q=v$ and the velocities obey $\dot v=a(q)$. Hold the positions fixed for a half step, then the acceleration is constant during this substep. Advance the positions at the resulting fixed velocity for a full step. Finish with the acceleration at the **new** positions. This symmetric composition is [velocity Verlet](https://doi.org/10.1063/1.442716).

$$
\begin{aligned}
v_{n+1/2} &= v_n+\tfrac12 h\ a(q_n),\\
q_{n+1} &= q_n+h\ v_{n+1/2},\\
v_{n+1} &= v_{n+1/2}+\tfrac12 h\ a(q_{n+1}).
\end{aligned}
$$

Eliminate the intermediate velocity to get $q_{n+1}=q_n+h v_n+h^2a(q_n)/2$, the Taylor expansion through second order. For the velocity, expand $a(q_{n+1})=a(q_n)+h\ \dot a(q_n)+O(h^2)$, where $\dot a=(\partial a/\partial q)v$. Averaging the old and new accelerations reproduces the Taylor series for velocity through second order as well. With smooth forces, a local error of order $h^3$ accumulates to order $h^2$ over a fixed interval as $h$ tends to zero.

Only the first frame needs a separate force call. Store its force, then reuse the result of the second kick as the input to the next first kick. Every stored velocity is at a whole step, synchronized with the position used to compute the potential energy.

```python
def verlet(surface, start, velocity, dt, steps):
    """One row per whole step, including the starting state."""
    q = np.empty((steps+1,4,3))
    v = np.empty_like(q)
    force = np.empty_like(q)
    u = np.empty(steps+1)
    q[0], v[0] = start, velocity
    u[0], force[0] = surface(q[0])
    for n in range(steps):
        half = v[n] + 0.5*dt*c*force[n]/m
        q[n+1] = q[n] + dt*half
        u[n+1], force[n+1] = surface(q[n+1])
        v[n+1] = half + 0.5*dt*c*force[n+1]/m
        if not (np.isfinite(u[n+1]) and np.isfinite(v[n+1]).all()):
            raise ArithmeticError(f"Nonfinite state at step {n+1}")
    return dict(t=dt*np.arange(steps+1), q=q, v=v, F=force, U=u, H=u+kinetic(v))

h = 0.25
short = verlet(learned, q0, v0, h, 24)
half0 = v0 + 0.5*h*c*f0/m
print("H₁ acceleration at launch (Å/fs²)", (c*f0[2]/m[2]).round(7))
print("H₁ half-step velocity (Å/fs)", half0[2].round(7))
print("H₁ displacement (Å)", (short["q"][1,2]-q0[2]).round(7))
print("H₁ velocity after both kicks (Å/fs)", short["v"][1,2].round(7))
np.testing.assert_allclose(short["q"][1], q0+h*v0+0.5*h*h*c*f0/m, atol=1e-14, rtol=0)
```

```text
H₁ acceleration at launch (Å/fs²) [ 0.0001043 -0.0001783 -0.000903 ]
H₁ half-step velocity (Å/fs) [-0.0180067  0.0286582  0.0011284]
H₁ displacement (Å) [-0.0045017  0.0071646  0.0002821]
H₁ velocity after both kicks (Å/fs) [-0.017803   0.0283209  0.0010032]
```

## 4 · Separate the propagator from the potential

A swapped force sign, a missing mass or a factor of $s$ can still produce smooth-looking coordinates over a few frames. Compare every stored position **and** velocity against [ASE's implementation](https://docs.ase-lib.org/_modules/ase/md/verlet.html). ASE advances momenta. The adapter supplies eV and eV/Å. A time step of $h$ fs becomes $hs$ in ASE and a velocity $v$ in Å/fs becomes $v/s$ in Å per ASE time unit. Explicitly set our masses to keep the two problems identical.

The tolerance here is $10^{-10}$ in Å and Å/fs over 24 steps. It tests agreement of two double-precision implementations for the same force, independently of chemical accuracy.

```python
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.md.verlet import VelocityVerlet

class LearnedCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        u, f = learned(self.atoms.get_positions())
        self.results = {"energy": b*u, "forces": b*f}

atoms = Atoms("COHH", positions=q0, masses=m.ravel(), calculator=LearnedCalculator())
atoms.set_velocities(v0/s)
ase_q, ase_v = [], []

def record_step():
    ase_q.append(atoms.get_positions())
    ase_v.append(atoms.get_velocities()*s)

with VelocityVerlet(atoms, timestep=h*s) as dynamics:
    dynamics.attach(record_step, interval=1)
    dynamics.run(24)

for name, check in [("q", ase_q), ("v", ase_v)]:
    print(name, "largest difference", np.max(np.abs(short[name]-check)))
    np.testing.assert_allclose(short[name], check, rtol=0, atol=1e-10)

reverse = verlet(learned, short["q"][-1], -short["v"][-1], h, 24)
np.testing.assert_allclose(reverse["q"], short["q"][::-1], rtol=0, atol=1e-10)
np.testing.assert_allclose(reverse["v"], -short["v"][::-1], rtol=0, atol=1e-10)
```

```text
q largest difference 3.469446951953614e-18
v largest difference 2.7755575615628914e-17
```

Reversing the velocities exchanges the roles of the two kicks. The drift retraces the previous displacement. This is a check on time reversibility over a short interval. A reversible integrator can still accumulate substantial phase error.

## 5 · Choose a time step by following a vibration

For a harmonic displacement $x$ with acceleration $-\omega^2 x$, eliminating velocities between successive steps gives

$$
x_{n+1}-2x_n+x_{n-1}=-(h\omega)^2x_n.
$$

Try $x_n=\exp(i n\theta)$. Then $2\cos\theta=2-(h\omega)^2$, so $h\omega\lt 2$ is the oscillatory stability condition for a positive frequency. Even inside this boundary the numerical frequency differs from the physical one.

$$
\omega_{\rm num}=\frac{2}{h}\arcsin\left(\frac{h\omega}{2}\right)
=\omega+\frac{h^2\omega^3}{24}+O(h^4).
$$

Thus the discretization alone can make a fast vibration run ahead. Estimate the scale using the highest RHF harmonic wavenumber $\tilde\nu$ in the data. The speed of light in cm/fs converts $\tilde\nu$ to cycles per fs. Multiply by $2\pi$ to obtain radians per fs. The learned surface can have different local curvatures, especially away from the minimum. This harmonic bound is an initial diagnostic.

```python
omega = 2*np.pi*2.99792458e-5*np.max(z["freq"])
print("Fastest RHF period (fs)", round(2*np.pi/omega, 4))
print("Harmonic stability boundary (fs)", round(2/omega, 4))
stepsizes = (0.5, 0.25, 0.125)
duration = 80.
for dt in stepsizes:
    shift = 2*np.arcsin(dt*omega/2)/dt - omega
    print(dt, "fs, harmonic phase advance in 80 fs (radians)", round(shift*duration, 5))
```

```text
Fastest RHF period (fs) 10.3279
Harmonic stability boundary (fs) 3.2875
0.5 fs, harmonic phase advance in 80 fs (radians) 0.18962
0.25 fs, harmonic phase advance in 80 fs (radians) 0.04703
0.125 fs, harmonic phase advance in 80 fs (radians) 0.01173
```

### Two conservative surfaces

Use a deliberate control. Multiply the learned energy and its force by 0.64. This mimics an energy-scale mistake made consistently in both quantities. Around the same minimum, each positive harmonic frequency becomes $\sqrt{0.64}=0.8$ times the original. A numerical method can conserve energy beautifully on this softer surface.

Start every path with the same positions and velocities. The initial **potential** energies may differ. Measure each path's energy deviation from its own initial total energy, $\Delta H_n=H_n-H_0$. Report the maximum absolute excursion and the fitted slope

$$
d=\frac{\sum_n(t_n-\bar t)\ \Delta H_n}{\sum_n(t_n-\bar t)^2}.
$$

The slope is in kcal/mol/fs. A bounded oscillation can give a nonzero slope over a finite window. Inspect both the trace and the excursion before interpreting it as sustained drift. [Hairer, Lubich and Wanner](https://doi.org/10.1017/S0962492902000144) explain the nearby modified Hamiltonian that helps account for this method's energy behavior with smooth forces and small fixed steps.

```python
def soft(q):
    u, f = learned(q)
    return 0.64*u, 0.64*f

def bond(path, j=2):
    return np.linalg.norm(path["q"][:,j]-path["q"][:,0], axis=1)

def deviation(path):
    return path["H"] - path["H"][0]

paths, records = {}, []
for label, surface in [("Joint", learned), ("Soft", soft)]:
    for dt in stepsizes:
        path = verlet(surface, q0, v0, dt, round(duration/dt))
        paths[label,dt] = path
        t = path["t"]
        centered = t - t.mean()
        error = deviation(path)
        slope = (centered @ error) / (centered @ centered)
        total_p = (m*path["v"]).sum(axis=1)
        total_L = np.cross(path["q"], m*path["v"]).sum(axis=1)
        np.testing.assert_allclose(total_p, 0, atol=1e-10)
        np.testing.assert_allclose(total_L, 0, atol=1e-10)
        records.append([label,dt,np.max(abs(error)),slope,bond(path).min(),bond(path).max()])
summary = pd.DataFrame(records, columns=["surface","dt_fs","max_abs_dH_kcal_mol",
                                          "slope_kcal_mol_fs","CH_min_A","CH_max_A"])
print(summary.round(8).to_string(index=False))
summary.to_csv(OUT/"D05-steps.csv", index=False)
```

```text
surface  dt_fs  max_abs_dH_kcal_mol  slope_kcal_mol_fs  CH_min_A  CH_max_A
  Joint  0.500             0.037353      -5.480000e-06  1.033520  1.157129
  Joint  0.250             0.009139      -1.590000e-06  1.034057  1.156898
  Joint  0.125             0.002276      -4.200000e-07  1.034154  1.156768
   Soft  0.500             0.023998      -7.770000e-06  1.020583  1.174865
   Soft  0.250             0.005978      -2.190000e-06  1.020741  1.174418
   Soft  0.125             0.001490      -5.800000e-07  1.020831  1.174369
```

The joint model's largest excursion drops from 0.03735 to 0.00914 to 0.00228 kcal/mol. At every step size the softened model has a **smaller** excursion. The softer frequencies give more steps per period at the same time step. Choosing a potential by this score alone would reward the artificial softening.

The momentum checks use the whole molecule. For a translation-invariant energy the total force vanishes. For a rotation-invariant energy the total torque vanishes. A kick then preserves both momenta, and drifting along each atom's own velocity cannot change its angular momentum. Both surfaces inherit these symmetries.

### Compare the same physical times

Look at C–H₁ once every 0.5 fs for all three runs. Taking every second and fourth frame prevents the fine run from contributing more times. If $r_h(t)=r(t)+A(t)h^2+O(h^4)$ on this grid, then

$$
\frac{\lVert r_h-r_{h/2}\rVert_2}{\lVert r_{h/2}-r_{h/4}\rVert_2}
\simeq\frac{h^2-h^2/4}{h^2/4-h^2/16}=4.
$$

This needs a smooth solution, sufficiently small steps and a nonzero leading term. We are testing convergence toward the motion **on each model**. No reference trajectory enters this ratio.

```python
rows = []
for label in ("Joint","Soft"):
    a1, a2, a3 = [bond(paths[label,dt])[::stride]
                  for dt,stride in zip(stepsizes, (1,2,4))]
    ratio = np.linalg.norm(a1-a2) / np.linalg.norm(a2-a3)
    print(label, "matched-time error ratio", round(ratio, 4))
    for dt in stepsizes:
        path = paths[label,dt]
        rows.append(pd.DataFrame(dict(surface=label, dt_fs=dt, t_fs=path["t"],
            CH1_A=bond(path), CH2_A=bond(path,3), CO_A=bond(path,1),
            U_kcal_mol=path["U"], K_kcal_mol=kinetic(path["v"]),
            dH_kcal_mol=deviation(path))))
pd.concat(rows,ignore_index=True).to_csv(OUT/"D05-motion.csv",index=False)
```

```text
Joint matched-time error ratio 4.0578
Soft matched-time error ratio 4.0404
```

Both ratios are close to four, about 4.06 for the joint model and 4.04 for the softened model. The leading step-size error behaves as expected even when the forces are deliberately distorted.

## 6 · Explore motion, energy and occupancy together

The time trace shows *when* the hydrogen returns. A length distribution summarizes *where* it spends time. For equal spacing, the empirical cumulative distribution

$$
\widehat P(r\le x)=\frac1N\sum_{n=0}^{N-1}\mathbf{1}[r(t_n)\le x]
$$

is a left-endpoint estimate of the fraction of time below $x$. Exclude the final frame from that estimate because no interval follows it. A step along the vertical axis represents one interval. These observations are strongly correlated, and the 80 fs window comes from one directed launch. It cannot estimate an equilibrium bond distribution.

Change the bond, step and time in Colab. The circles follow the fitted model, and the crosses follow the deliberately softer surface. The bottom right panel shows a C-centered projection onto the original molecular plane. The distance traces use all three dimensions. Moving the time cursor reads precomputed arrays, so exploration never reruns an electronic calculation.

```python
ex = unit(q0[1]-q0[0])
plane = np.column_stack((ex, np.cross(normal, ex)))

def explore(dt=0.25, pair=2, time=40.):
    fig, axs = plt.subplots(2,2,figsize=(11.3,6.7),layout="constrained")
    trace, drift, dist, geom = axs.ravel()
    key = {1:"C–O", 2:"C–H₁", 3:"C–H₂"}[pair]
    n = round(time/dt)
    for label, color, marker in [("Joint",teal,"o"),("Soft",orange,"x")]:
        pth = paths[label,dt]
        t = pth["t"]
        r = bond(pth,pair)
        for ax, values in [(trace,r),(drift,deviation(pth))]:
            ax.plot(t,values,color=color,lw=1.4,label=label)
            ax.scatter(time,values[n],color=color,marker=marker,s=48,zorder=4)
        sample = np.sort(r[:-1])
        dist.step(np.r_[sample[0],sample], np.arange(len(sample)+1)/len(sample),
                  where="post",color=color,lw=1.7,label=label)
        dist.axvline(r[n],color=color,ls=":",lw=1.3)
        xyz = pth["q"][n]
        xy = (xyz-xyz[0]) @ plane
        for j in (1,2,3):
            geom.plot(*xy[[0,j]].T,color=color,lw=2.8 if j==pair else 1,alpha=.65)
        geom.scatter(*xy.T,color=color,s=60,marker=marker,zorder=4)
        if label=="Joint":
            for point, atom in zip(xy, ("C","O","H₁","H₂")):
                geom.annotate(atom,point,xytext=(5,6),textcoords="offset points",color=ink)
    for ax in (trace,drift):
        ax.axvline(time,color=ink,alpha=.55,ls=":")
        ax.set(xlabel="Time (fs)",xlim=(0,duration))
    trace.set(ylabel=key+" (Å)",title=f"Bond motion   ·   step {dt:g} fs")
    dist.legend(frameon=True,framealpha=1,edgecolor='none',loc="upper left",fontsize=9)
    drift.set(ylabel="ΔH (kcal/mol)",title="Energy on each surface")
    dist.set(xlabel=key+" (Å)",ylabel="Fraction at or below",title="Time spent at each length")
    geom.set(aspect="equal",xlim=(-.95,1.65),ylim=(-1.3,1.3),
             xlabel="Along initial C–O (Å)",ylabel="In plane (Å)",
             title=f"Projected geometry   ·   {time:g} fs")
    plt.show()

explore()
```

![D05-dynamics · result 1](figures/D05-dynamics-1.png)

```python
viewer = widgets.interactive(explore,
    dt=widgets.Dropdown(options=stepsizes,value=.25,description="Step (fs)"),
    pair=widgets.Dropdown(options={"C–H₁":2,"C–H₂":3,"C–O":1},description="Bond"),
    time=widgets.FloatSlider(min=0,max=duration,step=.5,value=40,
                             description="Time (fs)",continuous_update=False))
display(viewer)
```

At 40 fs with the 0.25 fs step, the excited C–H₁ is compressed to 1.0375 Å on the joint surface while the soft model puts it at 1.1094 Å. Halving the step again gives 1.0373 and 1.1087 Å. The discrepancy between these two surfaces survives refinement of the integrator. In the cumulative plot, the softer potential also gives a wider range of lengths. In the harmonic limit the turning displacement at a fixed kinetic launch from the minimum scales as the inverse square root of the spring constant. The predicted amplitude factor of 1.25 helps explain that widening even though the molecule has multiple coupled modes.

## 7 · Ask the electronic structure calculation about the sampled path

There are two useful experiments. First hold a geometry fixed and compare forces. Then allow each force field to generate its own geometry from the same launch. Only the first experiment isolates an instantaneous model error. The second lets the error feed back into the model's next input.

For the first experiment choose the joint trajectory at 0.25 fs and check times 0, 10, …, 80 fs. These samples are specified independently of force errors. Here 10 fs is close to the fastest harmonic period, so a regular grid risks sampling the same phase again and again. We will also inspect the first six femtoseconds much more densely in the second experiment. The two diagnostics are exploratory. Neither gives an uncertainty bound for unvisited configurations.

At each selected point recompute a closed-shell singlet RHF/6-31G* energy and [PySCF's analytical nuclear gradient](https://pyscf.org/_modules/pyscf/grad/rhf.html), including the nuclear repulsion. Subtract the same optimized absolute energy before converting Hartree to kcal/mol. The gradient in Hartree/bohr needs a minus sign, an energy conversion and division by the bohr length in Å.

```python
from pyscf import gto, scf, lib
if lib.num_threads() != 1:
    lib.num_threads(1)

def rhf(q):
    mol = gto.M(atom=list(zip("COHH",q)), basis="6-31g*", cart=False,
                unit="Angstrom", charge=0, spin=0, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.max_cycle = 1e-11, 100
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("RHF failed to converge")
    gradient = mf.nuc_grad_method().kernel()
    return (mf.e_tot-z["E0"].item())*KCAL, -gradient*KCAL/BOHR

traj = paths["Joint",h]
check = np.arange(0, len(traj["t"]), round(10/h))
reference = [rhf(traj["q"][k]) for k in check]
ref_u, ref_f = map(np.asarray, zip(*reference))
print("First geometry, RHF energy (kcal/mol)", round(ref_u[0], 6))
print("First geometry, RHF forces (kcal/mol/Å)\n", ref_f[0].round(5))
```

```text
First geometry, RHF energy (kcal/mol) 0.043619
First geometry, RHF forces (kcal/mol/Å)
 [[-0.211    0.40643  6.48959]
 [-0.02096  0.00856 -2.12939]
 [ 0.25183 -0.42849 -2.18937]
 [-0.01987  0.0135  -2.17083]]
```

### A conserved energy can belong to the wrong Hamiltonian

Let $H_{\rm ref}=K+U_{\rm ref}$ use the RHF energy and $H_m=K+U_m$ use the energy that generated the motion. Along a continuous trajectory generated by $F_m$,

$$
\frac{dH_{\rm ref}}{dt}=\sum_i v_i\cdot(F_{m,i}-F_{\rm ref,i}).
$$

Force errors projected along velocities do work. An error perpendicular to velocity can change the direction of motion while contributing zero instantaneous power. The energy trace alone cannot reveal that error. At discrete times on the **same path**, subtraction gives the exact identity

$$
\Delta H_{\rm ref}=\Delta H_m-
\left[(U_m-U_{\rm ref})(q_t)-(U_m-U_{\rm ref})(q_0)\right].
$$

This separates integration error on the model from the change in its energy error along the path. The kinetic energy cancels between the two Hamiltonians, as does any constant shift. Compute the Cartesian force discrepancy as $\sqrt{\sum_{i,\alpha}(F_{m,i\alpha}-F_{\rm ref,i\alpha})^2/12}$. It is the root mean square of 12 components in one frame. A per-atom RMS **vector norm** would be larger by $\sqrt{3}$.

```python
um = traj["U"][check]
fm = traj["F"][check]
vm = traj["v"][check]
err_u = um-ref_u
err_f = fm-ref_f
def component_rms(f):
    return np.sqrt(np.mean(f**2,axis=(-2,-1)))

Hstar = kinetic(vm)+ref_u
ref_delta = Hstar-Hstar[0]
ml_delta = deviation(traj)[check]
np.testing.assert_allclose(ref_delta,ml_delta-(err_u-err_u[0]),atol=1e-12,rtol=0)

audit = pd.DataFrame(dict(t_fs=traj["t"][check], U_RHF=ref_u, U_joint=um,
    dH_RHF=ref_delta, dH_joint=ml_delta, F_rms_joint=component_rms(err_f),
    F_rms_soft=component_rms(.64*fm-ref_f),
    power_error=(vm*err_f).sum(axis=(1,2))))
print(audit.round(6).to_string(index=False))
for key, values in [("R",traj["q"][check]), ("v",vm), ("F_RHF",ref_f), ("F_joint",fm)]:
    for i,atom in enumerate(("C","O","H1","H2")):
        for j,coord in enumerate("xyz"):
            audit[f"{key}_{atom}_{coord}"] = values[:,i,j]
audit.to_csv(OUT/"D05-audit.csv",index=False)
```

```text
 t_fs    U_RHF  U_joint   dH_RHF  dH_joint  F_rms_joint  F_rms_soft  power_error
  0.0 0.043619 0.043346 0.000000  0.000000     0.013941    0.790708    -0.000003
 10.0 0.166663 0.165902 0.000643  0.000154     0.031780    2.268759    -0.001746
 20.0 0.518185 0.516911 0.003093  0.002091     0.019517    4.349849    -0.000677
 30.0 0.981055 0.980068 0.005911  0.005197     0.031502    6.271738     0.001153
 40.0 1.340541 1.340187 0.007878  0.007797     0.061759    7.411747     0.000755
 50.0 1.407425 1.406784 0.008693  0.008325     0.067781    7.738268    -0.001605
 60.0 1.161122 1.158964 0.008493  0.006609     0.058932    7.161741    -0.002905
 70.0 0.787500 0.783875 0.007437  0.004086     0.073980    5.952241    -0.001243
 80.0 0.518092 0.514136 0.006069  0.002386     0.094157    4.764644     0.001419
```

The `F_rms_soft` column evaluates the deliberately scaled force at **the very same joint-model positions**. The energy columns use kcal/mol, force columns kcal/mol/Å, and power kcal/mol/fs. The saved file includes coordinates in Å, velocities in Å/fs and both full force arrays. Nine snapshots are too sparse to integrate the rapidly changing power reliably. We use the energy identity above instead.

At 80 fs the model has accumulated only +0.00239 kcal/mol in its own total energy. Its energy error relative to RHF has changed from −0.00027 to −0.00396 kcal/mol. Subtracting that change gives +0.00607 kcal/mol on the reference Hamiltonian, with rounding. The component force discrepancy there is about 0.094 kcal/mol/Å for the joint fit and 4.76 kcal/mol/Å for the soft control. Both forces were obtained from smooth scalar energies.

## 8 · Let the reference move

Run a short Born–Oppenheimer trajectory using a fresh self-consistent electronic calculation at each step. The initial positions, velocities, masses and time step are identical to those used for the two model paths. This costs 25 RHF gradient calculations for 24 steps, including a repeat of the launch for a consistency check. We follow a single electronic state with classical nuclei. The procedure includes neither zero-point sampling nor surface hops.

For the first displacement, the common initial velocity cancels exactly.

$$
q_{1,m}-q_{1,\rm ref}=\frac{h^2 c}{2m}(F_m(q_0)-F_{\rm ref}(q_0)).
$$

The division by mass is atom by atom. A force error on a hydrogen can move it much further than the same error on oxygen. After one step the two forces are evaluated at different points, and the error becomes history dependent. The short RHF path is a finite-step reference using the same integrator. It still carries both electronic-method and discretization error.

```python
direct = verlet(rhf,q0,v0,h,24)
np.testing.assert_allclose(direct["F"][0],ref_f[0],atol=1e-6,rtol=0)
np.testing.assert_allclose(short["q"][1]-direct["q"][1],
                           0.5*h*h*c*(f0-direct["F"][0])/m,atol=1e-13,rtol=0)
branch = pd.DataFrame(dict(t_fs=direct["t"], CH1_RHF_A=bond(direct),
                            CO_RHF_A=bond(direct,1), dH_RHF=deviation(direct)))
for label in ("Joint","Soft"):
    path = paths[label,h]
    count = len(branch)
    branch[label+"_CH1_A"] = bond(path)[:count]
    branch[label+"_CO_A"] = bond(path,1)[:count]
    branch[label+"_rms_A"] = component_rms(path["q"][:count]-direct["q"])
branch.to_csv(OUT/"D05-direct.csv",index=False)
print("C–H₁ length and Cartesian component RMS position error (Å)")
print(branch[["t_fs","CH1_RHF_A","Joint_CH1_A","Soft_CH1_A","Joint_rms_A","Soft_rms_A"]]
      .iloc[::4].round(6).to_string(index=False))

fig, ax = plt.subplots(1,3,figsize=(12.5,3.75),layout="constrained")
ax[0].plot(audit.t_fs,audit.dH_RHF,"o-",color=ink,label="RHF")
ax[0].plot(audit.t_fs,audit.dH_joint,"s-",color=teal,label="Joint")
ax[0].set(xlabel="Time (fs)",ylabel="ΔH (kcal/mol)",title="Same positions and velocities")
ax[1].plot(audit.t_fs,audit.F_rms_joint,"o-",color=teal,label="Joint")
ax[1].plot(audit.t_fs,audit.F_rms_soft,"x-",color=orange,label="Soft")
ax[1].set(yscale="log",xlabel="Time (fs)",ylabel="Force RMS error (kcal/mol/Å)",title="Same positions")
ax[2].plot(branch.t_fs,branch.CH1_RHF_A,"o",ms=4,color=ink,label="RHF")
ax[2].plot(branch.t_fs,branch.Joint_CH1_A,color=teal,lw=2,label="Joint")
ax[2].plot(branch.t_fs,branch.Soft_CH1_A,color=orange,lw=2,label="Soft")
ax[2].set(xlabel="Time (fs)",ylabel="C–H₁ (Å)",title="Three propagated paths")
for a in ax:
    a.legend(frameon=False,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.19),ncol=3)
plt.show()
```

```text
C–H₁ length and Cartesian component RMS position error (Å)
 t_fs  CH1_RHF_A  Joint_CH1_A  Soft_CH1_A  Joint_rms_A  Soft_rms_A
  0.0   1.092278     1.092278    1.092278     0.000000    0.000000
  1.0   1.126951     1.126964    1.127697     0.000004    0.000210
  2.0   1.150463     1.150550    1.155827     0.000024    0.001455
  3.0   1.156407     1.156601    1.171824     0.000053    0.004153
  4.0   1.143306     1.143603    1.173240     0.000083    0.008046
  5.0   1.114527     1.114916    1.159878     0.000109    0.012182
  6.0   1.078384     1.078793    1.133767     0.000115    0.014892
```

![D05-dynamics · result 2](figures/D05-dynamics-2.png)

The middle panel uses a logarithmic axis to show both force discrepancies. The right panel resolves the first turnaround. On the sampled 0.25 fs grid, RHF and the joint fit reach their first maximum C–H₁ length at 2.75 fs. The soft control reaches its first maximum at 3.50 fs. By 6 fs the RHF bond length is 1.07838 Å, and the joint fit differs by about 0.00041 Å. The softer potential misses it by 0.05538 Å, even though it won the energy-conservation comparison.

The directly propagated RHF path itself has a maximum absolute total energy excursion of about 0.00784 kcal/mol over 6 fs. It would be inappropriate to interpret the difference of 0.00041 Å as an error relative to an exact continuous-time orbit. Halve the step in **both** calculations before drawing a conclusion at finer precision.

## 9 · Decide what the experiment supports

For this near-equilibrium launch the code agrees with ASE, shows second-order convergence on each surface and follows a short RHF segment closely with the joint model. Only the first six femtoseconds have a directly propagated RHF comparison. The other RHF calls check selected configurations visited by one model. An error that changes where the model goes may be missed entirely by revisiting only those configurations.

For a different molecule, reuse the integrator, the same-geometry force comparison and the direct trajectory comparison. Replace the masses, mapping, surface, reference method and initial-condition distribution. For example, ethanol needs independent launches in different torsional wells and tests near the barriers. The **residence time** in a well depends on motion over longer intervals and repeated crossings. One 80 fs bond trace and a good random-frame force score cannot establish it. [Fu et al.](https://arxiv.org/abs/2210.07237) compare force errors with stability and simulation observables across several molecular systems.

For photodynamics the next change is more fundamental. The force on a single smooth ground-state surface omits state identity, changes in electronic character and electronic transitions. Even a perfect replay of this calculation would leave all three untested. The checks on units, atom ordering, short propagations and independent initial conditions still apply when we turn to multiple electronic states.

[Previous · Molecular graphs](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.md) · [Part C · Newton-X trajectories](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/C-trajectory-analysis)
