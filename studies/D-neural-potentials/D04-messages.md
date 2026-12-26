# D04 · Molecular graphs that can feel a bend

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.md) · [Part D](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/README.md)

Open the H–C–H angle of formaldehyde by a few degrees while holding all three bond lengths fixed. A quantum calculation gives a restoring torque. A graph network can give **exactly zero** torque, even after fitting every available force and even if we give it unlimited depth. The crucial detail is what each edge carries.

We will build two versions of a molecular graph from the same coordinates. The first sums scalar signals from neighbors. The second also keeps their directions long enough to form an angle. Both produce invariant energies and forces that rotate with the molecule. A fresh RHF bend scan will expose the difference between a correct symmetry and a useful representation. Then we will follow the same operations into the source code of MACE.

## Reproduce the calculation

Select a CPU runtime and run the cells in order. This notebook is self-contained. Its loader verifies the SHA-256 digest of each input, using a local checkout when available and a pinned Git revision otherwise. Numerical results go to `runs/` in a checkout or to the current session directory in Colab. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [reference records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/forces) come from spherical RHF/6-31G* calculations with PySCF. The formaldehyde sample covers six vibrational modes in 16 batches with opposite displacements kept together. Batches 0–11 train, 12–13 validate and 14–15 test. Five additional calculations on the bend run here with PySCF.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ipywidgets>=8", "torch>=2.5", "pyscf==2.12.1"])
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

## 1 · Make the edges explicit

A node is a nucleus with position $R_i$ and element $Z_i$. An edge $j\to i$ carries information from a sender $j$ to a receiver $i$. We store the displacement pointing from the receiver toward its neighbor,

$$
d_{ij}=R_j-R_i,\qquad
r_{ij}=\Vert d_{ij}\Vert,\qquad
u_{ij}=d_{ij}/r_{ij}.
$$

At radius $r_c$ the neighborhood consists of the other atoms closer than $r_c$. This is a geometric criterion. It can include an H···H pair or omit a stretched bond. It does not depend on a Lewis structure. Every pair inside the radius contributes two directed edges. The direction of $u$ reverses when the sender and receiver exchange roles.

Our 512 RHF/6-31G* geometries sample distortions along all six normal modes. The [sampling record](https://github.com/Dilawars9/molecular-machine-learning/blob/main/data/forces/README.md) keeps opposite displacements together. Twelve batches train the model, two choose regularization and two measure prediction error. We fit energies in kcal/mol relative to the optimized geometry and Cartesian forces in kcal/mol/Å.

In each distorted formaldehyde the four nuclei occur in C, O, H, H order. Encode each by a row of a three-column identity matrix, $T_{is}=\mathbf{1}[Z_i=s]$ with columns C, O, H. A row sum over those columns must be one. The two hydrogen rows are identical, even when their positions differ.

```python
dtype = torch.float64
species = torch.eye(3, dtype=dtype)[[0, 1, 2, 2]]
symbols = ["C", "O", "Hₐ", "Hᵦ"]
eq = torch.as_tensor(z["R0"], dtype=dtype)
short, wide = 1.65, 3.00        # Å

def geometry(x):
    d = x[None, :, :] - x[:, None, :]                 # receiver, sender, xyz
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    r = torch.sqrt((d*d).sum(-1) + eye)
    return r, d / r[..., None], 1 - eye

r0, u0, other = geometry(eq)
edge = (r0 < short) & other.bool()
print("Element channels\n", species.numpy().astype(int))
print("Neighbor distances in Å")
for i, j in edge.nonzero().tolist():
    print(f"{symbols[j]} → {symbols[i]}    {r0[i,j]:.5f}")
assert edge.sum() == 6 and torch.equal(edge, edge.T)
assert torch.allclose(u0, -u0.transpose(0, 1))
```

```text
Element channels
 [[1 0 0]
 [0 1 0]
 [0 0 1]
 [0 0 1]]
Neighbor distances in Å
O → C    1.18435
Hₐ → C    1.09154
Hᵦ → C    1.09154
C → O    1.18435
C → Hₐ    1.09154
C → Hᵦ    1.09154
```

The diagonal of `r` contains a dummy length of 1 Å. Masking its contribution **after** division by zero could leave an undefined derivative. Instead the code changes the radicand only on the diagonal and multiplies the self-message by zero. Distinct atoms cannot coincide in the geometries used here. For four atoms we can afford the dense matrix. A large simulation usually constructs a sparse neighbor list.

## 2 · Turn a distance into a message

Place several overlapping windows on the distance axis. A stretch moves the signal from one window to the next. Window $q$ is

$$
b_q(r)=\exp\left[-\frac{(r-\mu_q)^2}{2\sigma^2}\right] f_c(r).
$$

An abrupt switch at the cutoff would make the energy jump when a neighbor leaves. Let $t$ be zero up to $r_c-w$, increase linearly to one by $r_c$, then stay one. In the transition choose $f_c'(t)=-30t^2(1-t)^2$. The double roots make the first two derivatives match the constant pieces. Integrating with $f_c(0)=1$ gives $f_c=1-10t^3+15t^4-6t^5$. The code uses its factored form to avoid cancellation near one.

The first message multiplies each window by the sender's element indicator. Flatten $(s,q)$ into a single channel $a$. Its contribution and the receiver's aggregated signal are

$$
m_{ij,a}=T_{js} b_q(r_{ij}),\qquad
S_{ia}=\sum_{j\ne i}m_{ij,a}.
$$

A sum is insensitive to neighbor order and counts repeated neighbors. At carbon the H channel receives **two** terms and the O channel one. The construction follows the idea of geometric filters in [SchNet](https://papers.nips.cc/paper/2017/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html). We fix the filters to make each operation visible. The coefficients learned later act on their aggregated outputs.

```python
centers = torch.tensor([1.00, 1.15, 1.32, 1.83, 2.10, 2.35], dtype=dtype)
sigma, width = 0.16, 0.20     # Å

def windows(r, cutoff):
    t = ((r - cutoff + width)/width).clamp(0, 1)
    envelope = (1-t)**3 * (1 + 3*t + 6*t*t)
    gauss = torch.exp(-0.5*((r[..., None] - centers)/sigma)**2)
    return gauss * envelope[..., None]

def messages(x, types, cutoff):
    r, u, mask = geometry(x)
    b = windows(r, cutoff) * mask[..., None]          # i,j,q
    m = b[:, :, None, :] * types[None, :, :, None]   # i,j,s,q
    m = m.flatten(2)                                 # i,j,a
    S = m.sum(1)
    V = torch.einsum("ija,ijd->iad", m, u)
    return S, V

S0, V0 = messages(eq, species, short)
aH = 2*len(centers) + 1                              # H, μ = 1.15 Å
weights = windows(r0[0, 2:], short)[:, 1]
print("Scalar and vector shapes", tuple(S0.shape), tuple(V0.shape))
print("H → C weights", weights.numpy(), "sum", S0[0, aH].item())
torch.testing.assert_close(S0[0, aH], weights.sum())
torch.testing.assert_close(V0[0, aH], weights @ u0[0, 2:])
```

```text
Scalar and vector shapes (4, 18) (4, 18, 3)
H → C weights [0.93544011 0.93544011] sum 1.8708802257605233
```

## 3 · Keep a direction until after aggregation

The last contraction in `messages` multiplies each scalar message by its own unit vector *before* summing over $j$. Here and below a bold symbol represents a vector in ordinary space.

$$
\mathbf V_{ia}=\sum_{j\ne i}m_{ij,a}\mathbf u_{ij}.
$$

For any orthogonal transformation $Q$ and translation $t$, $\widetilde R_i=QR_i+t$ gives $\widetilde d_{ij}=Qd_{ij}$ and preserves its length. This makes $S$ invariant and $\mathbf V$ equivariant, meaning $\widetilde{\mathbf V_{ia}}=Q\mathbf V_{ia}$. The distinction is useful. A vector can hold directional information while changing its components with the axes.

An energy must be a scalar. The inner product of two aggregated vectors removes dependence on the axes but preserves angles between neighbors.

$$
\begin{aligned}
G_{iab}&=\mathbf V_{ia}\cdot\mathbf V_{ib}\\
&=\sum_{j,k\ne i}m_{ij,a}m_{ik,b}
\left(\mathbf u_{ij}\cdot\mathbf u_{ik}\right)\\
&=\sum_{j,k\ne i}m_{ij,a}m_{ik,b}\cos\theta_{jik}.
\end{aligned}
$$

When $j=k$ the cosine is one and only two atoms are involved. Distinct $j,k$ give three-body terms. Multiplying *after* summation captures all those pairs through a small matrix product. For the two hydrogen neighbors of carbon and one H channel with weights $p,q$, the diagonal feature reduces to

$$
\Vert\mathbf V\Vert^2=p^2+q^2+2pq\cos\theta,
\qquad S^2=(p+q)^2.
$$

At fixed C–H distances their derivatives with respect to the H–C–H angle in radians are $-2pq\sin\theta$ and zero. The same two radial weights lead to two different conclusions about whether bending can cost energy.

```python
cos_angle = u0[0, 2] @ u0[0, 3]
angle0 = torch.rad2deg(torch.acos(cos_angle.clamp(-1, 1))).item()
p, q = weights
formula = p*p + q*q + 2*p*q*cos_angle
torch.testing.assert_close(V0[0, aH].square().sum(), formula)
print(f"H–C–H = {angle0:.3f}°")
print(f"Scalar square = {S0[0, aH]**2:.6f}, vector square = {formula:.6f}")
print(f"Vector square derivative per radian = {-2*p*q*torch.sqrt(1-cos_angle**2):.6f}")
```

```text
H–C–H = 115.718°
Scalar square = 3.500193, vector square = 0.990645
Vector square derivative per radian = -1.576728
```

## 4 · Fit four potentials with a common readout

At each receiver keep the scalar channels and one symmetric matrix. Use $S_iS_i^\mathsf T$ for the scalar model and $V_iV_i^\mathsf T$ for the directional model, where each row of $V_i$ is a three-component vector. Call the concatenation of $S_i$ and the upper triangle of the matrix $h_i$. With 18 channels this gives $18+18(19)/2=189$ numbers. The upper triangle counts each cross term once.

Give C, O and H their own coefficient vectors. Both hydrogens must use the same one. Write the atomwise model in a way that exposes a linear fit,

$$
\begin{aligned}
\hat E(X)&=b+\sum_i\sum_s T_{is} w_s^\mathsf T h_i(X)\\
&=b+\sum_s w_s^\mathsf T\underbrace{\sum_i T_{is}h_i(X)}_{\phi_s(X)}
=b+w^\mathsf T\phi(X).
\end{aligned}
$$

The second equality interchanges two sums. We can precompute a single feature row of length 567 per structure. The offset $b$ is one constant for the fixed composition. Separate isolated-atom offsets cannot be inferred from distortions of a single stoichiometry. Even the atomwise terms above need not be physically unique.

We also vary the radius. The short graph resembles three spokes meeting at carbon. The wide graph includes distances between the ends of the spokes. A distance between two hydrogens already contains information about the bend by the cosine rule. The radius and type of message can compensate for each other. Inspect the training neighborhoods before fitting.

```python
upper = torch.triu_indices(len(S0[0]), len(S0[0]))

def features(x, types, cutoff, directional):
    S, V = messages(x, types, cutoff)
    channels = V if directional else S[..., None]
    gram = channels @ channels.transpose(-2, -1)
    h = torch.cat((S, gram[:, upper[0], upper[1]]), dim=1)
    return (types.T @ h).flatten()

X = torch.as_tensor(R, dtype=dtype)
for radius in (short, wide):
    rr = torch.vmap(lambda x: geometry(x)[0])(X[train])
    counts = ((rr < radius) & other.bool()).sum((1, 2)).numpy()
    print(radius, "Å, number of directed edges per training structure")
    print(pd.Series(counts).value_counts().sort_index().to_dict())
assert features(eq, species, short, True).shape == (567,)
```

```text
1.65 Å, number of directed edges per training structure
{6: 384}
3.0 Å, number of directed edges per training structure
{12: 384}
```

### Convert an energy fit into a force fit

For a flattened Cartesian index $c$ and feature $a$ define $D_{ca}=-\partial\phi_a/\partial X_c$. The predicted force component is then $D_c w$. The minus sign belongs in the design matrix because the labels `F` are forces. In this model differentiation commutes with the weighted sum and $w$ is the only trainable vector. We can compute all 12 coordinate derivatives once. A network with trainable filters would need to update its derivatives with every parameter step as in [D03](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md).

A typical entry of the derivative comes from

$$
\frac{\partial u_{ij}}{\partial R_j}=\frac{I-u_{ij}u_{ij}^\mathsf T}{r_{ij}},
\qquad
\frac{\partial (b_q u_{ij})}{\partial R_j}
=b_q' u_{ij}u_{ij}^\mathsf T
+\frac{b_q}{r_{ij}}(I-u_{ij}u_{ij}^\mathsf T).
$$

The first equation follows by differentiating $d/r$ and substituting $\nabla_d r=u$. The second splits a perturbation into a stretch parallel to the bond and a change of direction perpendicular to it. The derivative with respect to $R_i$ has the opposite sign. Removing the second term would lose the force from moving along an arc at fixed length.

A forward-mode derivative propagates a coordinate perturbation to all output channels at once. There are 12 input coordinates and 567 outputs. [`torch.func.jacfwd`](https://docs.pytorch.org/docs/stable/generated/torch.func.jacfwd.html) is convenient here. The resulting axes are feature, atom and Cartesian component. Move the feature axis last before flattening the two coordinate axes. We will independently check against the gradient of the final scalar.

```python
def design(cutoff, directional):
    def phi(x):
        return features(x, species, cutoff, directional)
    A = torch.vmap(phi)(X)
    J = torch.vmap(torch.func.jacfwd(phi), chunk_size=32)(X)
    D = -J.movedim(1, -1).reshape(len(X), 12, A.shape[1])
    return A.numpy(), D.numpy()

A_demo, D_demo = design(short, True)
print("Energy rows", A_demo.shape, "force rows", D_demo.shape)
delta = torch.zeros_like(X[0])
delta[2, 1] = 1e-5
left, right = [features(X[0] + s*delta, species, short, True) for s in (-1, 1)]
np.testing.assert_allclose((left-right).numpy()/2e-5, D_demo[0, 7], atol=1e-6)
del A_demo, D_demo
```

```text
Energy rows (512, 567) force rows (512, 12, 567)
```

### Choose weights before looking at the test observations

Let $n$ be the number of training structures. We use a length $\ell=0.1$ Å so both pieces of the objective carry energy squared. A force residual of 10 kcal/mol/Å in every component contributes as much as a 1 kcal/mol energy residual for that structure. This length is a modeling choice.

$$
L=\sum_{n'=1}^{n}
\left[(b+\phi_{n'}^\mathsf T w-E_{n'})^2
+\frac{\ell^2}{12}\Vert D_{n'}w-F_{n'}\Vert^2\right]
+\lambda\Vert w\Vert^2 .
$$

The derivative with respect to $b$ sets the mean energy residual to zero, so $b=\bar E-\bar\phi^\mathsf T w$. The bars use training rows only. Stack the centered energy rows above the force rows scaled by $\ell/\sqrt{12}$ and stack the corresponding targets in the same order. No force centering is needed since the offset has zero derivative. If the resulting design is $A=U \mathrm{diag}(s) V^\mathsf T$, stationarity gives $(A^\mathsf T A+\lambda I)w=A^\mathsf T y$ and therefore

$$
w=V \mathrm{diag}\left(\frac{s_k}{s_k^2+\lambda}\right) U^\mathsf T y .
$$

Features are dimensionless and the weighted force rows are dimensionless too. This fixes the meaning of the penalty. In particular the data terms here are sums, so changing the sample count can change the useful range of $\lambda$. Many columns are identically zero because some neighbor combinations never occur. Positive regularization gives a unique readout even in this situation. Select the penalty independently for each architecture by minimizing the same energy-plus-force error per validation structure, with no penalty in the validation score.

```python
ell = 0.10
Y = F.reshape(len(F), 12)
scale = ell/np.sqrt(12)
penalties = 10.**np.arange(-10, 1, 2)

def solve(A, D):
    mean_a, mean_e = A[train].mean(0), E[train].mean()
    matrix = np.vstack((A[train]-mean_a, scale*D[train].reshape(-1, A.shape[1])))
    target = np.r_[E[train]-mean_e, scale*Y[train].ravel()]
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    W = Vt.T @ (((U.T @ target)*s)[:, None]/(s[:, None]**2 + penalties))
    bias = mean_e - mean_a @ W
    de = A[valid] @ W + bias - E[valid, None]
    df = D[valid] @ W - Y[valid, :, None]
    score = np.sqrt((de**2).mean(0) + ell**2*(df**2).mean((0, 1)))
    k = int(score.argmin())
    return bias[k], W[:, k], penalties[k], score

models, selections = {}, []
for radius, size in [(short, "short"), (wide, "wide")]:
    for directional, kind in [(False, "scalar"), (True, "vector")]:
        label = f"{size} {kind}"
        A, D = design(radius, directional)
        b, w, penalty, scores = solve(A, D)
        models[label] = (radius, directional, float(b), torch.from_numpy(w.copy()))
        for lam, value in zip(penalties, scores):
            selections.append(dict(model=label, penalty=lam, score=value, chosen=lam==penalty))
selection = pd.DataFrame(selections)
print(selection.pivot(index="penalty", columns="model", values="score").round(5).to_string())
selection.to_csv(OUT/"D04-validation.csv", index=False)
del A, D
```

```text
model         short scalar  short vector  wide scalar  wide vector
penalty
1.000000e-10       1.56445       0.74745      0.03135      0.01403
1.000000e-08       1.56562       0.74978      0.03327      0.01485
1.000000e-06       1.56647       0.75152      0.03417      0.01754
1.000000e-04       1.56549       0.75219      0.03632      0.02957
1.000000e-02       1.56079       0.77521      0.10062      0.09076
1.000000e+00       1.58326       1.33842      0.64966      0.64907
```

The short scalar model selects a penalty of 0.01. Each of the other three selects the smallest penalty in the grid. This identifies winners among the declared choices. It does not locate a continuous optimum. Keep all four models and the grid fixed through the remaining experiments.

## 5 · Bend the molecule on a path the fitting code never sees

At the optimized structure the C→O axis points along positive $x$. Let $\rho$ be the equilibrium C–H distance. Place the two hydrogens relative to carbon at

$$
R_\pm(\theta)=\rho(-\cos(\theta/2),\ \pm\sin(\theta/2),\ 0).
$$

Each C–H distance stays equal to $\rho$, and $R_+\cdot R_-=\rho^2\cos\theta$. The H···H distance is $2\rho\sin(\theta/2)$. Along this bend all leaf–leaf edges stay outside the short cutoff. Every radial message on the short graph is constant. Even a nonlinear stack of purely scalar updates fed only these fixed edge lengths, element tags and earlier scalar states would be constant by induction. Force fitting cannot repair that omission.

The generalized force conjugate to the bend is the work per radian of an infinitesimal angular displacement. Since only the hydrogens move,

$$
\tau_\theta=-\frac{\partial E}{\partial\theta}
=\sum_{\pm}F_\pm\cdot\frac{\rho}{2}
\left(\sin(\theta/2),\ \pm\cos(\theta/2),\ 0\right).
$$

This internal torque need not vanish when the **total** torque under rigid rotation is zero. Positive values favor opening the angle. Evaluate the RHF energy and gradient afresh at five geometries using the same [PySCF gradient convention](https://pyscf.org/pyscf_api_docs/pyscf.grad.html) as the stored labels.

```python
from pyscf import gto, scf, lib
if "google.colab" in sys.modules:
    lib.num_threads(1)

def bend(offset):
    t = np.deg2rad(angle0 + offset)/2
    c, s = np.cos(t), np.sin(t)
    rho = r0[0, 2].item()
    x = eq.numpy().copy()
    x[2:] = x[0] + rho*np.array([[-c, s, 0], [-c, -s, 0]])
    tangent = np.zeros_like(x)
    tangent[2:] = 0.5*rho*np.array([[s, c, 0], [s, -c, 0]])
    return x, tangent

np.testing.assert_allclose(bend(0)[0], eq.numpy(), atol=1e-10)

def rhf_bend(offset):
    x, tangent = bend(offset)
    mol = gto.M(atom=list(zip("COHH", x)), unit="Angstrom", basis="6-31g*",
                charge=0, spin=0, cart=False, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.max_cycle = 1e-11, 100
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("RHF did not converge")
    force = -mf.nuc_grad_method().kernel() * KCAL / BOHR
    return (mf.e_tot - z["E0"])*KCAL, (force*tangent).sum()

probes = np.arange(-8, 9, 4)
ref_scan = np.array([rhf_bend(delta) for delta in probes])
print("Offset (°)    RHF energy (kcal/mol)    torque (kcal/mol/rad)")
for delta, (e, tau) in zip(probes, ref_scan):
    print(f"{delta:>8} {e:>20.6f} {tau:>24.6f}")
assert abs(ref_scan[2, 0]) < 1e-6
```

```text
Offset (°)    RHF energy (kcal/mol)    torque (kcal/mol/rad)
      -8             1.400616                20.320226
      -4             0.345769                 9.966750
       0             0.000000                -0.000000
       4             0.337629                -9.616770
       8             1.335323               -18.913975
```

### Apply the trained readout and differentiate its energy

Each call evaluates a batch of structures. Sum the energies before differentiating. Because each energy sees only its own structure, the derivative with respect to coordinates of batch member $n$ is the derivative of its own energy. This would fail for a model that mixes structures in the batch. Shift every curve by its own value at the central geometry to compare the response to bending independently of its constant error. Retain the unshifted predictions in the output table.

```python
def evaluate(x, model, types=species):
    cutoff, directional, b, w = model
    coords = torch.as_tensor(x, dtype=dtype).detach().clone().requires_grad_(True)
    rows = torch.vmap(lambda q: features(q, types, cutoff, directional))(coords)
    energy = b + rows @ w
    force = -torch.autograd.grad(energy.sum(), coords)[0]
    return energy.detach().numpy(), force.detach().numpy()

grid = np.arange(-8, 8.01, 0.25)
path, tangents = map(np.stack, zip(*(bend(d) for d in grid)))
rr = torch.vmap(lambda x: geometry(x)[0])(torch.from_numpy(path))
assert torch.all(((rr < short) & other.bool()) == edge)
curves = {}
records = []

def collect(name, angles, e, tau):
    response = e - e[angles == 0].item()
    for a, v, de, force in zip(angles, e, response, tau):
        records.append(dict(model=name, offset_deg=a, energy=v, shift=de, torque=force))
    return response, tau

collect("RHF", probes, *ref_scan.T)
for name, model in models.items():
    e, force = evaluate(path, model)
    tau = np.einsum("nid,nid->n", force, tangents)
    curves[name] = collect(name, grid, e, tau)
bend_table = pd.DataFrame(records)
print(bend_table.query("offset_deg == 8").round(5).to_string(index=False))
bend_table.to_csv(OUT/"D04-bend.csv", index=False)
assert np.max(np.abs(curves["short scalar"])) < 1e-7
```

```text
       model  offset_deg  energy   shift    torque
         RHF         8.0 1.33532 1.33532 -18.91398
short scalar         8.0 1.46897 0.00000  -0.00000
short vector         8.0 1.05405 0.58199  -8.65098
 wide scalar         8.0 1.31959 1.31509 -18.66947
 wide vector         8.0 1.33444 1.33264 -18.84399
```

Compare the same message type at two radii, then compare the two messages at one radius. The cursor moves a real pair of hydrogens. The black squares come from the five electronic calculations. Moving the cursor reuses the trained curves without running another SCF calculation.

```python
def explore(offset=6, graph="short"):
    x, _ = bend(offset)
    radius = short if graph == "short" else wide
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.5, 3.7), layout="constrained")
    for i in range(4):
        for j in range(i):
            if np.linalg.norm(x[i]-x[j]) < radius:
                style = "-" if j == 0 else "--"
                a.plot(*x[[j,i], :2].T, style, lw=1.6, color="#98a7b5", zorder=0)
    a.scatter(*x[:, :2].T, c=[ink, orange, teal, teal], s=170)
    for atom, (xx, yy, _) in zip(symbols, x):
        a.text(xx, yy+0.17, atom, color=ink, ha="center")
    a.set(aspect="equal", xlim=(-1.2,1.6), ylim=(-1.35,1.45),
          xlabel="x (Å)", ylabel="y (Å)", title=f"{radius:.2f} Å graph   ·   {angle0+offset:.1f}°")
    for k, (ax, unit) in enumerate([(b, "ΔE (kcal/mol)"), (c, "Torque (kcal/mol/rad)")]):
        ax.axvline(offset, color="#98a7b5", ls=":")
        for kind, color in [("scalar", orange), ("vector", teal)]:
            y = curves[graph+" "+kind][k]
            ax.plot(grid, y, label=kind, color=color, lw=2)
            ax.scatter(offset, np.interp(offset, grid, y), color=color, s=32, zorder=4)
        y_ref = ref_scan[:, k] - (ref_scan[2, 0] if k == 0 else 0)
        ax.scatter(probes, y_ref, color="#15191d", marker="s", s=22, label="RHF", zorder=3)
        ax.set(xlabel="Change in H–C–H (°)", ylabel=unit,
               title=["Rigid bend energy", "Restoring torque"][k])
    b.legend(frameon=False, fontsize=9, loc="upper center")
    plt.show()

explore()
explore(graph="wide")
```

![D04-messages · result 1](figures/D04-messages-1.png)

![D04-messages · result 2](figures/D04-messages-2.png)

```python
panel = widgets.interactive(explore,
    offset=widgets.IntSlider(min=-8, max=8, value=6, description="Bend (°)", continuous_update=False),
    graph=widgets.ToggleButtons(options=["short","wide"], description="Graph"))
display(panel)
```

Opening the angle by 8° costs about 1.335 kcal/mol at RHF. The short scalar graph gives a nearly constant **absolute** prediction of 1.469 kcal/mol, which might look plausible at that endpoint. Its change from the center is zero. A single energy comparison can conceal the complete loss of the restoring force.

The short vector graph recovers about 0.582 kcal/mol of that rise. On this path the H···H contribution at the carbon receiver varies with $\cos\theta$ and the H···O contribution with $-\cos(\theta/2)$. With fixed lengths and a linear readout only these two nonconstant angular functions are available. The wider graphs admit a changing H···H distance in every radial filter that covers it. Even the wide scalar graph now predicts about 1.315 kcal/mol. Here the connectivity change matters more than changing the message on the short graph.

## 6 · Audit what must remain exact

Write $X$ with one atom per row and let $P$ reorder rows. A change of coordinates and labeling acts as

$$
X'=PXQ^\mathsf T+\mathbf 1 t^\mathsf T,\qquad
T'=PT.
$$

Summing over neighbors removes their order. Each receiver moves to its new row. The final sum over receivers then removes that row order as well. Both $S_iS_i^\mathsf T$ and $V_iV_i^\mathsf T$ are invariant under $Q$. Therefore $\hat E(X',T')=\hat E(X,T)$ for **any** readout weights, including those of a poorly fitted model.

For a perturbation $H$ of the original coordinates the transformed perturbation is $PHQ^\mathsf T$. With the matrix inner product $\langle A,B\rangle=\mathrm{tr}(A^\mathsf T B)$, differentiating energy invariance gives

$$
\langle F,H\rangle
=\langle F',PHQ^\mathsf T\rangle
=\langle P^\mathsf T F'Q,H\rangle .
$$

Since this holds for every $H$, $F'=PFQ^\mathsf T$. This covers mirrors as well as proper rotations. For a continuous translation, zero energy change means $0=-\delta t\cdot\sum_i F_i$ for any displacement $\delta t$. For an infinitesimal rigid rotation around $o$, $\delta R_i=\delta\omega\times(R_i-o)$ gives

$$
0=-\delta\omega\cdot\sum_i (R_i-o)\times F_i.
$$

Thus both the net force and the net torque must vanish. We check them about the geometric centroid of each structure. A nonzero net force would make the torque depend on the choice of origin.

Test all held-out geometries, including nonplanar structures. The residuals below use maximum absolute components in kcal/mol for energies and torques, and kcal/mol/Å for forces. The tolerances allow for finite precision in long sums. No model is retrained.

```python
ids = np.flatnonzero(test)
hold = R[ids]
I = np.eye(3)
P = np.arange(4)
a, b = 0.71, -0.53
Qx = np.array([[1,0,0], [0,np.cos(a),-np.sin(a)], [0,np.sin(a),np.cos(a)]])
Qz = np.array([[np.cos(b),-np.sin(b),0], [np.sin(b),np.cos(b),0], [0,0,1]])
changes = {
    "translate": (P, I, [2.1,-0.4,0.7]),
    "rotate": (P, Qz@Qx, [0,0,0]),
    "mirror": (P, np.diag([1.,1.,-1.]), [0,0,0]),
    "exchange H": ([0,1,3,2], I, [0,0,0]),
    "reorder all": ([2,0,3,1], I, [0,0,0])
}
predictions, audit = {}, []

def peak(x):
    return np.max(np.abs(x))

for name, model in models.items():
    e, f = evaluate(hold, model)
    predictions[name] = e, f
    net = f.sum(1)
    torque = np.cross(hold-hold.mean(1, keepdims=True), f).sum(1)
    for change, (order, Q, shift) in changes.items():
        e2, f2 = evaluate(hold[:, order] @ Q.T + shift, model, species[order])
        audit.append(dict(model=name, change=change, energy=peak(e2-e),
                          force=peak(f2 - f[:, order] @ Q.T),
                          net_force=peak(net), net_torque=peak(torque)))
checks = pd.DataFrame(audit)
print(checks.groupby("model").max(numeric_only=True).round(14).to_string())
assert checks.select_dtypes("number").to_numpy().max() < 1e-7
checks.to_csv(OUT/"D04-symmetry.csv", index=False)

# Cross-check the force design matrix with reverse-mode differentiation.
A, D = design(short, True)
_, _, bias, w = models["short vector"]
e, f = predictions["short vector"]
np.testing.assert_allclose(A[test] @ w.numpy() + bias, e, atol=1e-8, rtol=0)
np.testing.assert_allclose(D[test] @ w.numpy(), f.reshape(len(f),12), atol=1e-8, rtol=0)
del A, D
```

```text
                    energy         force     net_force    net_torque
model
short scalar  4.000000e-14  1.250000e-12  2.000000e-14  2.000000e-14
short vector  7.280000e-12  2.001000e-11  2.270000e-12  3.620000e-12
wide scalar   4.500000e-13  1.850000e-12  1.400000e-13  1.800000e-13
wide vector   5.700000e-13  1.620000e-12  1.800000e-13  2.800000e-13
```

## 7 · Measure the remaining physical error

Symmetry tests compare predictions to transformed predictions. A reference test asks a different question. We compare to RHF on the same 64 structures for each model. Energy RMSE averages over the 64 total energy residuals. Force RMSE averages over the $64\times4\times3$ Cartesian residuals before taking a square root. The latter components are correlated. Even structures arrive in opposite-displacement pairs, grouped into whole sampling batches. There are only two test batches. Keeping both visible avoids estimating precision from 768 supposedly independent errors.

```python
components = [atom+axis for atom in ("C","O","Ha","Hb") for axis in "xyz"]
metrics, frames = [], []
groups = z["batch"][test]
for name, (e, f) in predictions.items():
    de, df = e-E[test], f-F[test]
    for label in ["both", *np.unique(groups)]:
        use = np.ones(len(e), dtype=bool) if label == "both" else groups == label
        metrics.append(dict(model=name, batch=label, energy_rmse=np.sqrt((de[use]**2).mean()),
                            force_rmse=np.sqrt((df[use]**2).mean())))
    frame = pd.DataFrame(dict(model=name, row=ids, batch=groups, energy=E[test], prediction=e))
    frame[["F_"+c for c in components]] = F[test].reshape(len(e),12)
    frame[["pred_F_"+c for c in components]] = f.reshape(len(e),12)
    frames.append(frame)
print(pd.DataFrame(metrics).round(5).to_string(index=False))
pd.concat(frames, ignore_index=True).to_csv(OUT/"D04-predictions.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), layout="constrained", sharey=True)
for ax, size in zip(axes, ["short", "wide"]):
    for kind, color in [("scalar", orange), ("vector", teal)]:
        e, f = predictions[size+" "+kind]
        err = np.sqrt(((f-F[test])**2).mean((1, 2)))
        ax.scatter(E[test], err, color=color, label=kind, alpha=0.7, s=23)
    ax.set(xlabel="RHF energy above minimum (kcal/mol)", yscale="log",
           title=f"{size.capitalize()} graph   ·   64 structures")
axes[0].set_ylabel("Force RMSE per structure (kcal/mol/Å)")
axes[1].legend(frameon=False, fontsize=9, loc="upper left")
plt.show()
```

```text
       model batch  energy_rmse  force_rmse
short scalar  both      1.08732    12.90472
short scalar    14      1.03764    13.64763
short scalar    15      1.13482    12.11634
short vector  both      0.68261     6.72683
short vector    14      0.68850     7.35187
short vector    15      0.67667     6.03742
 wide scalar  both      0.02136     0.40562
 wide scalar    14      0.02218     0.44884
 wide scalar    15      0.02051     0.35720
 wide vector  both      0.00586     0.11751
 wide vector    14      0.00662     0.12863
 wide vector    15      0.00499     0.10521
```

![D04-messages · result 3](figures/D04-messages-3.png)

Each point now shows the root mean square over **one** geometry’s 12 force components. The ordinate is logarithmic so a vertical separation of one decade corresponds to a factor of ten. For the pooled error we average squares across all structures before taking the root. The force RMSE falls from about 12.90 to 6.73 kcal/mol/Å on the short graph when angular information enters. The corresponding wide-graph values are about 0.406 and 0.118 kcal/mol/Å. Every one of these models conserves net force and torque to numerical precision. A symmetry residual cannot serve as an error bar.

These data test local distortions of a single gas-phase species at one level of theory. The wide graph sees every pair in this small system. Extending a cutoff in a larger molecule costs more and can still leave out a relevant long-range interaction. The readouts have equal nominal length, but the independent columns vary with the graph and contraction. This experiment compares four constructions with a fixed sample and validation rule. It cannot establish a universal ranking.

## 8 · From a vector dot product to MACE

Our $S$ and $V$ channels transform as angular orders $l=0$ and $l=1$. To see what a higher angular order buys, form a symmetric traceless tensor for one unit direction,

$$
L(u)=uu^\mathsf T-I/3 .
$$

A real symmetric three-by-three matrix has six independent entries. Removing its trace leaves five, the same count as $2l+1$ at $l=2$. Since $QIQ^\mathsf T=I$, we have $L(Qu)=QL(u)Q^\mathsf T$. The Frobenius product is a rotational scalar. Expanding the four terms gives

$$
\mathrm{tr}[L(u)^\mathsf T L(v)]
=(u\cdot v)^2-\frac{1}{3}-\frac{1}{3}+\frac{3}{9}
=\frac{2}{3}P_2(u\cdot v),
$$

where $P_2(t)=(3t^2-1)/2$. Summing $L$ over neighbors and contracting the result brings in a quadratic angular dependence with the **same** one-hop radius and at most **three** distinct atoms. Angular resolution, body order and message-passing depth are separate controls. [The e3nn spherical harmonics guide](https://docs.e3nn.org/en/stable/api/o3/o3_sh.html) describes the corresponding change to a spherical basis. We check the Cartesian identity on the two real H directions without refitting.

```python
def second_moment(directions, weights):
    L = directions[:, :, None]*directions[:, None, :] - torch.eye(3, dtype=dtype)/3
    return torch.einsum("j,jab->ab", weights, L)

dirs = u0[0, 2:]
moment = second_moment(dirs, weights)
cosines = dirs @ dirs.T
explicit = weights @ (cosines**2 - 1/3) @ weights
Q = torch.tensor(Qz@Qx, dtype=dtype)
torch.testing.assert_close(moment.square().sum(), explicit)
torch.testing.assert_close(second_moment(dirs @ Q.T, weights), Q @ moment @ Q.T)
print("Trace", moment.trace().item())
print("Contracted l=2 feature", moment.square().sum().item())
print("Explicit sum over ordered neighbor pairs", explicit.item())
```

```text
Trace 3.3306690738754696e-16
Contracted l=2 feature 0.9129279162903103
Explicit sum over ordered neighbor pairs 0.9129279162903101
```

[Batatia et al., MACE, equations 7–11](https://proceedings.neurips.cc/paper_files/paper/2022/file/4a36c3c51af11ed9f34615b81edb5bbc-Paper-Conference.pdf) develop the more general construction. In the first interaction one can picture components of a neighbor density as sums of radial weights times spherical harmonics $Y_{lm}(u_{ij})$. MACE couples angular channels using tensor products with prescribed rotation behavior. A product of $\nu$ neighbor sums around one receiver can involve as many as $\nu+1$ distinct atoms in that first interaction. Some terms involve fewer because neighbors may repeat. Later interactions can also depend on the neighborhoods of the senders.

Follow a single edge through **MACE v0.3.13** using these source locations. The links identify specific operations so the correspondence can be checked without installing the package.

| Operation here | Corresponding source and extra machinery |
|:---|:---|
| `geometry` and `windows` | [Feature construction](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/models.py#L231-L250) keeps node embeddings, spherical harmonics and radial features separate. [RadialEmbeddingBlock](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/blocks.py#L206-L244) applies its own basis and cutoff. |
| `messages` | [Residual interaction](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/blocks.py#L542-L564) generates tensor-product weights from radial features, combines the sender features and edge harmonics, then sums by receiver. A sparse scatter replaces our dense sum over all senders. |
| `channels @ channels.transpose(...)` | [Product basis](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/blocks.py#L246-L306) and [symmetric contraction](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/symmetric_contraction.py#L212-L230) combine angular channels and correlation orders with learned weights. The result can itself carry nonzero angular order. |
| `features` and `evaluate` | [Readouts and graph sums](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/models.py#L280-L305) collect contributions to the total energy. [Force evaluation](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/utils.py#L22-L39) takes the negative gradient with respect to positions. |

It matters whether we transfer an architecture, a fitted model or a data set. The published [MACE-OFF force fields](https://doi.org/10.1021/jacs.4c07099) learn across organic systems with a different electronic reference. [MACE-OFF23 documentation](https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html) describes elemental coverage, intended systems and checkpoint terms. Our four readouts start from the same 384 RHF structures and use no downloaded weights. Comparing a pretrained prediction directly with these RHF labels would mix the effect of the learned representation, training distribution and electronic-structure method. For an architectural comparison, train on matched data with a common reference and check both relative energies and forces.

All four models here return forces derived from smooth energies near the sampled structures. Even the one incapable of bending can pass an energy-conservation test in sufficiently well resolved dynamics. [D05](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.md) separates the accuracy of the integrator from the accuracy of the force field.

[Previous · Joint training](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md) · [Next · Molecular dynamics](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.md)
