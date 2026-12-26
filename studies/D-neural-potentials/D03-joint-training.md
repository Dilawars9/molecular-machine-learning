# D03 · Teach one energy surface its slopes

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md) · [Part D](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/README.md)

At a single formaldehyde geometry, an electronic calculation gives one energy. Its nuclear gradient also tells us how the energy changes if either hydrogen moves out of the plane, if the carbonyl stretches or if the H–C–H angle opens. A fit can miss that information while matching the energy to many digits.

We will train two copies of the same network, initialized with exactly the same numbers. Give one copy energies alone. Give the other copy the very same energies and the twelve Cartesian derivatives of each. We can then separate the effect of the labels from changes of architecture, split, units and initialization. Later we will differentiate **twice** in two different ways. One derivative teaches the model. The other measures a vibrational curvature that we never asked it to reproduce.

## Reproduce the calculation

Select a CPU runtime and run the cells in order. This notebook is self-contained. Its loader verifies the SHA-256 digest of each input, using a local checkout when available and a pinned Git revision otherwise. Numerical results go to `runs/` in a checkout or to the current session directory in Colab. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [reference records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/forces) come from spherical RHF/6-31G* calculations with PySCF. The formaldehyde sample covers six vibrational modes in 16 batches with opposite displacements kept together. Batches 0–11 train, 12–13 validate and 14–15 test. Ethanol appears only in the weighting example. The network learns a single formaldehyde well.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ipywidgets>=8", "torch>=2.5"])
    from google.colab import output
    output.enable_custom_widget_manager()

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display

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
eth = load_npz("data/forces/ethanol.npz", "cfaabd820cfa126c135f156b84d8197a3a5600cd922c41c7ea2b3548bcdffa27")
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

## 1 · A force supplies a local constraint

Let $R$ contain the twelve Cartesian coordinates in Å. Move along a unit vector $u$ in this space and expand the **total** RHF energy in kcal/mol.

$$
E(R+hu)=E(R)-h u^\mathsf{T}F(R)
+\frac{h^2}{2}u^\mathsf{T}H(R)u+O(h^3).
$$

Here $F=-\nabla_R E$ and $H$ is the Cartesian energy Hessian. With the energy alone we know the intercept. The gradient determines the slope along **every** direction at once by contraction. The curvature still needs information from nearby points, a Hessian or an assumption about the function.

Take an actual direction. Move H₁ along its C–H bond while leaving carbon fixed. Contrast that slope with a displacement along the normal to the plane of C, O and H₂. Even at the very same geometry these two experiments can return quite different numbers.

```python
i = int(np.flatnonzero(train)[0])
C, O, Ha, Hb = R[i]
bond = Ha - C
normal = np.cross(O-C, Hb-C)
directions = np.stack([bond, normal])
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
slopes = -directions @ F[i,2]
print("Energy at the shared intercept", round(E[i], 6), "kcal/mol")
print("Stretch and normal slopes (kcal/mol/Å)", slopes.round(6))
print("First-order changes for +0.01 Å (kcal/mol)", (.01*slopes).round(6))
print("Residual net force", F[i].sum(0).round(9))
print("Residual torque about C", np.cross(R[i]-C, F[i]).sum(0).round(6))
```

```text
Energy at the shared intercept 3.04765 kcal/mol
Stretch and normal slopes (kcal/mol/Å) [-62.616455  -0.107183]
First-order changes for +0.01 Å (kcal/mol) [-0.626165 -0.001072]
Residual net force [-0.  0. -0.]
Residual torque about C [1.20e-05 1.85e-04 1.00e-06]
```

The force vector has twelve entries, but moving an isolated molecule rigidly cannot change its energy. Differentiating the translated coordinates gives $\sum_i F_i=0$. Under an infinitesimal rotation $\delta R_i=\omega\times R_i$, the work is $\omega\cdot\sum_i R_i\times F_i=0$ for any axis. A nonlinear four-atom molecule thus has six independent internal directions at a regular geometry. Counting twelve residuals is convenient and rotationally invariant in a squared loss. Counting twelve independent experiments would overstate the evidence.

## 2 · Design a smooth local well

[D01](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.md) used six distances. At a planar structure all first derivatives of distances with respect to a purely perpendicular displacement vanish. A distance model can still produce the correct quadratic energy through the second derivatives of the distances. Here we make the bending coordinate visible to first order **inside** the model while keeping the final energy even under reflection.

Denote the unit vectors from C toward O, H₁ and H₂ by $a,b,c$. Construct

$$
p=(r_{CO},r_{CH_1},r_{CH_2},a\cdot b,a\cdot c,a\cdot(b\times c)).
$$

The first three numbers measure stretches. The dot products resolve two angles. The last number is the signed volume of the unit-vector parallelepiped. It vanishes in a plane and changes sign upon reflection. Around the equilibrium geometry we can resolve small changes along all six internal directions. We verify that local statement with a numerical rank check below. This choice assumes a fixed central carbon and distinct oxygen. It can become ambiguous for large rearrangements.

Subtract $p_0$ at the optimized reference and divide componentwise by fixed scales $d=(0.1,0.1,0.1,0.2,0.2,0.3)$. The first three scales are in Å. The last three are dimensionless. Call the result $s$. We use four descriptions, namely $s$, its sign reversal in the last coordinate, and both with the two C–H lengths and two angle coordinates exchanged. A physical exchange also changes the volume sign. The four descriptions already contain this operation.

For any one description $v$ define

$$
h(v)=\tanh(Wv+b)-\tanh(b),\qquad
g(v)=A h(v),\qquad
U_\theta(R)=\frac14\sum_{v\in\mathcal{O}(s)}\Vert g(v)\Vert^2.
$$

Here $\mathcal{O}(s)$ lists the four descriptions **with multiplicity**. At a planar geometry two descriptions can coincide. We keep all four contributions and the divisor four. The branches share their weights. The linear readout has eight outputs with implicit units of the square root of kcal/mol. Each branch is nonnegative. At the minimum $s=0$ the subtraction forces all eight outputs to zero. The derivative of their squared norm is $2J_g^\mathsf{T}g$, so the gradient vanishes there too. Near the origin $g(v)\approx A\ \mathrm{diag}(1-\tanh^2 b)Wv$. Squaring this linear approximation generates a quadratic well with learnable cross terms. Farther away the nonlinear dependence gives anharmonic corrections.

There is a cost to these physical choices. The energy cannot fall below our chosen reference, and the bounded activations cannot represent a divergent repulsive wall. We use the construction only around this particular ground-state minimum. We will keep it identical in both arms of the experiment.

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
```

```python
torch.manual_seed(76)
demo = LocalWell(torch.tensor(z["R0"]))
r0 = torch.tensor(z["R0"], requires_grad=True)
J = torch.autograd.functional.jacobian(lambda r: internal(r[None])[0], r0).reshape(6,12)
print("Local singular values", torch.linalg.svdvals(J).numpy().round(5))
assert torch.linalg.matrix_rank(J) == 6
u0 = demo(r0[None])[0]
g0, = torch.autograd.grad(u0, r0)
print("Parameters", sum(p.numel() for p in demo.parameters()))
print("Equilibrium energy, largest gradient", u0.item(), abs(g0).max().item())
assert abs(u0.item()) < 1e-24 and abs(g0).max().item() < 1e-12
xcheck = torch.tensor(R[train][:10])
torch.testing.assert_close(demo(xcheck), demo(xcheck[:,[0,1,3,2]]))
torch.testing.assert_close(demo(xcheck), demo(-xcheck + 3.0))
```

```text
Local singular values [2.66988 2.32327 1.81705 1.09703 1.      0.85383]
Parameters 360
Equilibrium energy, largest gradient 0.0 0.0
```

Read the tensor shapes from left to right. The four descriptions have shape $(4,B,6)$ for a batch of $B$ geometries. The hidden layer produces $(4,B,24)$, the readout $(4,B,8)$. The sum over the last axis and mean over the first leave exactly one energy per geometry. The 360 parameters consist of $24(6+1)$ in the hidden layer and $8\times24$ in the readout. Neither the reference geometry nor the input scales are learned.

## 3 · Choose what an error means before running the fit

For geometry $n$ write $\delta_n=U_\theta(R_n)-E_n$ and $\epsilon_{na}=F_{\theta,na}-F_{na}$ where $a$ indexes a Cartesian component, $F_\theta=-\nabla_R U_\theta$ and $d_n=3N_n$. Use an energy scale $s_E=2$ kcal/mol and force scale $s_F=30$ kcal/mol/Å. These are round scales comparable to the fluctuations in the training set. They are choices of relative emphasis, with no claim that the quantum calculation has uncertainties this large.

$$
L=\frac1B\sum_n\left[
\frac{\delta_n^2}{s_E^2}
+\frac{\lambda}{d_n}\sum_a\frac{\epsilon_{na}^2}{s_F^2}
\right].
$$

With $\lambda=1$, a 2 kcal/mol error contributes the same as a 30 kcal/mol/Å root mean square error across a geometry's force components. Increasing $s_F$ by a factor of two reduces the force term fourfold. A force-only loss is insensitive to $U_\theta+C$. Our architecture fixes one zero explicitly. For an unanchored potential an energy label or a reference convention would be required.

A second legitimate loss is to sum the squared force residuals across the entire batch and divide by $\sum_n d_n$. Every component then has equal weight, so a nine-atom ethanol geometry has 27 votes to formaldehyde's 12. In a single-species, fixed-size batch the two expressions agree. To see the difference with actual molecular gradients, use the same crude zero-force predictor on one training formaldehyde and one ethanol calculation. This calculation illustrates weighting only. We never feed ethanol to the four-atom network.

```python
print("Training energy SD and force RMS", round(E[train].std(),3),
      round(np.sqrt(np.mean(F[train]**2)),3))
two = [F[i], -eth["G"][7]*KCAL/BOHR]
sizes = [f.size for f in two]
terms = np.array([np.mean((f/30.)**2) for f in two])
print("Normalized squared errors", dict(zip(["CH₂O","ethanol"], terms.round(5))))
print("Equal systems", round(terms.mean(), 6))
print("Equal components", round(np.average(terms,weights=sizes), 6))
print("Ethanol share of the component count", round(27/39, 4))
```

```text
Training energy SD and force RMS 1.808 28.938
Normalized squared errors {'CH₂O': np.float64(0.96031), 'ethanol': np.float64(0.05832)}
Equal systems 0.509317
Equal components 0.335858
Ethanol share of the component count 0.6923
```

## 4 · Follow a single parameter through the force loss

For a parameter $\theta_j$ the energy part needs the usual first derivative. A force residual already contains one coordinate derivative. Differentiating it with respect to a parameter adds another.

$$
\frac{\partial\epsilon_{na}}{\partial\theta_j}
=-\frac{\partial^2 U_\theta(R_n)}
{\partial\theta_j\ \partial R_{na}}.
$$

Putting the minus sign and the two averages back in gives

$$
\frac{\partial L}{\partial\theta_j}=
\frac{2}{B}\sum_n\left[
\frac{\delta_n}{s_E^2}\frac{\partial U_\theta(R_n)}{\partial\theta_j}
-\frac{\lambda}{d_n s_F^2}\sum_a\epsilon_{na}
\frac{\partial^2 U_\theta(R_n)}{\partial\theta_j\ \partial R_{na}}
\right].
$$

The second term contracts a **mixed** derivative with a force residual. A vibrational Hessian differentiates twice with respect to coordinates. These two matrices have different shapes. Here the former has 12 coordinate rows and 360 parameter columns for one structure. The latter is 12 by 12.

Instead of allocating all mixed derivatives, PyTorch can differentiate the scalar force loss. The first call to [autograd.grad](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) builds a graph of the operations that produced the slopes when `create_graph=True`. The second reverse pass can then traverse those operations back to the parameters. Summing the energies before the first pass works because one geometry never affects another geometry's prediction. A model that couples batch members requires additional care.

Test this mechanism on the force term **alone**. Otherwise a detached force branch could silently pass a check that merely looked for a nonzero parameter gradient from the energy term.

```python
X, Y, T = map(torch.tensor, (R, E, F))
def evaluate(model, x, higher=False):
    coords = x.detach().requires_grad_(True)
    energy = model(coords)
    gradient, = torch.autograd.grad(energy.sum(), coords, create_graph=higher)
    return energy, -gradient

def metrics(model, mask):
    e, f = evaluate(model, X[mask])
    return np.array([(e.detach()-Y[mask]).abs().mean().item(),
                     (f.detach()-T[mask]).abs().mean().item()])
```

```python
def force_term(keep_graph):
    _, f = evaluate(demo, X[:8], higher=keep_graph)
    return ((f-T[:8])/30).square().mean()

print("Force loss tracks parameters without create_graph", force_term(False).requires_grad)
loss_f = force_term(True)
dW, = torch.autograd.grad(loss_f, demo.hidden.weight)
idx = np.unravel_index(abs(dW).numpy().argmax(), dW.shape)
param = demo.hidden.weight
base = param[idx].item()

def perturbed_loss(delta):
    # Do not disable coordinate differentiation when we change the weight.
    with torch.no_grad():
        param[idx] = base + delta
    return force_term(False).item()

try:
    h = 1.e-5
    fd = (perturbed_loss(h) - perturbed_loss(-h)) / (2*h)
finally:
    with torch.no_grad():
        param[idx] = base
print("Derivative with respect to hidden W", tuple(map(int,idx)))
print("Two reverse passes and parameter finite difference", dW[idx].item(), fd)
np.testing.assert_allclose(dW[idx].item(), fd, rtol=2.e-6, atol=1.e-9)
```

```text
Force loss tracks parameters without create_graph False
Derivative with respect to hidden W (13, 1)
Two reverse passes and parameter finite difference 0.008779294081809719 0.008779294080607514
```

In [D02](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md) the finite difference moved a nucleus. Here the two geometries are identical at both evaluations. Only a single network weight changed. That distinction makes this a test of the training signal.

## 5 · One full-batch optimizer for both experiments

Use limited-memory BFGS for this small, smooth objective. If $g_k$ is the loss gradient at parameter vector $\theta_k$, the displacement $s_k=\theta_{k+1}-\theta_k$ and gradient difference $y_k=g_{k+1}-g_k$ satisfy $y_k\approx H_L s_k$ by Taylor expansion. Here $H_L$ is a Hessian in **parameter** space. BFGS builds an inverse-curvature approximation $B$ satisfying $B_{k+1}y_k=s_k$. For positive $y_k^\mathsf{T}s_k$, set $\rho_k=1/(y_k^\mathsf{T}s_k)$. The update is

$$
B_{k+1}=(I-\rho_k s_k y_k^\mathsf{T}) B_k
(I-\rho_k y_k s_k^\mathsf{T})+\rho_k s_k s_k^\mathsf{T}.
$$

Multiplying on the right by $y_k$ kills the middle product and returns $s_k$. The limited-memory method applies this sequence to the current gradient using recent vector pairs. A line search tries distances along the resulting direction. This is why [the PyTorch implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/optim/lbfgs.py) wants a callable `closure`. It may need to evaluate several candidate weights at a single step. The closure clears accumulated gradients, recomputes the loss for the **same data**, differentiates and returns that loss. Randomly drawing another batch inside it would change the objective during the search.

Use 120 outer steps, a history of 30 pairs and a strong Wolfe line search. The step count controls optimizer iterations, not the number of function evaluations or equal wall time. The energy-only branch skips the coordinate derivatives during training. Both branches use precisely the same coordinate-to-energy function.

```python
def fit(n, weight, seed=76, steps=120):
    torch.manual_seed(seed)
    model = LocalWell(torch.tensor(z["R0"]))
    opt = torch.optim.LBFGS(model.parameters(), max_iter=1, history_size=30,
                            line_search_fn="strong_wolfe", tolerance_change=1.e-12)
    assert n % 32 == 0 and 0 < n <= train.sum() and train[:n].all()
    x, y, t = X[:n], Y[:n], T[:n]
    def closure():
        opt.zero_grad(set_to_none=True)
        if weight:
            e, f = evaluate(model, x, higher=True)
            cost = ((e-y)/2).square().mean() + weight*((f-t)/30).square().mean()
        else:
            cost = ((model(x)-y)/2).square().mean()
        cost.backward()
        return cost

    for _ in range(steps):
        opt.step(closure)
    return model
```

## 6 · Measure the value of a gradient at three sample sizes

Use nested prefixes of 32, 128 and 384 training geometries. Each contains complete batches and keeps the opposite signs of a normal-mode displacement together. At each size, pair three initializations across objectives. The experiment estimates sensitivity to initialization at a **fixed split**. Three starts on one data set do not establish a statistical confidence interval for new chemistry.

Fix the final comparison in advance. Use the full training prefix and seed 76 for both arms. The joint model with unit weight is the one that will go into [D05](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.md). This choice keeps the interpretation of a single trajectory separate from the variability across seeds.

```python
jobs, rows = {}, []
for n in (32, 128, 384):
    for seed in (76, 77, 78):
        for w in (0, 1):
            model = fit(n, w, seed)
            jobs[n,seed,w] = model
            rows.append([n, seed, w, *metrics(model,valid)])
curves = pd.DataFrame(rows, columns=["n","seed","weight","energy_mae","force_mae"])
curves.to_csv(OUT/"D03-learning.csv", index=False)
print(curves.groupby(["n","weight"])[["energy_mae","force_mae"]].median().round(5).to_string())

fig, axes = plt.subplots(1,2,figsize=(10.3,3.9),layout="constrained")
for ax, key, unit in zip(axes, ("energy_mae","force_mae"), ("kcal/mol", "kcal/mol/Å")):
    for w, label, color in [(0,"Energies only",orange),(1,"Energies + forces",teal)]:
        table = curves[curves.weight==w].pivot(index="n", columns="seed", values=key)
        ax.plot(table.index,table.median(axis=1), "o-", c=color,label=label)
        ax.fill_between(table.index,table.min(axis=1),table.max(axis=1),color=color,alpha=.17)
    ax.set(yscale="log",xlabel="Training geometries",ylabel="Validation MAE ("+unit+")",
           title="Energy" if key=="energy_mae" else "Force components", xticks=[32,128,384])
    ax.legend(frameon=False)
plt.show()
```

```text
            energy_mae  force_mae
n   weight
32  0          0.15100    2.31584
    1          0.02770    0.45166
128 0          0.02732    0.59007
    1          0.01130    0.18612
384 0          0.01304    0.23195
    1          0.00914    0.17289
```

![D03-joint-training · result 1](figures/D03-joint-training-1.png)

**Reading the two panels.** Lines are medians, shading spans the three initializations and the vertical scale is logarithmic. The left panel measures error at the sampled points. The right one measures errors in the local slopes. With one batch the extra information strongly constrains both. The gap narrows when many nearby energies themselves constrain the slopes. The training count measures geometries, so the extra cost of calculating a quantum gradient is absent from the horizontal axis. For a computational budget comparison one must measure reference wall time, optimization cost and reuse of wavefunctions.

## 7 · Unseal the test and preserve the individual predictions

The force metric is the mean absolute error over all Cartesian components. A mean of vector norms would be a different number. Keep the signed residuals and the original row identifiers so that the largest error can be mapped back to a particular geometry and direction.

```python
held = np.flatnonzero(test)
frames = []
for w in (0, 1):
    selected = jobs[384,76,w]
    pe, pf = evaluate(selected,X[test])
    pe, pf = pe.detach().numpy(), pf.detach().numpy()
    print("Weight",w,"test energy and component force MAE",metrics(selected,test).round(6))
    frame = pd.DataFrame(dict(id=held, weight=w, reference=E[test],
                              prediction=pe, residual=pe-E[test]))
    for a, atom in enumerate(["C","O","H1","H2"]):
        for k, axis in enumerate("xyz"):
            frame["dF_"+atom+axis] = pf[:,a,k]-F[test,a,k]
    frames.append(frame)
predictions = pd.concat(frames,ignore_index=True)
predictions.to_csv(OUT/"D03-test.csv",index=False)
cols = predictions.filter(regex="^dF_").columns
errors = frames[1][cols].abs()
row, component = np.unravel_index(errors.to_numpy().argmax(),errors.shape)
print("Largest joint-model component miss, row and component", held[row], cols[component])
print("Signed error (kcal/mol/Å)", frames[1][cols].iloc[row,component].round(5))
```

```text
Weight 0 test energy and component force MAE [0.01112  0.322643]
Weight 1 test energy and component force MAE [0.009937 0.212527]
Largest joint-model component miss, row and component 485 dF_Cx
Signed error (kcal/mol/Å) 4.22787
```

Use the two arms **within this chapter** for the comparison. D01–D02 used another descriptor, another network and another optimization procedure. Their difference from this fit cannot be attributed to force training alone.

In the archived run the component MAE fell from about 0.323 to 0.213 kcal/mol/Å. Energy MAE changed from 0.0111 to 0.00994 kcal/mol. This result is local to a single molecule and reference method. The exact optimizer path can vary across numerical libraries. In particular, a few very small-energy differences between runs should never decide which physical approximation to trust.

### Preserve the function that will propagate the nuclei

The [archived parameters](https://github.com/Dilawars9/molecular-machine-learning/blob/main/runs/D03-well.npz) include the reference and input scales. Loading numerical arrays into the explicit network definition avoids opaque serialized Python objects. Compare a new fit with the frozen model in function space. The [reusable implementation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/src/molml/well.py) uses the same feature and network definitions. If they differ slightly, D05 still starts with the same archived potential on every machine. To export a new fit use `np.savez("my-well.npz", **state)` with the arrays defined below.

```python
state = {k:v.detach().numpy() for k,v in jobs[384,76,1].state_dict().items()}
frozen = load_npz("runs/D03-well.npz", "5c48aecf59defd5b0e1b8d67cbe4ea86309bc540642c21e3fbc0e224a8aa6e7a")
potential = LocalWell(torch.tensor(z["R0"]))
potential.load_state_dict({k:torch.tensor(v) for k,v in frozen.items()})
potential.eval().requires_grad_(False)
print("Fixed parameters", sum(p.numel() for p in potential.parameters()))
new_e, new_f = evaluate(jobs[384,76,1], X[valid])
old_e, old_f = evaluate(potential, X[valid])
print("Maximum validation change on refitting, energy and force",
      abs(new_e.detach()-old_e.detach()).max().item(), abs(new_f-old_f).max().item())
```

```text
Fixed parameters 360
Maximum validation change on refitting, energy and force 0.0 0.0
```

## 8 · Probe a derivative absent from the loss

Project the model's Cartesian Hessian at equilibrium onto the six quantum normal modes. The RHF Hessian guided our sampling and is a diagnostic here. Its components never enter the training objective. For mass-weighted unit vector $u_j$ define $P_{ia,j}=a_0 u_{j,ia}/\sqrt{m_i}$ with $a_0$ in Å per bohr. Then $R=R^0+Pq$ uses the same normal coordinates $q$ as the [data generator](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/forces.py). Because this path is linear, the second derivative in that coordinate is

$$
\frac{\partial^2 U_\theta}{\partial q_j^2}
=P_j^\mathsf{T}H_\theta P_j.
$$

Divide by $627.509474\ k_j$ to obtain a dimensionless ratio to the RHF curvature. These are projections onto **reference** modes. Determining the model's own vibrational frequencies would require diagonalizing the full projected Hessian, including off-diagonal elements.

```python
P = (z["modes"]/np.sqrt(z["mass"])[None,:,None]).reshape(6,12).T * BOHR
reference_k = KCAL * z["k"]
def projected_k(model):
    hess = torch.autograd.functional.hessian(lambda r: model(r[None]).sum(),r0)
    return P.T @ hess.detach().numpy().reshape(12,12) @ P

curvature = pd.DataFrame({"mode":np.arange(1,7),"cm_inverse":z["freq"]})
for w in (0,1):
    K = projected_k(jobs[384,76,w])
    np.testing.assert_allclose(K,K.T,atol=1.e-9)
    curvature["ratio_"+str(w)] = np.diag(K)/reference_k
print(curvature.round(5).to_string(index=False))
curvature.to_csv(OUT/"D03-curvature.csv",index=False)
```

```text
 mode  cm_inverse  ratio_0  ratio_1
    1  1335.27474  0.99505  0.99380
    2  1382.56376  0.99862  1.00538
    3  1679.59005  1.00659  0.99820
    4  2030.30483  1.00695  0.99582
    5  3157.27069  0.98323  0.99554
    6  3229.72285  0.99406  0.99172
```

### Explore a mode away from the minimum

The horizontal axis $t$ is the normal displacement in units of its sampling scale. More precisely $q_j=t/\sqrt{627.509474\  k_j}$, giving a harmonic reference of $t^2/2$ kcal/mol. The conjugate generalized force is $-dU/dt=F^\mathsf{T}P_j/\sqrt{627.509474\  k_j}$. The dashed parabola and its slope are local harmonic predictions. They are **not** fresh RHF calculations at the displaced geometries. Differences from the parabola can contain genuine anharmonicity and fit error. The slider lets us see which directions deserve extra electronic calculations.

```python
def explore(mode, n):
    j = mode - 1
    t = np.linspace(-2.5,2.5,129)
    v = P[:,j].reshape(4,3)/np.sqrt(reference_k[j])
    path = torch.tensor(z["R0"] + t[:,None,None]*v)
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
    ax.plot(t,.5*t**2,"--",c=ink,label="RHF harmonic limit")
    bx.plot(t,-t,"--",c=ink)
    for w, label, color in [(0,"Energies only",orange),(1,"Energies + forces",teal)]:
        e, f = evaluate(jobs[n,76,w],path)
        ax.plot(t,e.detach().numpy(),c=color,label=label)
        bx.plot(t,(f.numpy()*v).sum((1,2)),c=color)
    ax.set(title=f"Mode {mode} · {z['freq'][j]:.0f} cm⁻¹",ylabel="Energy (kcal/mol)")
    ax.legend(frameon=False)
    bx.set(title=f"{n} training geometries",ylabel="Generalized force (kcal/mol)")
    for panel in (ax,bx):
        panel.set_xlabel("Signed mode amplitude t")
        panel.axvline(0,lw=.7,c="0.75")
    plt.show()

explore(5,32)
control = widgets.interactive(explore,
    mode=widgets.IntSlider(value=5,min=1,max=6,description="Mode",continuous_update=False),
    n=widgets.Dropdown(options=[32,128,384],value=32,description="Train size"))
display(control)
```

![D03-joint-training · result 2](figures/D03-joint-training-2.png)

The static example isolates one high-frequency mode at the smallest training size. Notice that every curve has zero energy and zero slope at the origin by construction. Agreement there is a check on the implementation. The meaningful differences start in the curvature and in the asymmetry between compression and extension.

## 9 · Carry the experiment to another system

For a different molecule the force loss, unit conversions and mixed derivative check carry over directly. The descriptor, symmetry orbit and reference well need redesign. In a reaction, a model constrained to one minimum might suppress a lower-energy product. In a mixed molecular data set, choose the system or component weighting deliberately. In an excited-state application, verify that each label belongs to the intended electronic state before asking for its gradient. At a degeneracy the smooth single-surface picture may itself fail.

[Schütt et al.](https://doi.org/10.1063/1.5019779) develop joint learning of atomistic energies and forces using continuous-filter convolution. [Chmiela et al.](https://doi.org/10.1126/sciadv.1603015) show how gradient-domain learning imposes conservative forces through a kernel. These methods take different routes to a common physical constraint. Here the constraint comes from differentiating one scalar network. The optimization step follows [Liu and Nocedal](https://doi.org/10.1007/BF01589116). Compare the [PyTorch gradient interface](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) with the [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) to distinguish the derivatives being evaluated.

[Previous · Cartesian forces](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md) · [Next · Molecular graphs](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.md)
