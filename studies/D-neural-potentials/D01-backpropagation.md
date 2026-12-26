# D01 · From a distorted molecule to one neural network update

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.md) · [Part D](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/README.md)

Pick a geometry of formaldehyde. We know its RHF energy, the molecule has only four nuclei, and there are just six interatomic distances. Even here, a network can assign different energies to two copies of the **same** calculation if we exchange the names of the hydrogens. We will build that exchange into the equation for the prediction. This choice will leave a visible factor of two in the derivative we use for learning.

Follow one geometry through the six distances, one hidden unit and one output. Then take the reverse path from a scalar loss to every adjustable number in the model. We will write both directions in NumPy, check the derivative against a numerical perturbation, copy the numbers into PyTorch and inspect the internal state of the optimizer. Only then will we run a complete fit.

## Reproduce the calculation

Select a CPU runtime and run the cells in order. This notebook is self-contained. Its loader verifies the SHA-256 digest of each input, using a local checkout when available and a pinned Git revision otherwise. Numerical results go to `runs/` in a checkout or to the current session directory in Colab. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [reference records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/forces) come from spherical RHF/6-31G* calculations with PySCF. The formaldehyde sample covers six vibrational modes in 16 batches with opposite displacements kept together. Batches 0–11 train, 12–13 validate and 14–15 test. The network in this chapter learns from energies only.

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

## 1 · The electronic calculation supplies the target

For fixed nuclei $R$ let $U(R)$ be the converged RHF total energy including nuclear repulsion. The atom sequence is C, O, H, H. The electronic state, charge, basis and composition stay fixed. We are approximating a local function on this one electronic surface. Every label has the form

$$
E_n=C_E[U(R_n)-U(R_0^{\mathrm{eq}})],
\qquad C_E=627.509474\ \mathrm{kcal\ mol^{-1}}/E_h.
$$

Here $R_0^{\mathrm{eq}}$ is the reference structure stored under `R0`. The first sampled geometry `R[0]` is a different object. Subtracting the same reference on every row changes the energy zero without changing forces. If we later mix compositions, we will need an explicit convention for comparing those zeros.

The four atoms have twelve Cartesian components and six vibrational degrees of freedom near the nonlinear equilibrium. In [Part B](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/B-potential-surfaces) the rigid scan varied two collective coordinates. A model can interpolate such a scan perfectly while having arbitrary curvature along a C–H stretch held fixed throughout. The present sample includes distortions of the other modes. Its sampling batches have already been assigned to training, validation and test. Only training labels will change weights. Only validation labels will select the epoch. We leave the final test comparison until after that selection.

```python
np.testing.assert_allclose(E, KCAL*(z["Eh"]-z["E0"]), atol=1e-8, rtol=0)
np.testing.assert_array_equal(train.astype(int)+valid+test, np.ones(len(R)))
ids = np.flatnonzero(train)
i0 = ids[0]
print("Train, validation, test:", len(ids), valid.sum(), test.sum())
print("First training geometry (Å)")
print(pd.DataFrame(R[i0], index=["C","O","H1","H2"], columns=list("xyz")).round(6))
print(f"U = {z['Eh'][i0]:.10f} Eh     E = {E[i0]:.6f} kcal/mol")
print("Harmonic wavenumbers (cm⁻¹)", z["freq"].round(1))
```

```text
Train, validation, test: 384 64 64
First training geometry (Å)
           x         y         z
C  -0.010307 -0.005933 -0.011441
O   1.189586  0.005057  0.002826
H1 -0.506379  0.891688  0.045738
H2 -0.615254 -0.901264  0.045738
U = -113.8608285227 Eh     E = 3.047650 kcal/mol
Harmonic wavenumbers (cm⁻¹) [1335.3 1382.6 1679.6 2030.3 3157.3 3229.7]
```

### Follow the distortion back to the Hessian

The [sampling calculation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/forces.py) expands the potential around the minimum. In mass-weighted coordinates the vibrational eigenvectors $L_j$ are orthonormal. Write their positive eigenvalues as $k_j$ and a displacement along each as $q_j$. Numerically use atomic mass units for $m_i$ and bohr for the Cartesian lengths entering this mass weighting. The harmonic energy in Hartree is $\sum_j k_j q_j^2/2$. A Cartesian component in Å follows from

$$
R_{ni\alpha}=R^{\mathrm{eq}}_{i\alpha}
+\frac{a_0}{\sqrt{m_i}}\sum_{j=1}^{6}q_{nj}L_{ji\alpha},
\qquad
q_{nj}=\frac{u_{nj}}{\sqrt{C_E k_j}}.
$$

Here $a_0$ is the number of Å per bohr and $u$ is a standard normal draw, with an implicit energy scale of 1 kcal/mol. The harmonic estimate becomes $\sum_j u_{nj}^2/2$ in kcal/mol, with expected value 3. The actual labels come from fresh SCF calculations, so opposite distortions can have different energies through odd anharmonic terms. Each of 16 batches contains 16 random draws and their 16 opposites. Splitting the two members of a pair would weaken the independence of the evaluation.

```python
dR = BOHR*np.einsum("nj,jac->nac", z["q"],z["modes"])/np.sqrt(z["mass"])[None,:,None]
np.testing.assert_allclose(R,z["R0"]+dR,atol=1e-12,rtol=0)
np.testing.assert_allclose(dR[::2],-dR[1::2],atol=1e-12,rtol=0)
np.testing.assert_array_equal(z["split"][::2],z["split"][1::2])
harmonic = .5*KCAL*(z["q"][train]**2*z["k"]).sum(1)
print("First pair, harmonic energies (kcal/mol)", harmonic[:2].round(5))
print("First pair, SCF energies (kcal/mol)", E[train][:2].round(5))
print("Training mean, harmonic and SCF", harmonic.mean().round(4), E[train].mean().round(4))
```

```text
First pair, harmonic energies (kcal/mol) [2.94981 2.94981]
First pair, SCF energies (kcal/mol) [3.04765 2.82125]
Training mean, harmonic and SCF 3.0464 3.041
```

### Watch a pair of normal displacements become two labels

Pick one training pair below. The molecule on the left shows the **equilibrium** bonds projected into the original plane. Arrows show five times the actual in-plane changes so a small motion is visible. The middle panel restores the missing information by plotting the signed out-of-plane displacement without magnification. The right panel locates both electronic energies on the same vertical line because the quadratic estimate is identical. A mirror image of the whole molecule would give equal energies by symmetry. Reversing a combined displacement can also exchange compression and extension, which generally have different energy costs.

```python
def inspect_pair(pair):
    a, b = 2*pair, 2*pair+1
    eq = z["R0"]
    fig,(ax,bx,cx) = plt.subplots(1,3,figsize=(12,3.65),layout="constrained")
    labels = ["C","O","H₁","H₂"]
    for j in (1,2,3):
        ax.plot(*eq[[0,j],:2].T,c="#b3bcc6",lw=2,zorder=0)
    ax.scatter(*eq[:,:2].T,color=ink,s=[90,90,45,45])
    for atom, point in zip(labels,eq):
        ax.annotate(atom,point[:2],xytext=(-4,8),textcoords="offset points")
    bx.axhline(0,c=ink,lw=.8)
    lim = 1.08 * max(harmonic.max(),E[train].max())
    cx.plot([0,lim],[0,lim],"--",color=ink,alpha=.65)
    cx.scatter(harmonic,E[train],s=10,c="#b3bcc6",alpha=.45)
    for idx, col, side in [(a,teal,-1),(b,orange,1)]:
        ax.quiver(*eq[:,:2].T,*(5*dR[idx,:,:2]).T,angles="xy",scale_units="xy",
                  scale=1,color=col,width=.009,zorder=4)
        bx.bar(np.arange(4)+side*.17,dR[idx,:,2],width=.33,color=col,label=f"Row {idx}")
        cx.scatter(harmonic[idx],E[idx],color=col,edgecolor="white",s=78,zorder=3)
    ax.set(aspect="equal",xlim=(-1.55,1.96),ylim=(-1.92,1.92),
           xlabel="x (Å)",ylabel="y (Å)",title="In-plane motion × 5")
    bx.set(xticks=np.arange(4),xticklabels=labels,ylabel="Δz (Å)",title="Out of plane")
    bx.margins(y=.33)
    bx.legend(frameon=False,ncol=2,loc="upper center",fontsize=8)
    cx.set(xlim=(0,lim),ylim=(0,lim),xlabel="Harmonic (kcal/mol)",ylabel="RHF (kcal/mol)",
           title=f"Energy gap {abs(E[a]-E[b]):.3f} kcal/mol")
    plt.show()

pair0 = int(np.argmax(abs(E[train][::2]-E[train][1::2])))
inspect_pair(pair0)
pair_panel = widgets.interactive(inspect_pair,
    pair=widgets.IntSlider(value=pair0,min=0,max=len(ids)//2-1,description="Pair",continuous_update=False))
display(pair_panel)
```

![D01-backpropagation · result 1](figures/D01-backpropagation-1.png)

The static view selects the largest gap among training pairs to make anharmonicity visible. Moving the slider samples other pairs. The two electronic energies come from two calculations on a single molecule. For this reason a model evaluated on these records measures transfer to new geometries of formaldehyde.

## 2 · Count a geometry once, even when it has two descriptions

Write the six distances $d_p=\Vert R_i-R_j\Vert_2$ in a fixed order $p=(01,02,03,12,13,23)$. Subtracting positions removes a translation. Applying any orthogonal matrix $Q$ leaves a squared length unchanged because $Q^\mathsf{T}Q=I$. This also imposes reflection symmetry, appropriate here for scalar energies in the absence of an external chiral environment. A signed out-of-plane displacement and its mirror can share the same energy while their forces reflect.

An exchange of the hydrogen indices sends the distance vector to $Pd$, where the permutation $P$ exchanges slots 1 and 2, and slots 3 and 4 in zero-based indexing. Consider an arbitrary scalar network $g$. Average the two outputs,

$$
f(d)=\tfrac12[g(d)+g(Pd)].
$$

Because $P^2=I$, $f(Pd)=f(d)$ at **every** parameter value. Averaging the inputs instead would discard information. Two C–H bonds of lengths 1.10 and 1.10 Å have the same mean as 1.05 and 1.15 Å, but the latter can carry a substantial antisymmetric stretch. The nonlinear transformation should see each description before the averaging. This small symmetry group makes direct enumeration cheap. For a large molecule with many equivalent atoms the number of permutations grows rapidly.

Create a tensor whose axes mean geometry, description and distance. One geometry has two descriptions and **one** energy. The loss will give it one vote.

```python
left, right = np.triu_indices(4, k=1)
swap = np.array([0,2,1,4,3,5])
names = ["CO","CH1","CH2","OH1","OH2","H1H2"]
def distances(r):
    return np.linalg.norm(r[:,left] - r[:,right], axis=-1)

d = distances(R)
D = np.stack([d, d[:,swap]], axis=1)
np.testing.assert_allclose(distances(R[:,[0,1,3,2]]), D[:,1])
print("Input shape", D.shape)
print(pd.DataFrame(D[i0], index=["Original","Exchanged"], columns=names).round(6))
```

```text
Input shape (512, 2, 6)
                 CO       CH1       CH2       OH1       OH2      H1H2
Original   1.200028  1.027171  1.082058  1.914223  2.020076  1.796255
Exchanged  1.200028  1.082058  1.027171  2.020076  1.914223  1.796255
```

### Work in units appropriate to the fluctuations

For each slot $p$ use the training mean $\mu_p$ and population standard deviation $s_p$ over both descriptions. Let $\bar E$ and $s_E$ be the analogous statistics of the training energies, each counted once. Define dimensionless coordinates, targets and a transformation back into chemical units,

$$
X_{nap}=\frac{D_{nap}-\mu_p}{s_p},
\qquad y_n=\frac{E_n-\bar E}{s_E},
\qquad \widehat E_n=\bar E+s_E\widehat y_n .
$$

Pooling both descriptions enforces matching scales for the two C–H slots and for the two O–H slots. The distance fluctuations can be small compared with their means. Scaling them first prevents a layer from spending much of its dynamic range representing a constant background. The learned model includes **all four** preprocessing quantities. Recomputing any of them on a new batch would change the function.

A useful baseline now costs no optimization. Differentiating the training mean squared error of a constant predictor $c$ gives $2(c-\bar E)$. The minimum is the training mean, or zero in scaled units.

```python
mu, sd = D[train].mean((0,1)), D[train].std((0,1))
e0, es = E[train].mean(), E[train].std()
assert min(sd.min(), es) > 0
X, y = (D-mu)/sd, (E-e0)/es
np.testing.assert_allclose(X[train].mean((0,1)), 0, atol=1e-12)
np.testing.assert_allclose(X[:,0,swap], X[:,1], atol=1e-12)
print(pd.DataFrame([mu,sd,X[i0,0]], index=["Mean (Å)","SD (Å)","Scaled row"],
                   columns=names).round(5))
print(f"Training mean {e0:.5f}, SD {es:.5f} kcal/mol")
```

```text
                 CO      CH1      CH2      OH1      OH2     H1H2
Mean (Å)    1.18456  1.09539  1.09539  1.99365  1.99365  1.85067
SD (Å)      0.02118  0.03568  0.03568  0.05047  0.05047  0.06688
Scaled row  0.73054 -1.91195 -0.37359 -1.57359  0.52356 -0.81369
Training mean 3.04096, SD 1.80790 kcal/mol
```

## 3 · Build a network small enough to audit

A hidden unit forms a weighted sum of all six inputs and adds an offset. The activation $\tanh z=(e^{2z}-1)/(e^{2z}+1)$ bends that affine function smoothly. The final layer linearly combines those responses. For $H$ hidden units, with $a$ indexing the two descriptions,

$$
Z_{nah}=\sum_{p=1}^{6}X_{nap}W_{ph}+b_h,
\qquad A_{nah}=\tanh Z_{nah},
$$

$$
q_{na}=\sum_{h=1}^{H}A_{nah}v_h+c,
\qquad \widehat y_n=\tfrac12\sum_{a=1}^{2}q_{na}.
$$

Dropping the activation would collapse the layers into one affine map with weight $Wv$ and intercept $b^\mathsf{T}v+c$. Another subtle restriction occurs if every hidden bias is **fixed** at zero. Subtract $c$ and the whole network is then odd under reversal of all scaled features. A harmonic energy along a normal mode has a leading even term. Independent, trainable biases let the units place their bends away from the origin. A reversal of all scaled distances is an algebraic probe of the function class and need not correspond to a realizable geometry.

For a mini-batch of $B$ geometries the shapes are

| Object | Shape | Meaning of the rightmost axis |
|---|---|---|
| $X$ | $(B,2,6)$ | distances |
| $W,b$ | $(6,H),(H,)$ | hidden units |
| $Z,A$ | $(B,2,H)$ | hidden units |
| $v,c$ | $(H,),(1,)$ | output weights and shared offset |
| $q,\widehat y$ | $(B,2),(B,)$ | descriptions, then a vector of molecular predictions |

The number of adjustable scalars is $6H+H+H+1$. Reusing the same weights on both descriptions doubles part of the computation while leaving that count unchanged.

### Put the initial weights on a sensible scale

For independent, centered unit-variance inputs and independent centered weights, a sum over $p$ inputs has variance approximately $p\ \mathrm{Var}(W)$. In the reverse pass a sum over $h$ outputs instead suggests $h\ \mathrm{Var}(W)$. The [Glorot–Bengio initialization](https://proceedings.mlr.press/v9/glorot10a.html) takes the average width as the compromise, giving $\mathrm{Var}(W)=2/(p+h)$. A uniform draw from $[-u,u]$ has variance $u^2/3$, hence $u=\sqrt{6/(p+h)}$. Correlated bond distances violate the independence assumption. We will inspect the actual preactivations. The small normal draws for the hidden biases are a separate choice.

```python
def initialize():
    rng = np.random.default_rng(1729)
    H = 48
    def draw(p,h):
        u = np.sqrt(6/(p+h))
        return rng.uniform(-u, u, (p,h))
    return draw(6,H), rng.normal(0,.25,H), draw(H,1)[:,0], np.zeros(1)

def forward(x, params):
    W,b,v,c = params
    zeta = x @ W + b
    a = np.tanh(zeta)
    q = a @ v + c
    return q.mean(axis=1), (zeta,a,q)

initial = initialize()
W,b,v,c = initial
rows = ids[:8]
xb, yb = X[rows], y[rows]
pred, (Z,A,q) = forward(xb, initial)
pieces = xb[0,0]*W[:,0]
np.testing.assert_allclose(pieces.sum()+b[0], Z[0,0,0])
print("Parameter count", sum(p.size for p in initial))
print(pd.DataFrame({"x":xb[0,0],"W[:,0]":W[:,0],"product":pieces}, index=names).round(5))
print(f"Sum {pieces.sum():+.5f} + bias {b[0]:+.5f} gives z {Z[0,0,0]:+.5f}")
print(f"tanh(z) = {A[0,0,0]:+.5f}, contribution to q = {A[0,0,0]*v[0]:+.5f}")
print("Two raw predictions", q[0].round(5), "mean", round(pred[0],5))
print(f"Initial prediction {e0+es*pred[0]:.5f}, reference {E[i0]:.5f} kcal/mol")
print("Fraction with |z| > 2 on this batch", np.mean(np.abs(Z)>2).round(4))
```

```text
Parameter count 385
            x   W[:,0]  product
CO    0.73054 -0.31284 -0.22854
CH1  -1.91195 -0.28107  0.53739
CH2  -0.37359  0.11938 -0.04460
OH1  -1.57359 -0.05395  0.08489
OH2   0.52356  0.14085  0.07375
H1H2 -0.81369  0.32472 -0.26422
Sum +0.15867 + bias -0.25791 gives z -0.09924
tanh(z) = -0.09892, contribution to q = +0.02834
Two raw predictions [0.66995 0.50205] mean 0.586
Initial prediction 4.10039, reference 3.04765 kcal/mol
Fraction with |z| > 2 on this batch 0.0
```

## 4 · Differentiate one loss with respect to 385 parameters

Define $r_n=\widehat y_n-y_n$ and use the mean of the squared **molecular** residuals,

$$
L=\frac{1}{B}\sum_{n=1}^B r_n^2,\qquad
\frac{\partial L}{\partial\widehat y_n}=\frac{2r_n}{B},
\qquad
\delta_{na}=\frac{\partial L}{\partial q_{na}}=\frac{2r_n}{2B}.
$$

One factor of two comes from differentiating the square, the other from averaging two outputs. They happen to cancel here. In a group with $K$ descriptions the last denominator would be $KB$. Squaring **before** averaging changes the objective. The mean of $(q_{na}-y_n)^2$ over descriptions equals $r_n^2$ plus the variance of the individual predictions. The added term penalizes disagreement between two internal numbers even when their mean is exact.

A shared weight receives a contribution from every use. Since $\partial q_{na}/\partial v_h=A_{nah}$ and $\partial q_{na}/\partial c=1$,

$$
\frac{\partial L}{\partial v_h}=\sum_{na}\delta_{na}A_{nah},
\qquad \frac{\partial L}{\partial c}=\sum_{na}\delta_{na}.
$$

Differentiate the exponential ratio above to obtain $4e^{2z}/(1+e^{2z})^2=1-\tanh^2 z$. Reuse the stored activation to follow the output derivative back to the preactivation,

$$
T_{nah}=\frac{\partial L}{\partial Z_{nah}}
=\delta_{na}v_h(1-A_{nah}^2).
$$

Large positive or negative $Z$ puts $A$ close to a plateau at $+1$ or $-1$. That path then carries little derivative. Finally, $\partial Z_{nah}/\partial W_{ph}=X_{nap}$ gives

$$
\frac{\partial L}{\partial W_{ph}}=\sum_{na}X_{nap}T_{nah},
\qquad \frac{\partial L}{\partial b_h}=\sum_{na}T_{nah}.
$$

This reuse of local derivatives on a reverse traversal is [backpropagation](https://doi.org/10.1038/323533a0). In `einsum` the letters to the right of the arrow survive. The two leading axes disappear from every parameter derivative.

```python
def loss_grad(x, target, params):
    W,b,v,c = params
    p, (_,a,q) = forward(x,params)
    assert p.shape == target.shape  # (B,1) minus (B,) would give (B,B)
    r = p-target
    delta = np.broadcast_to((2*r/len(x)/x.shape[1])[:,None], q.shape)
    T = delta[:,:,None]*v*(1-a*a)
    grad = (np.einsum("nap,nah->ph", x,T), T.sum((0,1)),
            np.einsum("na,nah->h", delta,a), np.array([delta.sum()]))
    return np.mean(r*r), grad

L, g = loss_grad(xb, yb, initial)
term = xb[:,:,0] * (pred-yb)[:,None]/len(xb) * v[0] * (1-A[:,:,0]**2)
print("Contributions to dL/dW[0,0], two per molecule")
print(term.round(6))
np.testing.assert_allclose(term.sum(), g[0][0,0])
print(f"Sum {term.sum():+.7f}, matrix calculation {g[0][0,0]:+.7f}")
print("Gradient shapes", [u.shape for u in g])
```

```text
Contributions to dL/dW[0,0], two per molecule
[[-0.015086 -0.005267]
 [-0.009477 -0.007576]
 [ 0.02228   0.017318]
 [-0.006325 -0.006701]
 [ 0.027887  0.029237]
 [-0.028588 -0.016914]
 [-0.010149 -0.007052]
 [ 0.017329  0.018072]]
Sum +0.0189882, matrix calculation +0.0189882
Gradient shapes [(6, 48), (48,), (48,), (1,)]
```

### An independent numerical check

Hold all weights except one fixed and change that one by $\pm h$. In the Taylor series of the two losses the even powers cancel on subtraction. Dividing by $2h$ leaves the derivative plus an error of order $h^2$. Here we can afford to perturb **every parameter**. This calculation takes 770 forward evaluations on eight geometries. A single reverse pass produces the entire gradient.

```python
def numerical_grad(x,target,params,h=1e-5):
    trial = tuple(t.copy() for t in params)
    def objective():
        return np.mean((forward(x,trial)[0]-target)**2)
    results = []
    for part in trial:
        col = np.empty_like(part)
        for k in np.ndindex(part.shape):
            old = part[k]
            part[k] = old+h
            plus = objective()
            part[k] = old-h
            minus = objective()
            part[k] = old
            col[k] = (plus-minus)/(2*h)
        results.append(col)
    return results

for name, manual, fd in zip("Wbvc",g,numerical_grad(xb,yb,initial)):
    print(name, "max absolute discrepancy", f"{np.max(abs(manual-fd)):.2e}")
    np.testing.assert_allclose(manual,fd,atol=1e-8,rtol=1e-7)
```

```text
W max absolute discrepancy 1.80e-11
b max absolute discrepancy 2.27e-11
v max absolute discrepancy 1.22e-11
c max absolute discrepancy 7.55e-12
```

## 5 · Move a weight, then let PyTorch repeat the entire calculation

Ordinary gradient descent updates a parameter vector by $-\eta\nabla L$. Its first-order change in loss is $-\eta\Vert\nabla L\Vert^2$. Higher derivatives matter at finite $\eta$, and the sign of the change on a **different** batch is unrestricted. Apply the update simultaneously to all four arrays, using derivatives evaluated at the same point.

```python
sgd = tuple(p-.01*u for p,u in zip(initial,g))
print("W[0,0] before and after", W[0,0], sgd[0][0,0])
print("Predicted loss after step (linearization)", L-.01*sum((u*u).sum() for u in g))
print("Loss before and after", L, loss_grad(xb,yb,sgd)[0])
```

```text
W[0,0] before and after -0.31283864692988794 -0.31302852915690293
Predicted loss after step (linearization) 0.8026579317052077
Loss before and after 0.9190648688752503 0.8072391595199195
```

The [PyTorch linear layer](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html) implements $xA^\mathsf{T}+b$, storing the **output** index first. Our $W$ stores that index last. The first weight must be copied transposed. The second is a row with shape $(1,H)$. We use double precision throughout so a layout or reduction error cannot hide behind single-precision roundoff.

`torch.no_grad()` suppresses construction of a differentiation graph while copying numerical values. The copied parameters still require gradients during the forward pass. Applying each layer to the last axis preserves both leading axes. `squeeze(-1)` removes only the size-one energy axis, which matters if the batch itself has length one. Calling `backward()` accumulates derivatives into parameter buffers. A new batch must start with those buffers cleared.

```python
def build_net(params):
    W,b,v,c = params
    net = nn.Sequential(nn.Linear(6,len(b)), nn.Tanh(), nn.Linear(len(b),1))
    with torch.no_grad():
        for target, source in zip(net.parameters(), (W.T,b,v[None,:],c)):
            target.copy_(torch.as_tensor(source))
    return net

def predict(net,x):
    return net(x).squeeze(-1).mean(dim=1)

net = build_net(initial)
tx, ty = torch.as_tensor(X), torch.as_tensor(y)
p = predict(net,tx[rows])
torch_loss = (p-ty[rows]).square().mean()
torch_loss.backward()
np.testing.assert_allclose(p.detach().numpy(), pred, atol=1e-12, rtol=0)
ordered_g = (g[0].T, g[1], g[2][None,:], g[3])
for (key,param), u in zip(net.named_parameters(),ordered_g):
    print(key, tuple(param.shape), param.dtype, "max |Δ|",
          f"{np.max(abs(param.grad.numpy()-u)):.2e}")
    np.testing.assert_allclose(param.grad.numpy(), u, atol=1e-12, rtol=0)
```

```text
0.weight (48, 6) torch.float64 max |Δ| 8.33e-17
0.bias (48,) torch.float64 max |Δ| 1.67e-16
2.weight (1, 48) torch.float64 max |Δ| 2.22e-16
2.bias (1,) torch.float64 max |Δ| 0.00e+00
```

## 6 · Read the optimizer state

Use [Adam](https://arxiv.org/abs/1412.6980) for the full training run. At update $t$ let $g_t$ be the batch gradient of one scalar parameter $\theta$. Track an exponentially weighted average and an uncentered second moment, both initially zero,

$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,
\qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2 .
$$

Here $v_t$ denotes an optimizer statistic, separate from the vector of output weights. For constant expected gradient $g$, expanding the recurrence gives $g(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^j=g(1-\beta_1^t)$ in expectation. The same geometric series holds for a stationary second moment. Divide out the zero-initialization factors,

$$
\theta_t=\theta_{t-1}
-\eta\frac{m_t/(1-\beta_1^t)}
{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

At step one this simplifies to a displacement of $-\eta g_1/(|g_1|+\epsilon)$. The scale can be close to one learning rate even for a small gradient. Match this calculation to [Adam's implementation](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/adam.py) and inspect two buffers on the first layer.

```python
lr, beta1, beta2, eps = .006, .9, .999, 1e-8
demo = torch.optim.Adam(net.parameters(), lr=lr, betas=(beta1,beta2), eps=eps)
demo.step()  # consumes gradients left by backward
for param, old, grad in zip(net.parameters(), (W.T,b,v[None,:],c), ordered_g):
    expected = old-lr*grad/(abs(grad)+eps)
    np.testing.assert_allclose(param.detach().numpy(), expected, atol=1e-12, rtol=0)
state = demo.state[net[0].weight]
for key, expected in [("exp_avg",(1-beta1)*g[0].T), ("exp_avg_sq",(1-beta2)*g[0].T**2)]:
    np.testing.assert_allclose(state[key].numpy(), expected, atol=1e-12, rtol=0)
    print(key, "[0,0]", state[key][0,0].item())
print("Optimizer step", int(state["step"].item()))
```

```text
exp_avg [0,0] 0.001898822270149772
exp_avg_sq [0,0] 3.6055260136167385e-07
Optimizer step 1
```

## 7 · Choose an epoch using a different sampling batch

Restart from the same initial parameters and a fresh optimizer. The eight-geometry demonstration has no effect on training. Each epoch shuffles the training indices once, then consumes consecutive batches of 64. We preselect 500 epochs, width 48, learning rate 0.006, the Adam defaults above and one shuffle seed. The only search is over the checkpoint epoch. Compare all epochs with the same validation root mean squared error in kcal/mol,

$$
\mathrm{RMSE}_S=s_E\sqrt{\frac{1}{|S|}\sum_{n\in S}(\widehat y_n-y_n)^2}.
$$

We score both subsets after the last weight update of each epoch. Averaging mini-batch losses recorded *during* training would mix different parameter vectors. `eval()` sets evaluation behavior for layers such as dropout. This particular model has none. `no_grad()` avoids saving the derivative graph during scoring. We clone each checkpoint because a shallow state dictionary can continue to share storage with the live model.

```python
net = build_net(initial)
opt = torch.optim.Adam(net.parameters(), lr=.006)
rng = np.random.default_rng(2718)
curves, checkpoints = [], []
for epoch in range(1,501):
    net.train()
    order = rng.permutation(ids)
    for j in range(0,len(order),64):
        ix = order[j:j+64]
        opt.zero_grad(set_to_none=True)
        loss = (predict(net,tx[ix])-ty[ix]).square().mean()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        rmse = [es*(predict(net,tx[m])-ty[m]).square().mean().sqrt().item()
                for m in (train,valid)]
    curves.append([epoch,*rmse])
    checkpoints.append({k:t.detach().clone() for k,t in net.state_dict().items()})

history = pd.DataFrame(curves, columns=["epoch","training_rmse","validation_rmse"])
best = int(history.validation_rmse.argmin())
net.load_state_dict(checkpoints[best])
print(history.iloc[[0,9,99,best,-1]].round(5).to_string(index=False))
print("Selected epoch", best+1)
history.to_csv(OUT/"D01-learning.csv",index=False)
```

```text
 epoch  training_rmse  validation_rmse
     1        1.82176          1.63316
    10        1.62397          1.42733
   100        0.29542          0.27695
   490        0.06424          0.08882
   500        0.09126          0.11106
Selected epoch 490
```

The first training row illustrates the distinction between learning a number and moving an individual weight. Its reference energy is 3.04765 kcal/mol, almost the training mean. The initial network instead predicts about 4.10039. Even the sign of the update to the first weight depends on all eight geometries in the demonstration batch.

### Watch predictions move during fitting

Move the epoch cursor. The left panel compares training and validation RMSE. The right panel shows **all** validation geometries at the cursor, with the chosen row encircled. A low pooled error can coexist with a conspicuous miss at the upper end of the energy range. The viewer works from detached predictions so moving the cursor leaves the selected network untouched.

```python
def validation_movie(states):
    viewer = build_net(initial)
    frames = []
    with torch.no_grad():
        for state_dict in states:
            viewer.load_state_dict(state_dict)
            frames.append(e0+es*predict(viewer,tx[valid]).numpy())
    return np.stack(frames)

movie = validation_movie(checkpoints)
val_rows = np.flatnonzero(valid)
def training_view(epoch=100, row=0):
    fig,(a,b) = plt.subplots(1,2,figsize=(11.2,3.9),layout="constrained")
    for col,label,color in [("training_rmse","Training",teal),
                            ("validation_rmse","Validation",orange)]:
        a.semilogy(history.epoch,history[col],color=color,label=label,lw=1.25)
    a.axvline(best+1,color=ink,ls="--",lw=1,label="Selected")
    a.axvline(epoch,color=ink,lw=1.2)
    a.set(xlabel="Epoch",ylabel="RMSE (kcal/mol)",title=f"Checkpoint {epoch}")
    a.legend(frameon=False)
    ref, guess = E[valid], movie[epoch-1]
    limits = [min(ref.min(),movie.min())-.25, max(ref.max(),movie.max())+.25]
    b.plot(limits,limits,ls=":",color=ink)
    b.scatter(ref,guess,s=24,color=teal,alpha=.7)
    b.scatter(ref[row],guess[row],s=130,facecolors="none",edgecolors=orange,lw=2)
    b.set(xlim=limits,ylim=limits,aspect="equal",
          title=f"Row {val_rows[row]}   ·   residual {guess[row]-ref[row]:+.3f}",
          xlabel="RHF (kcal/mol)",ylabel="Network (kcal/mol)")
    plt.show()

training_view()
```

![D01-backpropagation · result 2](figures/D01-backpropagation-2.png)

```python
training_panel = widgets.interactive(training_view,
    epoch=widgets.IntSlider(min=1,max=len(movie),value=100,description="Epoch",continuous_update=False),
    row=widgets.IntSlider(min=0,max=len(val_rows)-1,value=0,description="Val. index",continuous_update=False))
display(training_panel)
```

## 8 · Evaluate the selected function and test an exact symmetry

A model with 385 parameters for 384 training geometries might interpolate a training set. That count alone tells us little about performance elsewhere. Compare the restored checkpoint with the constant predictor on untouched batches from the same sampling procedure. Report both the root mean square, sensitive to rare large misses, and the mean absolute error $\sum_n|r_n|/B$ in chemical units. Also evaluate the two unsymmetrized predictions separately. Their difference measures a dependence on hydrogen labeling that the output average removes exactly.

```python
with torch.no_grad():
    yhat = e0+es*predict(net,tx).numpy()
    raw = e0+es*net(tx).squeeze(-1).numpy()
    flip = e0+es*predict(net,tx.flip(1)).numpy()
np.testing.assert_allclose(flip,yhat,atol=1e-11,rtol=0)
np.testing.assert_allclose(yhat[valid],movie[best],atol=1e-10,rtol=0)
print("Largest test discrepancy between raw views (kcal/mol)",
      round(abs(raw[test,0]-raw[test,1]).max(),5))
for label, values in [("Training mean", np.full(len(E),e0)), ("MLP",yhat)]:
    diff = values[test]-E[test]
    print(label, "test MAE / RMSE (kcal/mol)",
          np.round([np.mean(abs(diff)), np.mean(diff**2)**.5],5))
predictions = pd.DataFrame(dict(row=np.arange(len(E)), batch=z["batch"], split=z["split"],
    reference_kcal_mol=E, prediction_kcal_mol=yhat, residual_kcal_mol=yhat-E,
    original_view=raw[:,0], exchanged_view=raw[:,1], epoch=best+1))
predictions.to_csv(OUT/"D01-energies.csv", index=False)
print(predictions[test].groupby("batch").residual_kcal_mol.agg(["count","mean","std"]).round(5))
```

```text
Largest test discrepancy between raw views (kcal/mol) 2.57118
Training mean test MAE / RMSE (kcal/mol) [1.57205 1.96919]
MLP test MAE / RMSE (kcal/mol) [0.09051 0.15669]
       count     mean      std
batch
14        32 -0.04293  0.18394
15        32 -0.01147  0.12173
```

In the reference run the validation minimum occurred at epoch 490. On the 64 test geometries the RMSE fell from about 1.97 kcal/mol for the constant predictor to 0.157 kcal/mol for the network. Its mean absolute error was about 0.091 kcal/mol. The two raw descriptions could disagree by **2.57 kcal/mol** before averaging. This large discrepancy is consistent with fitting their mean. It would be a serious implementation error to deploy just one description at prediction time. The selected epoch and last digits can vary across numerical environments.

The test has only two independent sampling batches and includes paired distortions. It measures interpolation under a particular local sampling rule. It tells us little about large-amplitude dissociation or a new electronic state. The output at just one coordinate can be accurate even if the slope nearby has the wrong sign. [D02](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md) reconstructs the same network and sends the derivative all the way to the nuclear positions.

A transfer to ethanol would still use the loss derivative, bias correction and checkpoint procedure. It would require another descriptor and another fit. Nine nuclei generate 36 distances. Feeding just the first six to this model would quietly assign the wrong chemical meanings to the slots. [D04](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.md) replaces molecule-specific slots with a graph and shared local transformations.

## References and code to follow

- The [electronic-structure and sampling script](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/forces.py) specifies the Hessian, groups and SCF settings.
- Rumelhart, Hinton and Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0), *Nature* **323** (1986), 533–536. Trace the local derivative at the hidden units.
- Glorot and Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html), AISTATS (2010). Compare the assumptions behind forward and backward variance propagation.
- Kingma and Ba, [Adam](https://arxiv.org/abs/1412.6980), ICLR (2015). Compare Algorithm 1 to the [PyTorch 2.9 optimizer source](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/adam.py) and the [linear layer source](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/nn/modules/linear.py).

[Part B · Potential surfaces](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/B-potential-surfaces) · [Next · Cartesian forces](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md)
