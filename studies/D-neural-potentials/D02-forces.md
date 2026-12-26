# D02 · Follow an energy derivative to the Cartesian forces

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.md) · [Part D](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/README.md)

Move the oxygen of formaldehyde by one ten-thousandth of an ångström. The electronic calculation and an energy network each predict an energy change. We can also get a force from each model without displacing the atom at all. These four routes let us separate an incorrect derivative from an inaccurate potential.

We will check the quantum labels against 24 additional electronic calculations, rebuild the energy-only neural network, derive its complete Cartesian derivative on paper and implement that derivative twice. At the end we will turn the same chain rule sideways. A rotation of ethanol's hydroxyl group turns a force vector into a torque.

## Reproduce the calculation

Select a CPU runtime and run the cells in order. This notebook is self-contained. Its loader verifies the SHA-256 digest of each input, using a local checkout when available and a pinned Git revision otherwise. Numerical results go to `runs/` in a checkout or to the current session directory in Colab. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [reference records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/forces) come from spherical RHF/6-31G* calculations with PySCF. The formaldehyde sample covers six vibrational modes in 16 batches with opposite displacements kept together. Batches 0–11 train, 12–13 validate and 14–15 test. We also use the 24 ethanol geometries for an independent torsional check.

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

## 1 · The sign and size of the reference force

Label the atoms $i=0,1,2,3$ in C, O, H, H order. A small Cartesian displacement $\mathrm dR$ changes the energy to first order by

$$
\mathrm dE=\sum_{i,\alpha}
\frac{\partial E}{\partial R_{i\alpha}}\mathrm dR_{i\alpha}
=-\sum_i F_i\cdot\mathrm dR_i.
$$

Choosing $\mathrm dR_i$ parallel to $F_i$ lowers the energy to first order whenever the force is nonzero. This fixes the minus sign. In the [quantum calculation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/forces.py) `mf.nuc_grad_method().kernel()` returns **positive energy derivatives** in Hartree per bohr. The stored `G` array retains this convention. For positions specified in Å,

$$
R^{\mathrm{bohr}}=\frac{R^{\text{Å}}}{a_0},
\qquad E=C_E(U-U_0),
\qquad F=-\frac{C_E}{a_0}G .
$$

Here $a_0$ has units Å/bohr and $C_E$ has units kcal/mol per Hartree. Dividing by the small length of one bohr makes the derivative per ångström **larger**. A constant $U_0$ drops out. Omitting the minus sign would reverse every acceleration in a trajectory.

```python
atoms = ["C","O","H1","H2"]
axes = ["x","y","z"]
G = z["G"]
np.testing.assert_allclose(F, -KCAL/BOHR*G, rtol=1e-12)
print("Oxygen x-gradient at row 0 (Eh/bohr)", G[0,1,0])
print("Oxygen x-force (kcal/mol/Å)", F[0,1,0])
print(pd.DataFrame(F[0], index=atoms, columns=axes).round(6))
print("Net force", F[0].sum(axis=0).round(8))
```

```text
Oxygen x-gradient at row 0 (Eh/bohr) 0.023162303822985564
Oxygen x-force (kcal/mol/Å) -27.46634735709956
            x          y          z
C   63.571272 -28.744327  18.384961
O  -27.466347 -13.243269  -7.265501
H1 -37.791156  51.040570  -4.274431
H2   1.686231  -9.052975  -6.845030
Net force [-0.  0. -0.]
```

### Where the electronic derivative came from

For closed-shell RHF in real atomic orbitals let $C_o$ contain the occupied MO columns, let $\epsilon_o$ be their diagonal energy matrix and let $S$ be the overlap. Define the density and energy-weighted density

$$
P=2 C_o C_o^\mathsf{T},\qquad
W_{\mathrm{occ}}=2 C_o \epsilon_o C_o^\mathsf{T}.
$$

The electronic plus nuclear energy can be written $U=\mathrm{Tr}(Ph)+\tfrac12\mathrm{Tr}[P V(P)]+U_{\mathrm{nuc}}$, where $V(P)=J(P)-K(P)/2$. At self-consistency the orbitals are stationary subject to $C_o^\mathsf{T} S C_o=I$. Subtract $2\ \mathrm{Tr}[\epsilon_o(C_o^\mathsf{T} S C_o-I)]$ from $U$ to form a stationary Lagrangian. Its value equals $U$ at the constrained solution. Along a smooth branch of converged solutions, the terms multiplying the derivatives of the variational parameters vanish by stationarity. Taking the remaining explicit derivative with respect to one nuclear coordinate $\xi$ gives

$$
\frac{\mathrm d U}{\mathrm d \xi}=
\mathrm{Tr}(P h^{\xi})+\tfrac12\mathrm{Tr}[P V^{\xi}(P)]
-\mathrm{Tr}(W_{\mathrm{occ}}S^{\xi})+U_{\mathrm{nuc}}^{\xi}.
$$

The superscripts on the first two matrices mean derivatives of the integrals with $P$ held fixed in the atomic basis. These derivatives include motion of the basis functions attached to the nuclei. The overlap term accounts for the moving orthonormality constraint. This is why simply differentiating the nuclear attraction operator would miss part of the force. See [Pulay's treatment of molecular gradients](https://doi.org/10.1080/00268976900100941).

In [PySCF's RHF gradient code](https://github.com/pyscf/pyscf/blob/v2.12.1/pyscf/grad/rhf.py), trace `dm0`, `dme0`, `hcore_deriv`, `vhf` and `s1` in `grad_elec`. The implementation exploits equivalent derivatives on bra and ket functions. Some array contractions carry a factor of two because the integral derivative is evaluated on only one side. `grad_nuc` supplies the last term. An unconverged SCF or an orbital solution that switches branches between displacements can spoil a numerical gradient check.

### Displace every Cartesian component independently

For any one coordinate $x$ in Å, subtract the Taylor expansions at $x+h$ and $x-h$,

$$
U(x+h)-U(x-h)=2hU'(x)+\frac{h^3}{3}U'''(x)+O(h^5).
$$

Multiplication by $-C_E/(2h)$ gives the force in kcal/mol/Å with a leading discretization error proportional to $h^2$. **No bohr conversion** enters this expression because $h$ was already measured in Å. The stored `fdEh[i,α,0]` and `fdEh[i,α,1]` are independent total SCF energies at the minus and plus displacements from row 0. Their difference is tiny relative to either total.

```python
h = float(z["step"])
minus, plus = z["fdEh"][...,0], z["fdEh"][...,1]
F_fd = -KCAL*(plus-minus)/(2*h)
print(f"O x minus / plus (Eh)   {minus[1,0]:.12f}   {plus[1,0]:.12f}")
print(f"Step {h:.1e} Å   finite difference {F_fd[1,0]:+.7f} kcal/mol/Å")
for label, candidate in [("Converted force", F[0]), ("Wrong sign", -F[0]),
                         ("Omit length conversion", -KCAL*G[0])]:
    print(label, "max |error| (kcal/mol/Å)", f"{abs(candidate-F_fd).max():.3e}")
np.testing.assert_allclose(F_fd, F[0], atol=3e-4, rtol=0)
```

```text
O x minus / plus (Eh)   -113.860832881833   -113.860824127756
Step 1.0e-04 Å   finite difference -27.4663295 kcal/mol/Å
Converted force max |error| (kcal/mol/Å) 1.289e-04
Wrong sign max |error| (kcal/mol/Å) 1.271e+02
Omit length conversion max |error| (kcal/mol/Å) 2.993e+01
```

## 2 · Reconstruct the energy-only surface

Rebuild [D01's network](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.md) here so this experiment starts in a clean runtime. The next cell reconstructs the training loop. For each geometry measure six distances, construct both hydrogen descriptions, center and scale using training data, then fit a common linear–tanh–linear network. Average the two scalar predictions before squaring the molecular residual. Two independent validation batches determine the checkpoint. No part of the loss sees an electronic gradient.

The tensors have shapes $(N,2,6)$ for features and $(N,)$ for scaled energies. A linear layer acts on the final axis. With $H=48$ hidden units the intermediate shape is $(N,2,H)$. Use PyTorch double precision and one CPU thread as in D01.

```python
left, right = np.triu_indices(4,k=1)
swap = np.array([0,2,1,4,3,5])
d = np.linalg.norm(R[:,left]-R[:,right],axis=-1)
D = np.stack([d,d[:,swap]],axis=1)
mu, sd = D[train].mean((0,1)), D[train].std((0,1))
e0, es = E[train].mean(), E[train].std()
tx = torch.as_tensor((D-mu)/sd)
ty = torch.as_tensor((E-e0)/es)
ids = np.flatnonzero(train)

def energy_fit():
    rng = np.random.default_rng(1729)
    H = 48
    def draw(p,h):
        u = np.sqrt(6/(p+h))
        return rng.uniform(-u,u,(p,h))
    init = (draw(6,H).T, rng.normal(0,.25,H), draw(H,1).T, np.zeros(1))
    net = nn.Sequential(nn.Linear(6,H),nn.Tanh(),nn.Linear(H,1))
    with torch.no_grad():
        for p, a in zip(net.parameters(),init):
            p.copy_(torch.as_tensor(a))
    def mse(ix):
        p = net(tx[ix]).squeeze(-1).mean(1)
        return (p-ty[ix]).square().mean()
    opt = torch.optim.Adam(net.parameters(),lr=.006)
    rng = np.random.default_rng(2718)
    best = np.inf
    for epoch in range(1,501):
        order = rng.permutation(ids)
        for j in range(0,len(order),64):
            opt.zero_grad(set_to_none=True)
            loss = mse(order[j:j+64])
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = es*mse(valid).sqrt().item()
            if score < best:
                best, chosen = score, epoch
                state = {k:t.clone() for k,t in net.state_dict().items()}
    net.load_state_dict(state)
    net.zero_grad(set_to_none=True)
    return net.eval().requires_grad_(False), chosen, best

net, chosen, score = energy_fit()
print(f"Epoch {chosen}, validation energy RMSE {score:.6f} kcal/mol")
```

```text
Epoch 490, validation energy RMSE 0.088824 kcal/mol
```

## 3 · Differentiate through the descriptor by hand

Freeze the parameters. This time the variable is the nuclear position. Drop the geometry index briefly and write $d_p$ for the physical distance between the two atoms $(i_p,j_p)$. Let $\pi_a(p)$ give the physical distance used in slot $p$ of description $a$. For the first description $\pi_1$ is the identity. For the second $\pi_2$ is the exchange in `swap`. The complete model is

$$
X_{ap}=\frac{d_{\pi_a(p)}-\mu_p}{s_p},
\qquad A_{ah}=\tanh\left(\sum_p X_{ap} W_{ph}+b_h\right),
$$

$$
\widehat E=\bar E+\frac{s_E}{2}\sum_{a=1}^{2}
\left(c+\sum_h A_{ah}v_h\right).
$$

The derivative of the final layer gives $s_E v_h/2$. Differentiating the activation introduces $1-A_{ah}^2$. Following the edges into distance slot $p$ introduces $W_{ph}$ and the inverse distance scale,

$$
B_{ap}=\frac{\partial\widehat E}{\partial D_{ap}}
=\frac{s_E}{2s_p}\sum_h v_h(1-A_{ah}^2)W_{ph}.
$$

$D_{ap}$ is the **unscaled** value in that slot. The two descriptions share the same physical distances. To accumulate their contributions, undo the exchange before adding the second row,

$$
g_p=\frac{\partial\widehat E}{\partial d_p}
=B_{1p}+B_{2,\pi_2^{-1}(p)} .
$$

This exchange is its own inverse. For a general permutation use the inverse map. Each $g_p$ has units of energy per distance. The output shift $\bar E$ has disappeared, whereas both scale factors remain.

For the last step define $\Delta_p=R_{i_p}-R_{j_p}$. Differentiating $d_p^2=\Delta_p\cdot\Delta_p$ gives $2d_p\ \mathrm dd_p=2\Delta_p\cdot\mathrm d\Delta_p$. The two endpoint derivatives are opposite unit vectors. The contribution of pair $p$ to the endpoint forces is

$$
F_{i_p}^{(p)}=-g_p\frac{\Delta_p}{d_p},\qquad
F_{j_p}^{(p)}=+g_p\frac{\Delta_p}{d_p}.
$$

Add all contributions meeting at a nucleus. Each pair contributes zero net force and zero torque because its force lies along the separation. The pair decomposition still allows many-body interactions. Each $g_p$ can depend on all six distances through the shared hidden activations. Coincident nuclei would make the unit vector undefined.

```python
W = net[0].weight.numpy().T
b = net[0].bias.numpy()
v = net[2].weight.numpy()[0]
c = net[2].bias.numpy()[0]
def manual(r):
    delta = r[:,left]-r[:,right]                     # (N,6,3)
    dist = np.linalg.norm(delta,axis=2)
    assert np.min(dist)>0
    x = (np.stack([dist,dist[:,swap]],axis=1)-mu)/sd
    a = np.tanh(x@W+b)
    energy = e0+es*(a@v+c).mean(axis=1)
    B = ((1-a*a)*v)@W.T * (es/(2*sd))              # (N,2,6)
    g = B[:,0]+B[:,1,np.argsort(swap)]
    pair = -g[:,:,None]*delta/dist[:,:,None]
    force = np.zeros_like(r)
    for p,(i,j) in enumerate(zip(left,right)):
        force[:,i] += pair[:,p]
        force[:,j] -= pair[:,p]
    return energy,force,pair

pred, hand, pair = manual(R)
print("Pair contribution on first endpoint of each pair, row 0")
labels = [atoms[i]+"–"+atoms[j] for i,j in zip(left,right)]
print(pd.DataFrame(pair[0], index=labels, columns=axes).round(5))
print("O x = −CO + OH1 + OH2",
      -pair[0,0,0]+pair[0,3,0]+pair[0,4,0], "versus", hand[0,1,0])
np.testing.assert_allclose(hand.sum(1), 0, atol=1e-10)
np.testing.assert_allclose(np.cross(R,hand).sum(1), 0, atol=1e-10)
```

```text
Pair contribution on first endpoint of each pair, row 0
               x          y        z
C–O    224.99663    2.06080  2.67527
C–H1   -62.76256  113.56616  7.23431
C–H2   -98.13379 -145.23958  9.27561
O–H1   109.77105  -57.38703 -2.77751
O–H2    88.06617   44.22347 -2.09390
H1–H2    6.73142  110.85261 -0.00000
O x = −CO + OH1 + OH2 -27.15941725503778 versus -27.15941725503778
```

## 4 · Let automatic differentiation follow the same path

Build a fresh position tensor with `requires_grad=True`. All operations between positions and energies must stay in the graph, including distances, scaling, exchange and averaging. Reusing the precomputed `tx` array here would disconnect positions from the output. Freezing the trained parameters stops parameter updates while still letting gradients reach the inputs. Wrapping the forward pass in `torch.no_grad()` would prevent this derivative.

[`torch.autograd.grad`](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad.html) computes a vector–Jacobian product. For one energy per independent example, the Jacobian with respect to the batch of coordinates has zero off-diagonal blocks. Choosing an all-ones vector is equivalent to differentiating the energy sum,

$$
\frac{\partial\sum_n\widehat E_n}{\partial R_{mi\alpha}}
=\sum_n\frac{\partial\widehat E_n}{\partial R_{mi\alpha}}
=\frac{\partial\widehat E_m}{\partial R_{mi\alpha}} .
$$

A **mean** would erroneously divide every force by the batch size. Recomputing a mean descriptor over the prediction batch inside the model would also couple the examples and invalidate the last equality. Compare one geometry by itself and inside the full batch as a regression check.

```python
def surface(r):
    dist = torch.linalg.vector_norm(r[:,left]-r[:,right],dim=-1)
    x = (torch.stack([dist,dist[:,swap]],dim=1)-torch.as_tensor(mu))/torch.as_tensor(sd)
    output = net(x).squeeze(-1).mean(dim=1)
    return e0+es*output

def evaluate(r):
    positions = torch.tensor(r,requires_grad=True)
    values = surface(positions)
    grad, = torch.autograd.grad(values.sum(),positions)
    return values.detach().numpy(), -grad.detach().numpy()

auto_E, auto_F = evaluate(R)
print("Largest energy difference between implementations", abs(auto_E-pred).max())
print("Largest force difference between implementations", abs(auto_F-hand).max())
np.testing.assert_allclose(auto_E,pred,atol=1e-10,rtol=0)
np.testing.assert_allclose(auto_F,hand,atol=1e-9,rtol=0)
np.testing.assert_allclose(evaluate(R[:1])[1],auto_F[:1],atol=1e-9,rtol=0)
```

```text
Largest energy difference between implementations 3.552713678800501e-15
Largest force difference between implementations 2.2737367544323206e-13
```

## 5 · Two distinct finite-difference tests

A second check differentiates the scalar network numerically without using either gradient implementation. Stack 12 basis displacements, one for each atom and axis. This evaluates the network for all plus displacements at once and then for all minus displacements.

For a smooth function the truncation error behaves as $O(h^2)$, but a typical absolute evaluation error $\epsilon_E$ can contribute $O(\epsilon_E/h)$ after subtraction. Balancing $Ah^2+B\epsilon_E/h$ gives $h^3=B\epsilon_E/(2A)$. The best displacement depends on the local third derivative and numerical precision. The range of step sizes below probes this behavior for the network. The **electronic** finite difference has only one stored step size.

```python
def values(r):
    with torch.no_grad():
        return surface(torch.as_tensor(r)).numpy()

basis = np.eye(12).reshape(12,4,3)
def fd_model(r,step):
    offsets = step*basis
    return (-(values(r+offsets)-values(r-offsets))/(2*step)).reshape(4,3)

steps = np.logspace(-10,-2,17)
errors = np.array([np.max(abs(fd_model(R[0],s)-auto_F[0])) for s in steps])
np.testing.assert_allclose(fd_model(R[0],1e-5), auto_F[0], atol=1e-4, rtol=0)
print("Step (Å), max force error (kcal/mol/Å)")
print(np.column_stack((steps[::4],errors[::4])))
comparison = pd.DataFrame(dict(quantum=F[0].ravel(),quantum_fd=F_fd.ravel(),
    network=auto_F[0].ravel(), network_fd=fd_model(R[0],h).ravel()),
    index=[atom+" "+axis for atom in atoms for axis in axes])
print(comparison.round(5).to_string())
```

```text
Step (Å), max force error (kcal/mol/Å)
[[1.00000000e-10 2.67137142e-04]
 [1.00000000e-08 4.39176146e-06]
 [1.00000000e-06 4.59463134e-08]
 [1.00000000e-04 7.03289815e-05]
 [1.00000000e-02 7.00105611e-01]]
       quantum  quantum_fd   network  network_fd
C x   63.57127    63.57125  64.10028    64.10021
C y  -28.74433   -28.74433 -29.61263   -29.61265
C z   18.38496    18.38489  19.18519    19.18519
O x  -27.46635   -27.46633 -27.15942   -27.15936
O y  -13.24327   -13.24327 -15.22437   -15.22437
O z   -7.26550    -7.26537  -7.54668    -7.54668
H1 x -37.79116   -37.79115 -40.27707   -40.27706
H1 y  51.04057    51.04058  54.67349    54.67348
H1 z  -4.27443    -4.27447  -4.45680    -4.45680
H2 x   1.68623     1.68623   3.33620     3.33620
H2 y  -9.05297    -9.05298  -9.83649    -9.83649
H2 z  -6.84503    -6.84505  -7.18171    -7.18171
```

### Inspect one coordinate direction

In the right panel the colored lines through the origin are the **tangents** $-F_{i\alpha}\Delta x$. The teal curve is the network's actual energy change. The two orange circles come from the independent electronic calculations at $\pm h$. The horizontal axis uses units of the stored displacement. Changing the window shows how quickly a tangent ceases to represent the finite energy change. Extending a quantum tangent beyond its two checks is only a local linear approximation.

```python
def derivative_view(atom=1,axis=0,width=3):
    delta = np.linspace(-width*h,width*h,161)
    moved = R[0]+delta[:,None,None]*basis[3*atom+axis]
    observed = KCAL*(z["fdEh"][atom,axis]-z["Eh"][0])
    fig,(a,bx) = plt.subplots(1,2,figsize=(11.6,4.0),layout="constrained")
    a.loglog(steps,errors,"o-",color=teal,ms=4)
    a.axvline(h,ls=":",color=ink,label="Electronic step")
    a.set(xlabel="Step (Å)",ylabel="Max |FD − autograd| (kcal/mol/Å)",
          title="Network   ·   all 12 components")
    a.legend(frameon=False)
    bx.plot(delta/h,values(moved)-auto_E[0],color=teal,lw=2.5,label="Network")
    bx.plot(delta/h,-delta*auto_F[0,atom,axis],color=ink,ls="--",label="Network tangent")
    bx.plot(delta/h,-delta*F[0,atom,axis],color=orange,label="RHF tangent")
    bx.scatter([-1,1],observed,color=orange,s=46,edgecolors="white",zorder=4,label="RHF points")
    bx.axhline(0,color=ink,lw=.5,alpha=.4)
    bx.set(title=f"{atoms[atom]} along {axes[axis]}   ·   row 0",
           xlabel="Displacement / electronic step",ylabel="Energy change (kcal/mol)")
    bx.legend(frameon=False,ncol=2,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.16))
    plt.show()

derivative_view()
```

![D02-forces · result 1](figures/D02-forces-1.png)

```python
derivative_panel = widgets.interactive(derivative_view,
    atom=widgets.Dropdown(options=dict(zip(atoms,range(4))),value=1,description="Atom"),
    axis=widgets.Dropdown(options=dict(zip(axes,range(3))),value=0,description="Axis"),
    width=widgets.IntSlider(min=1,max=100,value=3,description="Window",continuous_update=False))
display(derivative_panel)
```

## 6 · Separate the software check from the chemical check

In the table above, agreement between the two quantum columns checks the reference convention. Agreement between the two network columns checks the derivative implementation. **Across** these pairs we measure a different quantity, the force error of an energy-only fit. Compute it on held-out batches.

Report a root mean square over the $12N$ scalar components, and a separate root mean square of the $4N$ vector lengths. The latter is exactly $\sqrt{3}$ times the former in this fixed-size problem. An angular comparison can be unstable when either force is close to zero. Reporting the norm convention makes another group's result easier to compare.

$$
\mathrm{RMSE}_{\mathrm{comp}}=
\sqrt{\frac{1}{12N}\sum_{ni\alpha}
(\widehat F_{ni\alpha}-F_{ni\alpha})^2}.
$$

```python
residual = auto_F-F
de = auto_E-E
component = np.mean(residual[test]**2)**.5
vector = np.mean(np.sum(residual[test]**2,axis=2))**.5
np.testing.assert_allclose(vector,np.sqrt(3)*component)
print("Test energy RMSE (kcal/mol)", np.mean(de[test]**2)**.5)
print("Test force RMSE, component and vector (kcal/mol/Å)", component, vector)
print("Per atom, component RMSE (kcal/mol/Å)")
print(pd.Series(np.mean(residual[test]**2,axis=(0,2))**.5,index=atoms).round(4))
per_row = np.mean(residual**2,axis=(1,2))**.5
ids_test = np.flatnonzero(test)
near = ids_test[abs(de[test]) <= np.median(abs(de[test]))]
example = near[np.argmax(per_row[near])]
print("Largest force RMSE in the half with smallest |energy error|")
print(f"Row {example}    ΔE {de[example]:+.5f}    component RMSE {per_row[example]:.4f}")
pd.DataFrame(dict(row=np.repeat(np.arange(len(E)),12), split=np.repeat(z["split"],12),
    batch=np.repeat(z["batch"],12), atom=np.tile(np.repeat(atoms,3),len(E)),
    axis=np.tile(axes,4*len(E)), energy_residual_kcal_mol=np.repeat(de,12),
    force_kcal_mol_A=F.ravel(), predicted_kcal_mol_A=auto_F.ravel(),
    residual_kcal_mol_A=residual.ravel())).to_csv(OUT/"D02-forces.csv",index=False)
```

```text
Test energy RMSE (kcal/mol) 0.15669457314037014
Test force RMSE, component and vector (kcal/mol/Å) 5.357362375369912 9.279223828698575
Per atom, component RMSE (kcal/mol/Å)
C     7.5741
O     5.1180
H1    4.1356
H2    3.7604
dtype: float64
Largest force RMSE in the half with smallest |energy error|
Row 499    ΔE -0.04700    component RMSE 4.7502
```

The first oxygen $x$ force illustrates the distinction. The two electronic values agree near −27.466 kcal/mol/Å. Both model calculations give about −27.159. Numerically exact differentiation of the network cannot close that gap. In the reference run the test energy RMSE is about 0.157 kcal/mol, while the scalar force RMSE is 5.36 kcal/mol/Å. These quantities have different dimensions. One cannot turn the first into the second without knowing how the error changes with displacement. The example above deliberately locates a poor force **after** evaluation to diagnose this issue. It plays no role in model selection.

A conservative model enforces that the work around a closed loop vanishes for the continuous field. Its energy difference between the endpoints of an open path can still disagree with the electronic reference. [Chmiela et al.](https://doi.org/10.1126/sciadv.1603015) exploit energy conservation when learning force fields directly. [D03](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md) will let force errors influence a scalar energy model's weights.

## 7 · From a Cartesian force to an internal torque in ethanol

The derivative rule transfers even when the trained weights do not. The ethanol data contain 24 different electronic calculations around a **rigid** C–C–O–H torsion. Only the hydroxyl hydrogen moves. No other internal coordinate relaxes. We have all 27 Cartesian derivatives at each angle, including those on atoms constrained to stay fixed. The force along an allowed coordinate $\phi$ is determined by its tangent,

$$
\tau_\phi=-\frac{\mathrm dE}{\mathrm d\phi}
=\sum_i F_i\cdot\frac{\mathrm dR_i}{\mathrm d\phi}.
$$

In [the geometry constructor](https://github.com/Dilawars9/molecular-machine-learning/blob/main/src/molml/surfaces.py) the carbon bonded to oxygen has index 1, O has index 2 and the hydroxyl H has index 3. The positive axis $\hat u$ points from C to O. The tangent for increasing angle, **per radian**, is $\hat u\times(R_H-R_O)$. The scalar triple product gives a second interpretation,

$$
\tau_\phi=F_H\cdot[\hat u\times(R_H-R_O)]
=\hat u\cdot[(R_H-R_O)\times F_H].
$$

A total rigid-body rotation about this axis has a different tangent. All atoms participate, so their torques cancel to numerical precision for an isolated molecule. A vanishing total torque coexists with a nonzero internal driving torque.

```python
deg = eth["phi"]
angle = np.deg2rad(deg)
positions = eth["R"]
forces = -KCAL/BOHR*eth["G"]
u = positions[:,2]-positions[:,1]
u = u/np.linalg.norm(u,axis=1,keepdims=True)
arm = positions-positions[:,2:3]
tangent = np.cross(u,arm[:,3])
tau = np.einsum("na,na->n",forces[:,3],tangent)
pieces = np.einsum("nia,na->ni",np.cross(arm,forces),u)
np.testing.assert_allclose(pieces[:,3],tau,atol=1e-10)
np.testing.assert_allclose(pieces.sum(axis=1),0,atol=1e-4)
np.testing.assert_allclose(np.diff(np.delete(positions,3,axis=1),axis=0),0,atol=1e-12)
j = int(np.flatnonzero(deg==45)[0])
print("At 45°, O–H tangent (Å/rad)", tangent[j].round(5))
print("Torque contributions if all atoms rotate", pieces[j].round(5))
print("Rigid-body sum / internal torque (kcal/mol/rad)", pieces[j].sum(),tau[j])
print("Same derivative per degree", tau[j]*np.pi/180)
```

```text
At 45°, O–H tangent (Å/rad) [ 0.      -0.64374  0.64374]
Torque contributions if all atoms rotate [-6.25493  0.       0.       1.52532  5.33895 -4.79422 -8.48016  1.60641
 11.05862]
Rigid-body sum / internal torque (kcal/mol/rad) -1.1959163275676588e-05 1.5253228971921589
Same derivative per degree 0.026621906712062143
```

### Differentiate a fit and compare to the projected quantum forces

Take alternate points for fitting and reserve the other twelve angles for interpolation. This fixed ethanol geometry is reflection symmetric about the plane at zero torsion. Use a periodic cosine expansion through a preselected fifth harmonic. With $M_{nk}=\cos(k\phi_n)$, the least-squares stationary equation is $M^\mathsf{T}M c=M^\mathsf{T}E$. Solve using a numerical least-squares routine, then differentiate the series analytically,

$$
V(\phi)=\sum_{k=0}^5 c_k\cos(k\phi),\qquad
-\frac{\mathrm dV}{\mathrm d\phi}=\sum_{k=1}^5 k c_k\sin(k\phi).
$$

The factor $k$ magnifies high-frequency components. A second estimate uses the two neighboring fit energies to form a central difference at each withheld angle. Periodicity makes the last point adjacent to the first. The output table leaves the stencil blank on the fitted angles because the neighboring energies there belong to the withheld set. For a harmonic $k$ this stencil replaces $k$ by $\sin(k\Delta\phi)/\Delta\phi$. Even perfectly evaluated energies can yield a systematic slope error on a coarse grid. The factor approaches $k$ as the step tends to zero.

```python
Et = KCAL*(eth["Eh"]-eth["Eh"][0])
fit = deg%30==0
k = np.arange(6)
def cosine(x):
    return np.cos(x[:,None]*k)
def slope_force(x,coef):
    return np.sin(x[:,None]*k)@(k*coef)

coef = np.linalg.lstsq(cosine(angle[fit]),Et[fit],rcond=None)[0]
estimate = cosine(angle)@coef
fitted_tau = slope_force(angle,coef)
da = angle[1]-angle[0]
np.testing.assert_allclose(np.diff(angle),da)
assert np.all(np.roll(fit,1)[~fit]) and np.all(np.roll(fit,-1)[~fit])
stencil = -(np.roll(Et,-1)-np.roll(Et,1))/(2*da)
for name,err in [("Energy fit (kcal/mol)",estimate-Et),
                 ("Torque fit (kcal/mol/rad)",fitted_tau-tau),
                 ("Torque stencil (kcal/mol/rad)",stencil-tau)]:
    print(name,"interpolation RMSE",f"{np.mean(err[~fit]**2)**.5:.7f}")
print("Relative stencil response for k=1…5",np.sinc(k[1:]*da/np.pi).round(4))
pd.DataFrame(dict(angle_deg=deg,role=np.where(fit,"train","interpolation"),
    energy_kcal_mol=Et, fit_kcal_mol=estimate, torque_kcal_mol_rad=tau,
    fit_kcal_mol_rad=fitted_tau, stencil_kcal_mol_rad=np.where(fit,np.nan,stencil),
    rigid_kcal_mol_rad=pieces.sum(axis=1))).to_csv(OUT/"D02-torque.csv",index=False)
```

```text
Energy fit (kcal/mol) interpolation RMSE 0.0000478
Torque fit (kcal/mol/rad) interpolation RMSE 0.0136417
Torque stencil (kcal/mol/rad) interpolation RMSE 0.1162572
Relative stencil response for k=1…5 [0.9886 0.9549 0.9003 0.827  0.7379]
```

```python
def torque_view(index=15):
    grid = np.linspace(-np.pi,np.pi,361)
    fig,(a,bx) = plt.subplots(1,2,figsize=(11.4,4.1),layout="constrained")
    a.plot(np.rad2deg(grid),cosine(grid)@coef,color=teal,label="Periodic fit")
    a.scatter(deg[fit],Et[fit],color=ink,s=24,label="Fit energies")
    a.scatter(deg[~fit],Et[~fit],facecolors="white",edgecolors=orange,s=30,label="Withheld")
    dx = np.linspace(-13,13,20)
    a.plot(deg[index]+dx,Et[index]-tau[index]*np.deg2rad(dx),color=orange,lw=2.2,label="RHF tangent")
    a.set(ylabel="Relative energy (kcal/mol)", title=f"Rigid ethanol   ·   {deg[index]}°")
    bx.plot(np.rad2deg(grid),slope_force(grid,coef),color=teal,label="Fit derivative")
    bx.scatter(deg,tau,color=ink,s=24,label="Projected RHF")
    bx.scatter(deg[~fit],stencil[~fit],color=orange,marker="x",label="15° stencil")
    bx.set(ylabel="Torque (kcal/mol/rad)",title=f"RHF torque   {tau[index]:+.3f}")
    for ax in (a,bx):
        ax.axvline(deg[index],ls=":",lw=1,color=ink)
        ax.set(xlim=(-183,183),xlabel="C–C–O–H angle (degrees)")
        ax.legend(frameon=False,ncol=2,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.16))
    plt.show()

torque_view()
```

![D02-forces · result 2](figures/D02-forces-2.png)

```python
torque_panel = widgets.interactive(torque_view,
    index=widgets.SelectionSlider(options=[(f"{a}°",i) for i,a in enumerate(deg)],
                                  value=15,description="Angle",continuous_update=False))
display(torque_panel)
```

At 45° the projected internal torque is about +1.525 kcal/mol/rad. The sum for rotating every atom is only about $-1.2\times10^{-5}$ in the same units. The held-out torque RMSE is approximately 0.014 kcal/mol/rad from the fitted derivative and 0.116 from the 15° central difference. The fifth harmonic in the finite difference retains only 74% of its true amplitude. The small energy interpolation error alone would have hidden this sensitivity.

A torque constrains only one projection of the Cartesian forces. Ethanol has 21 vibrational degrees of freedom. Any error orthogonal to the tangent escapes this test completely. For a relaxed scan the tangent generally includes motion of additional atoms. For free dynamics, off-path geometries and all force components have to be validated. A change of electronic state would also require checking state identity along the path before treating nearby labels as samples of a differentiable function.

## References and implementation

- Pulay, [Ab initio calculation of force constants and equilibrium geometries in polyatomic molecules](https://doi.org/10.1080/00268976900100941), *Molecular Physics* **17** (1969), 197–204. Read alongside [PySCF's gradient implementation](https://pyscf.org/_modules/pyscf/grad/rhf.html) for the overlap terms.
- Chmiela et al., [Machine learning of accurate energy-conserving molecular force fields](https://doi.org/10.1126/sciadv.1603015), *Science Advances* **3** (2017), e1603015. Compare the role of energy conservation in force-domain learning with differentiation of the scalar network here.
- PyTorch, [reverse-mode gradient API](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad.html) and [implementation](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/autograd/__init__.py). Trace how the scalar seed enters the reverse pass.
- [F02](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.md) uses a fresh 37° calculation to probe the same ethanol path between grid points. Its added ripple illustrates a second limitation of a fixed angular grid.

[Previous · Backpropagation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.md) · [Next · Joint training](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.md)
