# A06 · Transfer the workflow to polarizability

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.ipynb) · [Full text](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.md) · [Study index](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/README.md)

A symmetric molecule can have a zero permanent dipole and still respond strongly to a field. What happens to our model when we change the target from a first derivative of energy to a second derivative? We will calculate a response in PySCF, recover the isotropic target from the original QM9 records, and compare three ways of accounting for molecular size.

[Previous · Trees and ensembles](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.md) · [QM9 field definitions](https://doi.org/10.6084/m9.figshare.978904_D7)

## Start a clean calculation

In Colab choose a CPU runtime and run in order. Locally use the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md). The first cell installs the chemistry tools in Colab. The numerical libraries already supplied there may differ from the reference versions. The checks below compare calculations directly.

```python
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "rdkit==2025.9.3", "ipywidgets>=8", "pyscf==2.12.1"])
    from google.colab import output
    output.enable_custom_widget_manager()

from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from rdkit import Chem, rdBase
from rdkit.Chem import Draw, rdMolDescriptors
import sklearn

print("NumPy", np.__version__, "RDKit", rdBase.rdkitVersion, "sklearn", sklearn.__version__)
plt.rcParams.update({"figure.dpi":110, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "axes.labelcolor":"#20364b", "font.size":10})
teal, ink, orange = "#007970", "#243b61", "#cb531c"

def read_bytes(name, expected):
    base = "https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
    revision = "d0b0dd4a5a66175b7da0667bee91c78ccf0497d8"
    for root in (Path.cwd(), *Path.cwd().parents):
        path = root / "data" / name
        if path.is_file() and (root/"tools/subset.py").is_file():
            payload = path.read_bytes()
            break
    else:
        with urlopen(base + revision + "/data/" + name, timeout=45) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Data changed: {name}")
    return payload

df = pd.read_csv(BytesIO(read_bytes("qm9.csv",
    "4476c52865859a67ced562da90583b4f48d0a97f697651c511041508162ebe22")))
assert len(df) == df.id.nunique() == df.identity.nunique() == 5000
assert df.mu_D.ge(0).all() and np.isfinite(df.mu_D).all()
print(df.split.value_counts().to_string())
train = df.split.eq("train").to_numpy()
valid = df.split.eq("validation").to_numpy()
y = df.mu_D.to_numpy(float)
tests = {s:df.split.eq(s).to_numpy() for s in ("random","family")}
assert (train.astype(int)+valid+tests["random"]+tests["family"] == 1).all()
out = Path("runs") if Path("tools/subset.py").exists() else Path.cwd()
out.mkdir(exist_ok=True)
```

```text
NumPy 2.4.3 RDKit 2025.09.3 sklearn 1.7.2
split
train         3050
random         654
validation     653
family         643
```

## 1 · Derive a scalar response from an energy

Hold the nuclei fixed. In atomic units, an electronic energy including nuclear terms in a uniform field $\mathbf F$ has the expansion

$$
E(\mathbf F)=E(0)-\sum_i\mu_i(0)F_i
-\frac{1}{2}\sum_{ij}\alpha_{ij} F_i F_j+O(\lVert\mathbf F\rVert^3).
$$

Differentiating once gives $\mu_i(\mathbf F)=-\partial E/\partial F_i$. The symmetry of the smooth energy Hessian makes the two contributions from differentiating the quadratic form identical. A second derivative gives

$$
\alpha_{ij}=\frac{\partial\mu_i}{\partial F_j}
=-\frac{\partial^2 E}{\partial F_i\partial F_j}.
$$

The isotropic average is $\alpha_{\mathrm{iso}}=(\alpha_{xx}+\alpha_{yy}+\alpha_{zz})/3$. In a uniformly oriented ensemble the average of each squared direction cosine is one third and cross terms average to zero. Equivalently, rotation transforms the tensor as $Q\alpha Q^\mathsf{T}$, leaving its trace unchanged. This scalar is suitable for invariant counts. A full tensor needs directional information.

For fields $+h$ and $-h$ along axis $k$, average the even terms of the energy expansion or difference the odd terms of the dipole expansion. The two estimates have different numerical sensitivities.

$$
\alpha_{kk}^{E}(h)=-\frac{E(h)-2E(0)+E(-h)}{h^2},\qquad
\alpha_{kk}^{\mu}(h)=\frac{\mu_k(h)-\mu_k(-h)}{2h}.
$$

Both have leading truncation error proportional to $h^2$ for a smooth response. Cancellation amplifies numerical noise approximately as $1/h^2$ and $1/h$ respectively. Comparing at two steps is more informative than trusting the smaller step.

## 2 · Apply a field in the AO basis

Use fixed water at RHF/6-31+G*. This is a derivative check. It has different chemistry and numerical settings from the B3LYP training labels. Use atomic units throughout. The nuclear contribution to the dipole is constant with respect to field at this fixed geometry.

The electronic charge is negative, so the electronic field term in the one-electron matrix is **positive** $F_k r^k_{pq}$. The nuclear field energy is $-F_k\sum_A Z_A R_{Ak}$. Add it after the SCF calculation. It cancels in the energy curvature but matters in the first derivative check. Reoptimize the orbitals in each field. Reusing the unperturbed density would miss induced polarization.

```python
from pyscf import gto,scf,lib
if lib.num_threads()>1:
    lib.num_threads(1)
mol=gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586",
          basis="6-31+g*",unit="Angstrom",verbose=0)
h0=scf.hf.get_hcore(mol)
r=mol.intor("int1e_r",comp=3)
nuc=mol.atom_charges()@mol.atom_coords()

def field(F):
    hfield=h0+np.einsum("k,kpq->pq",F,r)
    mf=scf.RHF(mol)
    mf.get_hcore=lambda *args: hfield
    mf.conv_tol=1e-13
    mf.conv_tol_grad=1e-10
    energy=mf.kernel()-F@nuc
    assert mf.converged
    dipole=nuc-np.einsum("pq,kqp->k",mf.make_rdm1(),r)
    return energy,dipole

E0,mu0=field(np.zeros(3))
def response(h):
    tensor=np.zeros((3,3))
    curvature,slopes=[],[]
    for k,direction in enumerate(np.eye(3)):
        ep,mp=field(h*direction)
        em,mm=field(-h*direction)
        tensor[:,k]=(mp-mm)/(2*h)
        curvature.append(-(ep-2*E0+em)/h**2)
        slopes.append(-(ep-em)/(2*h))
    return tensor,np.array(curvature),np.array(slopes)

for h in (.002,.001):
    tensor,curvature,slopes=response(h)
    print("Field step (a.u.)",h)
    print("Dipole derivative tensor (a.u.)\n",tensor.round(5))
    print("Energy curvature",curvature.round(5),"isotropic",round(np.trace(tensor)/3,5))
    print("Maximum diagonal discrepancy",abs(curvature-tensor.diagonal()).max())
np.testing.assert_allclose(slopes,mu0,atol=1e-4)
np.testing.assert_allclose(curvature,tensor.diagonal(),atol=2e-3)
np.testing.assert_allclose(tensor,tensor.T,atol=2e-4)
assert np.linalg.eigvalsh(tensor).min()>0
```

```text
Field step (a.u.) 0.002
Dipole derivative tensor (a.u.)
 [[ 5.07661 -0.       0.     ]
 [ 0.       7.12914 -0.     ]
 [ 0.      -0.       5.70763]]
Energy curvature [5.07634 7.12908 5.70755] isotropic 5.97113
Maximum diagonal discrepancy 0.00027192001160258883
```

```text
Field step (a.u.) 0.001
Dipole derivative tensor (a.u.)
 [[ 5.07621  0.       0.     ]
 [ 0.       7.12905  0.     ]
 [ 0.      -0.       5.70751]]
Energy curvature [5.07614 7.12904 5.7075 ] isotropic 5.97092
Maximum diagonal discrepancy 6.80469134151096e-05
```

Halving the step reduces the maximum discrepancy from about 0.000272 to 0.000068 atomic units, close to the expected factor of four. Water lies in the yz plane with the bisector along z. Its symmetry makes the off-diagonal components vanish in these axes. Compare diagonal elements to see the anisotropy lost by taking the trace. The energy and dipole estimators share SCF solutions, so agreement checks signs and differentiation within this calculation. It cannot establish basis-set convergence. See [PySCF Hartree–Fock code](https://github.com/pyscf/pyscf/blob/v2.12.1/pyscf/scf/hf.py).

## 3 · Change the label without changing the chemistry

Read the seventh token of line 1 using Python index 6. QM9 reports the isotropic polarizability in cubic bohr, $a_0^3$, using the polarizability-volume convention. Keep this unit throughout. The dipole in debye has no role in the new fit. We keep the identity and family splits, including their limited size range.

```python
with np.load(BytesIO(read_bytes("geometry.npz",
    "259cd2d8cec213ef1ef85178ccc7b3edd560a7ea31c5f0fe689cf9b70f6cfc08")),
    allow_pickle=False) as record:
    np.testing.assert_array_equal(record["ids"], df.id)
    offsets, numbers, coords = record["start"], record["Z"], record["R"]
    alpha = record["alpha"]
assert len(coords) == len(numbers) == offsets[-1]
assert np.isfinite(coords).all() and (np.diff(offsets)>0).all()

def geometry(row):
    a,b = offsets[row:row+2]
    return numbers[a:b], coords[a:b]
```

```python
tokens=read_bytes("record.xyz",
    "0fb92a2e4710529b60a6e5b27703e8dd67cebc5166a8bfad4c8650a382231ac7").decode().splitlines()[1].split()
j=np.flatnonzero(df.id.to_numpy()==int(tokens[1]))[0]
assert alpha[j]==float(tokens[6]) and train[j]
assert np.all(np.isfinite(alpha)) and np.all(alpha>0)
print("GDB ID",tokens[1],"dipole (D)",tokens[5],"polarizability (bohr³)",alpha[j])
print("Training mean and spread (bohr³)",alpha[train].mean(),alpha[train].std())
```

```text
GDB ID 124996 dipole (D) 2.9603 polarizability (bohr³) 72.11
Training mean and spread (bohr³) 75.5254426229508 8.415403859326084
```

```python
# Shared implementation · count atoms and local environments
atoms = ["C", "H", "N", "O", "F"]
patterns = {
    "carbonyl": "[C]=[O]", "hydroxyl": "[O;H1]", "ether": "[O;X2;H0]([#6])[#6]",
    "amine_like": "[N;X3;!$(N-C=O)]", "aromatic_N": "[n]",
    "C_F": "[#6]-F", "C_N": "[#6]-[#7]", "C_O": "[#6]-[#8]",
    "N_O": "[#7]~[#8]", "C_eq_N": "[C]=[N]", "C_eq_C": "[C]=[C]",
    "ring3": "[r3]", "aromatic": "[a]", "branched_C": "[C;D3,D4]",
    "nitrile": "[#6]-[C]#[N]"
}
queries = {k: Chem.MolFromSmarts(v) for k,v in patterns.items()}

def describe(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(smiles)
    symbols = [a.GetSymbol() for a in Chem.AddHs(m).GetAtoms()]
    counts = {s:symbols.count(s) for s in atoms}
    counts.update({k:len(m.GetSubstructMatches(q)) for k,q in queries.items()})
    return counts

X = pd.DataFrame([describe(s) for s in df.smiles])
assert X.nitrile.gt(0).equals(df.split.eq("family"))
assert X.loc[train, "nitrile"].sum() == 0
```

## 4 · Is the model just counting atoms?

More electrons and a more spatially extended density often give a larger response. A dipole vector can cancel by symmetry, while isotropic polarizability retains contributions from different directions. For a size baseline choose heavy-atom count $N_i$. Fit $\hat\alpha_i=b+cN_i$ by minimizing squared error. Eliminating $b$ by centering yields

$$
c=\frac{\sum_i(N_i-\bar N)(\alpha_i-\bar\alpha)}
{\sum_i(N_i-\bar N)^2},\qquad b=\bar\alpha-c\bar N.
$$

A second baseline uses the individual elemental counts, including hydrogens. A third adds graph counts. Since the number of heavy atoms equals the sum of the C, N, O and F columns, those models already include a linear size trend. Fit each separately and inspect residuals at fixed size.

```python
size=X[["C","N","O","F"]].sum(axis=1).to_numpy(float)
u=size[train]-size[train].mean()
c=u@(alpha[train]-alpha[train].mean())/(u@u)
b=alpha[train].mean()-c*size[train].mean()
pred={"mean":np.full(len(df),alpha[train].mean()),"size":b+c*size}
print("Offset and slope per heavy atom",b,c)
print(pd.crosstab(size.astype(int),df.split).to_string())
```

```text
Offset and slope per heavy atom -2.386320951553003 8.86351655733818
split  family  random  train  validation
row_0
4           0       0      1           0
5           0       0      5           0
6           5       8     14           1
7          15      15     80          14
8          82      96    413          94
9         541     535   2537         544
```

## 5 · Standardization and division by size solve different problems

If we standardize the training target $z_i=(\alpha_i-\bar\alpha)/s_\alpha$, both centered response and ridge slopes shrink by $s_\alpha$ for the same penalty. Multiplying predictions by $s_\alpha$ and adding back the mean recovers the same raw predictions. This follows because the ridge solve is linear in the centered right-hand side. We will verify this directly.

Now set $q_i=\alpha_i/N_i$. If $\hat\alpha_i=N_i\hat q_i$, then

$$
\sum_i(\hat q_i-q_i)^2=\sum_i\frac{(\hat\alpha_i-\alpha_i)^2}{N_i^2}.
$$

Division changes the weighting of molecular errors. It also changes the function class because the intercept and the graph terms are multiplied by $N_i$ on reconstruction. Validate each candidate in the **original** units. Selecting the penalty on per-atom errors would change the decision rule a second time.

```python
# Shared implementation · fit scaling on training rows only
def fit_ridge(A, t, penalty):
    A, t = np.asarray(A, float), np.asarray(t, float)
    if A.ndim != 2 or t.shape != (len(A),) or penalty < 0:
        raise ValueError("Expected an n by p matrix, n-vector and nonnegative penalty")
    center, scale = A.mean(axis=0), A.std(axis=0)
    keep = scale > 0
    Z = (A[:,keep] - center[keep]) / scale[keep]
    u = t - t.mean()
    if penalty == 0:
        w = np.linalg.lstsq(Z, u, rcond=None)[0]
    else:
        G = Z.T @ Z + penalty * np.eye(Z.shape[1])
        w = np.linalg.solve(G, Z.T @ u)
    beta = np.zeros(A.shape[1])
    beta[keep] = w / scale[keep]
    intercept = t.mean() - center @ beta
    return beta, intercept

def predict(A, model):
    beta, intercept = model
    return np.asarray(A, float) @ beta + intercept

grid = np.logspace(-3, 5, 33)

def tune(A, y, train, valid):
    if np.any(train & valid):
        raise ValueError("Training and validation overlap")
    models = [fit_ridge(A[train], y[train], lam) for lam in grid]
    errors = np.array([np.abs(predict(A[valid], m)-y[valid]).mean() for m in models])
    best = int(errors.argmin())
    return models[best], grid[best], errors
```

```python
M=X.to_numpy(float)
for name,B in [("elements",X[atoms].to_numpy(float)),("graph",M)]:
    model,lam,curve=tune(B,alpha,train,valid)
    pred[name]=predict(B,model)
    print(name,"penalty",lam,"validation MAE",curve.min())
center,scale=alpha[train].mean(),alpha[train].std()
z=(alpha-center)/scale
normalized=fit_ridge(M[train],z[train],lam)
back=center+scale*predict(M,normalized)
print("Maximum rescaling difference",abs(back-pred["graph"]).max())
np.testing.assert_allclose(back,pred["graph"],atol=1e-8)

q=alpha/size
fits=[fit_ridge(M[train],q[train],g) for g in grid]
raw_val=[abs(size[valid]*predict(M[valid],fit)-alpha[valid]).mean() for fit in fits]
best=int(np.argmin(raw_val))
pred["per_atom"]=size*predict(M,fits[best])
print("Per-atom penalty and reconstructed validation MAE",grid[best],raw_val[best])
```

```text
elements penalty 10.0 validation MAE 2.010778347929494
graph penalty 10.0 validation MAE 1.4809697147149847
Maximum rescaling difference 5.684341886080802e-14
Per-atom penalty and reconstructed validation MAE 100.0 1.4916521928998672
```

## 6 · Measure error on molecules and within size groups

MAE and RMSE remain in cubic bohr. For a scale-free comparison with a **fixed training reference**, compute the following score separately for each population.

$$
S=1-\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{mean}}}.
$$

Zero matches that constant and a negative score is worse. This is an absolute-error skill score, distinct from the coefficient of determination.

```python
rows=[]
for split,mask in tests.items():
    denom=abs(pred["mean"][mask]-alpha[mask]).mean()
    for key,v in pred.items():
        e=v[mask]-alpha[mask]
        rows.append([key,split,abs(e).mean(),np.sqrt((e**2).mean()),e.mean(),
                     1-abs(e).mean()/denom])
scores=pd.DataFrame(rows,columns=["model","split","mae","rmse","bias","skill"])
print(scores.round(4).to_string(index=False))
scores.to_csv(out/"A06-metrics.csv",index=False,float_format="%.10g")
held=tests["random"]|tests["family"]
result=df[["id","split"]].assign(heavy=size.astype(int),alpha=alpha,**pred).loc[held]
result.to_csv(out/"A06-predictions.csv",index=False,float_format="%.10g")
print(result.assign(error=abs(result.graph-result.alpha)).groupby(
    ["split","heavy"]).error.agg(["size","mean"]).round(3).to_string())
```

```text
   model  split    mae   rmse   bias  skill
    mean random 6.4867 8.6247 0.1936 0.0000
    size random 5.4717 6.9798 0.0206 0.1565
elements random 2.2360 3.0915 0.0201 0.6553
   graph random 1.5768 2.1952 0.0181 0.7569
per_atom random 1.6363 2.2762 0.0216 0.7477
    mean family 5.5089 7.3837 1.6025 0.0000
    size family 4.7341 6.0886 1.7117 0.1407
elements family 2.7782 3.5620 1.7152 0.4957
   graph family 4.3017 4.7552 3.9802 0.2191
per_atom family 3.9367 4.4134 3.5812 0.2854
              size   mean
split  heavy
family 6         5  6.251
       7        15  4.589
       8        82  4.692
       9       541  4.217
random 6         8  1.233
       7        15  1.327
       8        96  1.440
       9       535  1.614
```

## 7 · Inspect the size dependence

Switch target models and populations. The left panel exposes predictions that collapse to one value per size. The right panel retains the signed errors and displays the number of molecules in each group. Small groups should not drive strong conclusions. Jitter only separates markers horizontally and has no effect on a prediction.

```python
def explore(model="graph",split="random"):
    mask=tests[split]
    x=alpha[mask]
    v=pred[model][mask]
    n=size[mask]
    jitter=np.random.default_rng(13).uniform(-.15,.15,len(x))
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    lo=min(x.min(),v.min())-1
    hi=max(x.max(),v.max())+1
    ax[0].plot([lo,hi],[lo,hi],ls="--",lw=1,color=ink)
    dots=ax[0].scatter(x,v,c=n,cmap="viridis",s=12,alpha=.6)
    fig.colorbar(dots,ax=ax[0],label="Heavy atoms",ticks=np.unique(n))
    ax[0].set(title=f"{model} · {split}",xlabel="QM9 (bohr³)",ylabel="Predicted (bohr³)")
    ax[1].axhline(0,color=ink,lw=1,ls="--")
    ax[1].scatter(n+jitter,v-x,color=teal,s=12,alpha=.4)
    unique,counts=np.unique(n,return_counts=True)
    ax[1].scatter(unique,[(v-x)[n==k].mean() for k in unique],marker="D",color=orange)
    ax[1].set_xticks(unique,[f"{k:.0f}\n({m})" for k,m in zip(unique,counts)],fontsize=8)
    ax[1].set(title="Diamonds show group bias",xlabel="Heavy atoms (sample count)",
              ylabel="Signed error (bohr³)")
    plt.show()
explore()
```

![A06-response · result 1](figures/A06-response-1.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
controls=show_control(explore,model=["graph","elements","size","mean","per_atom"],
                      split=["random","family"])
```

## 8 · What carried over?

Heavy-atom count alone gives 5.472 cubic bohr MAE on random non-nitriles. Elemental composition reduces it to 2.236 and the graph counts to 1.577. On held-out nitriles the graph model overestimates by 3.980 cubic bohr on average, while its MAE is 4.302. The elemental baseline wins there at 2.778. Dividing by size helps the graph model on that family but costs some accuracy on the random set.

The size table explains an important limitation. Of 654 random test molecules, 535 have nine heavy atoms. The totals mainly reflect performance near the upper boundary of QM9. Within that size group the heavy-atom baseline gives every molecule the same prediction. Any variation recovered by the other fits must come from additional features.

The data checks, centering, solver, selection rule and molecule-level error analysis transfer directly. The physical units, appropriate baseline and meaning of a large residual change. These results cannot establish transfer beyond nine heavy atoms or performance on frequency-dependent response. For an excited-state application, we would additionally need the state assignment and the electronic structure convention attached to every target.

[Return to the six investigations](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties)
