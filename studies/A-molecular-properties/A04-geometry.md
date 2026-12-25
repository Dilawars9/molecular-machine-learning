# A04 · How much does geometry buy us?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.ipynb) · [Full text](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.md) · [Study index](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/README.md)

At the screening stage we might have a SMILES string. After a geometry optimization we also know distances. The target remains the B3LYP dipole magnitude in debye for that particular [QM9](https://doi.org/10.1038/sdata.2014.22) structure. Does knowing **where** the atoms sit improve on knowing **which** atoms are bonded?

We compare four ridge fits. Start with A02's 20 counts, then add either a circular fingerprint or pair distances, then combine both. The fourth fit asks whether distances add information beyond a richer graph. We keep every molecule, split and validation search budget fixed. A03 has exposed these test labels. Treat the following comparisons as exploratory.

[Previous · A03](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.md) · [Rebuild the data](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data)

## Start a clean calculation

In Colab choose a CPU runtime and run in order. Locally use the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md). The first cell installs the chemistry tools in Colab. The numerical libraries already supplied there may differ from the reference versions. The checks below compare calculations directly.

```python
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "rdkit==2025.9.3", "ipywidgets>=8"])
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

## 1 · Align the two representations

The original XYZ record includes Mulliken charges. Excluding them matters because they depend on the same electronic calculation as the target. Here the only geometry inputs are atomic numbers and positions in Å. We also exclude the polarizability stored for A06. Use GDB ID to check row order and count atoms independently from the graph.

A ragged array of molecules is stored as one long coordinate array plus offsets. Row $i$ contains atoms from index $s_i$ through $s_{i+1}-1$. This saves padding and avoids treating padded zeros as atoms. The row index addresses an array, while `df.id` identifies the molecule.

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

```python
from time import perf_counter
mols = [Chem.MolFromSmiles(s) for s in df.smiles]
for i,m in enumerate(mols):
    z,r = geometry(i)
    assert sorted(z)==sorted(a.GetAtomicNum() for a in Chem.AddHs(m).GetAtoms())
i = np.flatnonzero(train)[0]
print("GDB ID", df.id[i], "atoms", len(geometry(i)[0]))
print("First three XYZ rows in Å\n",geometry(i)[1][:3])
print("Coordinates and atom numbers (bytes)", coords.nbytes+numbers.nbytes)
```

```text
GDB ID 124996 atoms 17
First three XYZ rows in Å
 [[ 0.19002764  1.54286115  0.15724484]
 [-0.0235393   0.07157636  0.08874668]
 [-1.13701459 -0.70780678  0.00614797]]
Coordinates and atom numbers (bytes) 2245100
```

## 2 · Give the graph more local detail

The count vector cannot distinguish many environments. A [Morgan fingerprint](https://rdkit.org/docs/GettingStartedInPython.html) begins from atom invariants, combines each atom's current label with its neighbors and bond types, and repeats the aggregation. Conceptually one iteration is

$$
h_i^{(t+1)}=H\left(h_i^{(t)},\mathrm{sort}[(b_{ij},h_j^{(t)}):j\in N(i)]\right).
$$

Here $H$ maps an environment to an integer identifier. Sorting removes dependence on neighbor enumeration. This schematic omits RDKit's exact atom invariants and redundant environment filtering. A radius of two includes local information up to two graph edges away. We use a compact 128-bit presence vector to keep the dense ridge solves inexpensive. A bit can represent multiple environments. The collision count below compares distinct sparse identifiers with occupied bits in the same molecule. Repeating an identical environment is a separate loss of multiplicity.

The fingerprint uses the source graph with implicit H. The distance representation uses every explicit atom. This difference is part of the input budget.

```python
from rdkit.Chem import rdFingerprintGenerator
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=128,includeChirality=False)
t0 = perf_counter()
fp = np.stack([generator.GetFingerprintAsNumPy(m) for m in mols])
fp_time = perf_counter()-t0
unique_ids = generator.GetSparseCountFingerprint(mols[i]).GetNonzeroElements()
print("Distinct IDs, active bits",len(unique_ids),fp[i].sum())
print("First occupied indices",np.flatnonzero(fp[i])[:10])
assert np.array_equal(fp[i],generator.GetFingerprintAsNumPy(
    Chem.RenumberAtoms(mols[i],list(reversed(range(mols[i].GetNumAtoms()))))))
```

```text
Distinct IDs, active bits 22 21
First occupied indices [ 6 16 17 19 33 39 41 49 51 53]
```

## 3 · Build a differentiable distance histogram from scratch

For each unordered atom pair, form $d_{ij}=\lVert R_i-R_j\rVert_2$. For each element pair $a,b$ and radial center $c_k$ count nearby distances with a Gaussian weight. Write $P_{ab}$ for the index pairs $i\lt j$ having those elements in either order.

$$
G_{abk}=\sum_{(i,j)\in P_{ab}}\exp\left[-\frac{(d_{ij}-c_k)^2}{2s^2}\right].
$$

A distance equal to the center contributes one. A distance one width away contributes about 0.607. With five allowed elements we have $5(5+1)/2=15$ unordered pair types and four centers, giving 60 continuous features. This soft histogram discards atom identities within each element type. The representation cannot generally recover a geometry uniquely.

Translation cancels in coordinate differences. For any orthogonal $Q$, $\lVert Qv\rVert^2=v^\mathsf{T}Q^\mathsf{T}Qv=v^\mathsf{T}v$. This includes reflections. Relabeling atoms permutes terms in each sum. These are appropriate symmetries for a dipole magnitude. A dipole vector would need a direction. Test all three invariances on actual geometries.

```python
from itertools import combinations_with_replacement
pairs = list(combinations_with_replacement([1,6,7,8,9],2))
index = {pair:k for k,pair in enumerate(pairs)}
centers = np.array([1.,2.,3.,4.5])
width = .5

def radial(z,r):
    a,b = np.triu_indices(len(z),1)
    distance = np.linalg.norm(r[a]-r[b],axis=1)
    kind = [index[tuple(sorted((x,y)))] for x,y in zip(z[a],z[b])]
    # One row per pair and one column per radial center
    weights = np.exp(-.5*((distance[:,None]-centers)/width)**2)
    hist = np.zeros((len(pairs),len(centers)))
    np.add.at(hist,kind,weights)
    return hist.ravel()

t0 = perf_counter()
G = np.stack([radial(*geometry(k)) for k in range(len(df))])
dist_time = perf_counter()-t0
rng = np.random.default_rng(47)
for k in np.flatnonzero(train)[:20]:
    z,r = geometry(k)
    Q,_ = np.linalg.qr(rng.normal(size=(3,3)))
    order = rng.permutation(len(z))
    for transform in (Q,Q @ np.diag([-1,1,1])):
        changed = radial(z[order],r[order]@transform.T + [3,-2,.5])
        np.testing.assert_allclose(changed,G[k],atol=1e-10)
print("Distance matrix of features",G.shape)
print("Extraction seconds, graph fingerprint and radial",round(fp_time,3),round(dist_time,3))
print("C–O radial counts",G[i].reshape(15,4)[index[6,8]].round(4))
```

```text
Distance matrix of features (5000, 60)
Extraction seconds, graph fingerprint and radial 0.03 0.235
C–O radial counts [1.634  4.3412 3.4235 1.4907]
```

`np.triu_indices` prevents self terms and double counting. `np.add.at` handles repeated pair types correctly. Buffered advanced indexing like `hist[kind] += weights` can lose updates. The radial features cost $O(N^2K)$ operations for $N$ atoms and $K$ centers. The measured seconds exclude parsing and every geometry optimization.

## 4 · Compare like with like

Use the training scales and validation-selected ridge penalty from the same algorithm in each fit. We drop zero-variance columns, including the unsupported nitrile count. Extra rare features may have small standard deviations, so a single unusual test environment can have a large standardized value. Check the tail as well as the mean. Fit penalties independently because appending columns changes the regularization problem.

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
C = X.to_numpy(float)
designs = {"counts":C, "counts+bits":np.c_[C,fp], "counts+3D":np.c_[C,G],
           "all":np.c_[C,fp,G]}
pred, records = {}, []
for key,M in designs.items():
    fit,lam,v = tune(M,y,train,valid)
    pred[key] = predict(M,fit)
    for split,mask in tests.items():
        e = abs(pred[key][mask]-y[mask])
        records.append([key,M.shape[1],lam,v.min(),split,e.mean(),np.quantile(e,.95)])
scores = pd.DataFrame(records,columns=["model","p","lambda","validation","split","mae","p95"])
print(scores.round(4).to_string(index=False))
assert np.isclose(scores.iloc[0].mae,.83662646,atol=1e-6)
scores.to_csv(out/"A04-metrics.csv",index=False,float_format="%.10g")
held = tests["random"]|tests["family"]
df[["id","split","mu_D"]].assign(**pred).loc[held].to_csv(
    out/"A04-predictions.csv",index=False,float_format="%.10g")
```

```text
      model   p    lambda  validation  split    mae    p95
     counts  20   31.6228      0.8352 random 0.8366 2.4573
     counts  20   31.6228      0.8352 family 1.8533 3.4212
counts+bits 148 1000.0000      0.8503 random 0.8445 2.2881
counts+bits 148 1000.0000      0.8503 family 2.1267 3.8212
  counts+3D  80   17.7828      0.7918 random 0.7599 2.1480
  counts+3D  80   17.7828      0.7918 family 2.0342 3.5637
        all 208    5.6234      0.8156 random 0.7535 2.0934
        all 208    5.6234      0.8156 family 1.9534 3.6137
```

For each pair of models subtract absolute errors **on the same molecule**, then bootstrap the mean difference. This holds molecular difficulty fixed across the comparison. A negative value favors adding geometry. These intervals describe test sampling variation with fitted models held fixed.

```python
for key,mask in tests.items():
    draw = np.random.default_rng(45).integers(mask.sum(),size=(2000,mask.sum()))
    for before,after in [("counts","counts+3D"),("counts+bits","all")]:
        delta = abs(pred[after][mask]-y[mask])-abs(pred[before][mask]-y[mask])
        print(key,before,"→",after,"ΔMAE and 95% interval (D)",
              round(delta.mean(),4),np.quantile(delta[draw].mean(1),[.025,.975]).round(4))
```

```text
random counts → counts+3D ΔMAE and 95% interval (D) -0.0768 [-0.1083 -0.0438]
random counts+bits → all ΔMAE and 95% interval (D) -0.091 [-0.1251 -0.0546]
family counts → counts+3D ΔMAE and 95% interval (D) 0.1809 [0.1494 0.2127]
family counts+bits → all ΔMAE and 95% interval (D) -0.1733 [-0.207  -0.1401]
```

## 5 · See what a rotation changes

Select a training molecule and rotate around the z axis. Circle size and color distinguish the elements. For display only, connect pairs closer than 1.2 times the sum of their covalent radii. These lines are geometric guides and carry no bond orders. The 2D projection on the left can change appreciably while the full 3D distances on the right remain fixed. Each colored tile sums pair weights. Empty element pairs remain zero.

```python
def explore(row=0,angle=30):
    i = np.flatnonzero(train)[row]
    z,r = geometry(i)
    theta = np.deg2rad(angle)
    c,s = np.cos(theta),np.sin(theta)
    rot = (r-r.mean(0)) @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
    h = radial(z,rot)
    fig,ax = plt.subplots(1,2,figsize=(9,4.5),layout="constrained")
    elements = {1:"H",6:"C",7:"N",8:"O",9:"F"}
    radii = np.array([Chem.GetPeriodicTable().GetRcovalent(int(k)) for k in z])
    for a,b in zip(*np.triu_indices(len(z),1)):
        if np.linalg.norm(rot[a]-rot[b]) < 1.2*(radii[a]+radii[b]):
            ax[0].plot(*rot[[a,b],:2].T,color="#bfccd2",lw=1.8,zorder=0)
    for (k,label),color in zip(elements.items(),["#909ca6",ink,"#4659c8",orange,teal]):
        if k in z:
            ax[0].scatter(*rot[z==k,:2].T,s=30+13*k,c=color,label=label)
    ax[0].axis("equal")
    ax[0].legend(frameon=False,ncol=5,fontsize=8,loc="lower center",bbox_to_anchor=(.5,-.26))
    ax[0].set(title=f"QM9 {df.id[i]} · xy projection",xlabel="x (Å)",ylabel="y (Å)")
    img=ax[1].imshow(h.reshape(15,4),aspect="auto",cmap="viridis")
    ax[1].set_yticks(range(15),[elements[a]+"–"+elements[b] for a,b in pairs],fontsize=8)
    ax[1].set_xticks(range(4),centers)
    ax[1].set(xlabel="Radial center (Å)",title=f"Max change {max(abs(h-G[i])):.1e}")
    fig.colorbar(img,ax=ax[1],label="Weighted pairs")
    plt.show()
explore()
```

![A04-geometry · result 1](figures/A04-geometry-1.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
controls = show_control(explore,row=widgets.IntSlider(max=int(train.sum()-1),continuous_update=False),
                        angle=widgets.IntSlider(min=0,max=360,value=30,continuous_update=False))
```

## 6 · Price the extra input

Adding distances to the 20 counts reduces random-test MAE by 0.077 D, but increases nitrile MAE by 0.181 D. With bits already included, distances reduce nitrile MAE by 0.173 D. Those conclusions coexist because adding the compact fingerprint alone made the nitrile predictions considerably worse. The counts-only model still has the lowest nitrile MAE of these four.

Validation favors counts plus distances (0.792 D). Although all features together give a slightly smaller random-test error, choosing a model from that difference would use the test set for selection. These representations demonstrate the value of a particular distance summary conditional on the graph baseline. They do not establish a general ranking of 2D and 3D models.

If coordinates already exist, only the feature and inference costs are incremental. If we begin from a graph, each reference geometry requires its own optimization. For a batch of $M$ structures with average optimization cost $t_g$, add $M t_g$ CPU time. For 5,000 structures even an assumed one minute each would add about 83 CPU hours. This is an illustration, not a measured QM9 timing. A converged calculation may already provide a dipole. A practical next comparison would generate low-cost conformers without consulting the reference labels, then measure the loss from replacing the optimized geometries.

The [cyclic-molecule study in Chemical Science](https://doi.org/10.1039/D5SC04079E) compared 2D models and a fine-tuned 3D model on different electronic targets including redox potentials. Here the model family stays fixed and only the representation changes. Different chemistry, targets and splits preclude a direct numerical comparison.

[Continue to A05 · Trees and ensembles](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.md)
