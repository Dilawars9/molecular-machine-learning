# A03 · Does the model recognize unfamiliar chemistry?

[Open in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.md)

We have 5,000 reference molecules. We know how to fit a line in a space of atom and environment counts. The research decision is whether those predictions can prioritize new calculations. The cost of a mistake depends on which molecules will be screened.

[Previous · Ridge regression](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.md) · [QM9](https://doi.org/10.1038/sdata.2014.22) · [Split recipe](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data)

## Protocol fixed before evaluation

- Train once on 3,050 non-nitriles. Select the penalty independently for each representation by MAE on 653 other non-nitriles.
- Preserve both constants, the composition ridge and the connectivity ridge. Keep all four results. Do not clip negative estimates or refit on validation rows.
- Apply those same predictors to 654 random held-out non-nitriles and 643 held-out nitriles. Report the two populations separately.
- Use MAE in D as the primary metric. Report signed bias, RMSE and the 95th percentile of absolute error to distinguish direction and tails. Estimate paired differences with 2,000 molecule bootstrap replicates.
- Treat any investigation prompted by the residuals as exploratory. Changing a descriptor after seeing these results would require new independent data for confirmation.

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
    revision = "a454797d21a80b0d0047495ae52cdfb4d81bf1ee"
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
```

```text
NumPy 2.4.3 RDKit 2025.09.3 sklearn 1.7.2
split
train         3050
random         654
validation     653
family         643
```

## 1 · Rebuild the inputs and estimator

An independent replay needs the exact column definitions, the fitted transformation and the rule that chose the penalty. Each row has five elemental counts and fifteen overlapping environment counts. Nitrile is absent in the development set, so the scaler must drop that column. Retain its raw value to diagnose the model's domain.

The `fit_ridge` function solves $(Z^\mathsf T Z+\lambda I)w=Z^\mathsf T(t-\bar t)$ for training-standardized columns, returning coefficients in raw feature units. Refer to A02 for the derivative and solver checks. Rerunning these cells avoids depending on another notebook's memory.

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

## 2 · Select on validation data and keep the tests separate

Compare nested feature sets. Composition contains only atom counts. Connectivity adds the SMARTS counts. The regularization search budget stays identical, so we can attribute a paired difference to the full change in fitted pipeline. It does not isolate a causal effect of any one functional group.

```python
matrices = {"counts":X[atoms].to_numpy(float), "graph":X.to_numpy(float)}
random_test = df.split.eq("random").to_numpy()
family_test = df.split.eq("family").to_numpy()
tests = {"random":random_test, "family":family_test}
assert np.all(np.stack([train,valid,*tests.values()]).sum(axis=0)==1)
assert len(set(df.identity))==len(df)
assert not X.loc[train|valid,"nitrile"].any()
pred = {"mean":np.full(len(y),y[train].mean()),
        "median":np.full(len(y),np.median(y[train]))}
chosen = {}
for name, A in matrices.items():
    model, penalty, val_curve = tune(A,y,train,valid)
    pred[name] = predict(A,model)
    chosen[name] = penalty
    print(name, "selected penalty",round(penalty,5),
          "validation MAE",round(val_curve.min(),5))
    assert np.isfinite(pred[name]).all()
print("Mean, median constants (D)",pred["mean"][0],pred["median"][0])
```

```text
counts selected penalty 0.001 validation MAE 0.93646
graph selected penalty 31.62278 validation MAE 0.83521
Mean, median constants (D) 2.488428393442623 2.2560000000000002
```

## 3 · Manufacture a failure on development data

Suppose a parser emits a second representation for every molecule, such as another SMILES ordering, and we split rows independently. A validation molecule might now have an identical training neighbor. To measure this effect cleanly, duplicate the **training pool only**, assign the two copies the same descriptor vector and label, and compare one-nearest-neighbor predictions. Keep a fixed query set. In the contaminated version each query is also available as its own training copy.

For a query $x$ choose $j^{\star}=\arg\min_j\sum_k((x_k-x_{jk})/s_k)^2$ and predict $y_{j^{\star}}$. A zero distance does not guarantee that the label is the same because different structures can collide. A tie between a contaminated duplicate and a different isomer depends on neighbor order. This is a deliberately severe positive control for leakage.

```python
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

idx = np.random.default_rng(318).permutation(np.flatnonzero(train))
query, base = idx[:500], idx[500:]
def neighbor_audit(ref, ask):
    A = matrices["graph"]
    scaler = StandardScaler().fit(A[ref])
    engine = NearestNeighbors(n_neighbors=1,algorithm="brute").fit(scaler.transform(A[ref]))
    distances, position = engine.kneighbors(scaler.transform(A[ask]))
    neighbor = ref[position[:,0]]
    return distances[:,0], neighbor

def demo(ref):
    d, near = neighbor_audit(ref,query)
    print("overlap, exact descriptor matches, MAE (D)",
          len(set(ref)&set(query)), int((d<1e-6).sum()),
          round(np.abs(y[query]-y[near]).mean(),4))
demo(base)
demo(np.r_[query,base])
assert not set(query)&set(base)
```

```text
overlap, exact descriptor matches, MAE (D) 0 205 0.9272
overlap, exact descriptor matches, MAE (D) 500 500 0.055
```

Here the contaminated run makes the apparent error much smaller. The 205 exact descriptor matches in the clean case reflect feature collisions, even though the molecular IDs are disjoint. For equal distances the particular neighbor selected can vary by library version.

The contaminated reference set changes the scaler too. This demonstration exposes the consequence of reusing identities. Its numerical size cannot be subtracted as a correction to the real ridge scores. For a trajectory, even different geometries can be near-duplicates in time. Keep related trajectories or whole initial-condition groups together. For broader split design see [MoleculeNet](https://doi.org/10.1039/C7SC02664A) and [leakage in scientific ML](https://doi.org/10.1016/j.patter.2023.100804).

## 4 · Reveal both tests

For the $m$ held-out molecules let $e_i=\hat y_i-y_i$. Squaring assigns greater influence to large misses. Taking the root restores debye. Bias preserves the sign lost by both absolute and squared errors.

$$
\mathrm{MAE}=\frac{1}{m}\sum_i |e_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{m}\sum_i e_i^2},\qquad
\mathrm{bias}=\frac{1}{m}\sum_i e_i.
$$

Expand $e_i=(e_i-\bar e)+\bar e$. The cross term sums to zero, giving $\mathrm{RMSE}^2=\mathrm{Var}(e)+\bar e^2$ with divisor $m$. This separates a population-wide shift from residual spread. A small mean bias can still hide large individual errors. Percentage errors would be unstable near zero dipole.

```python
def metrics(e):
    e = np.asarray(e)
    assert e.ndim==1 and np.isfinite(e).all()
    rmse = np.sqrt(np.mean(e**2))
    assert np.isclose(rmse**2,e.var()+e.mean()**2)
    return dict(mae=np.abs(e).mean(),rmse=rmse,bias=e.mean(),
                p95=np.quantile(abs(e),.95))

rows = []
for split, mask in tests.items():
    for key, values in pred.items():
        rows.append(dict(split=split,model=key,n=int(mask.sum()),
                         **metrics(values[mask]-y[mask])))
scores = pd.DataFrame(rows)
print(scores.round(4).to_string(index=False))
print("Negative graph predictions on tests", int((pred["graph"][random_test|family_test]<0).sum()))
```

```text
 split  model   n    mae   rmse    bias    p95
random   mean 654 1.1150 1.4497  0.0356 2.5364
random median 654 1.0924 1.4625 -0.1968 2.7688
random counts 654 0.9086 1.2418  0.0570 2.3627
random  graph 654 0.8366 1.1774  0.0558 2.4573
family   mean 643 1.7908 2.0658 -1.6942 3.4918
family median 643 1.9952 2.2603 -1.9266 3.7242
family counts 643 1.6906 1.9579 -1.4626 3.2032
family  graph 643 1.8533 2.1063 -1.6495 3.4212
Negative graph predictions on tests 0
```

## 5 · Quantify the difference on matched molecules

For each molecule compute $d_i=|e_{i,\mathrm{graph}}|-|e_{i,\mathrm{counts}}|$. A negative mean favors connectivity. Sampling two independent sets for these two models would break the shared-molecule pairing. Instead draw $m$ indices with replacement and average the corresponding $d_i$ for each replicate. The interval below is the central 95% of replicates.

These are conditional intervals for a fixed trained pipeline, assuming exchangeable molecule draws within each population. They omit variability due to training-set choice, tuning, correlated chemical series and electronic-structure method. They are not confidence bounds on an individual molecule. See [Efron and Tibshirani](https://doi.org/10.1201/9780429246593).

```python
def paired(mask, seed=716):
    a = abs(pred["graph"][mask]-y[mask])
    b = abs(pred["counts"][mask]-y[mask])
    m = len(a)
    ids = np.random.default_rng(seed).integers(m,size=(2000,m))
    for label, z in [("graph",a),("graph minus counts",a-b)]:
        means = z[ids].mean(axis=1)
        print(label, round(z.mean(),4), "95% interval",np.quantile(means,[.025,.975]).round(4))
for name, mask in tests.items():
    print(name)
    paired(mask)
```

```text
random
graph 0.8366 95% interval [0.7738 0.9028]
graph minus counts -0.072 95% interval [-0.102  -0.0409]
family
graph 1.8533 95% interval [1.7757 1.9284]
graph minus counts 0.1628 95% interval [0.1394 0.1852]
```

## 6 · Read the error pattern

The diagonal in the first panel is exact prediction. A point below it is an underestimate. The second panel uses predicted values on the horizontal axis so the residual is easy to interpret at a proposed screening threshold. Both panels use the **same** fitted model. Marker color indicates the test population.

```python
def diagnostics(model="graph"):
    fig,ax = plt.subplots(1,2,figsize=(10.6,4),layout="constrained")
    mask = random_test|family_test
    hi = max(y[mask].max(),pred[model][mask].max())+.3
    lo = min(0.,pred[model][mask].min())-.15
    ax[0].plot([lo,hi],[lo,hi],color=ink,lw=1,ls="--")
    ax[1].axhline(0,color=ink,lw=1,ls="--")
    for (key,m),color,label in zip(tests.items(),[teal,orange],["Non-nitriles","Nitriles"]):
        v = pred[model][m]
        ax[0].scatter(y[m],v,s=11,c=color,alpha=.54,label=label,edgecolors="none")
        ax[1].scatter(v,v-y[m],s=11,c=color,alpha=.54,edgecolors="none")
    ax[0].set(xlim=(lo,hi),ylim=(lo,hi),xlabel="QM9 dipole (D)",ylabel="Prediction (D)",
              title="Reference versus prediction")
    ax[0].legend(frameon=False,loc="upper left")
    ax[1].set(xlabel="Prediction (D)",ylabel="Prediction − reference (D)",title="Signed errors")
    plt.show()
diagnostics()
```

![A03-errors · result 1](figures/A03-errors-1.png)

## 7 · Trace a large miss back to a structure

Measure the nearest training distance using only columns with nonzero training spread. A second diagnostic flags the dropped nitrile feature. Without it, a completely unseen environment may look close to a familiar one. Euclidean distance in a collection of correlated counts is a heuristic. It supplies no calibrated probability.

The viewer shows the queried molecule and its closest training neighbor. Labels on the neighbor are for diagnosis only. The trained regression has no lookup step. Switch predictors, change population, and inspect both tails by changing the rank. An interactive change here never retrains a model.

```python
from scipy.spatial.distance import cdist
A = matrices["graph"]
active = A[train].std(axis=0)>0
scaler = StandardScaler().fit(A[train][:,active])
idx_test = np.flatnonzero(random_test|family_test)
dist = cdist(scaler.transform(A[idx_test][:,active]),scaler.transform(A[train][:,active]))
neighbor = np.full(len(y),-1)
radius = np.full(len(y),np.nan)
neighbor[idx_test] = np.flatnonzero(train)[dist.argmin(axis=1)]
radius[idx_test] = dist.min(axis=1)
assert train[neighbor[idx_test]].all()
result = df.loc[idx_test,["id","smiles","split","mu_D"]].copy()
for key,values in pred.items():
    result[key] = values[idx_test]
result["residual_D"] = result.graph-result.mu_D
result["nearest_id"] = df.id.to_numpy()[neighbor[idx_test]]
result["distance"] = radius[idx_test]
print(result.loc[result.residual_D.abs().nlargest(4).index].round(3).to_string(index=False))

def inspect_case(population="family", model="graph", rank=1):
    group = np.flatnonzero(tests[population])
    error = pred[model]-y
    i = group[np.argsort(-abs(error[group]),kind="stable")[rank-1]]
    j = neighbor[i]
    fig,axes = plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,k,role in zip(axes,[i,j],["Test","Training neighbor"]):
        ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(df.smiles[k]),size=(320,250)))
        ax.set_title(f"{role} · {df.id[k]}\nQM9 {y[k]:.3f} D")
        ax.axis("off")
    ax=axes[2]
    ax.scatter(y[group],error[group],s=10,color=teal,alpha=.35)
    ax.scatter(y[i],error[i],s=55,color=orange)
    ax.axhline(0,lw=1,color=ink,ls=":")
    ax.set(xlabel="QM9 dipole (D)",ylabel="Signed error (D)",
           title=f"Prediction {pred[model][i]:.3f} D\nDistance {radius[i]:.2f}")
    plt.show()
inspect_case()
```

```text
    id                     smiles  split   mu_D  mean  median  counts  graph  residual_D  nearest_id  distance
 60718 CN(C=[NH2+])C(=N)C([O-])=O random 13.154 2.488   2.256   3.945  4.754      -8.400       60717     2.716
  9986      [NH2+]=CN[C-](C#N)C#N family 10.243 2.488   2.256   3.535  3.033      -7.210       56471     3.416
 29883           CN1C=NC(=O)C=C1N random  8.801 2.488   2.256   3.431  3.494      -5.307       26866     0.751
116822               CCCC#CC#CC#N family  6.678 2.488   2.256   1.984  1.590      -5.088        9020     1.193
```

![A03-errors · result 2](figures/A03-errors-2.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
view = show_control(diagnostics, model=list(pred)[::-1])
case = show_control(inspect_case,population=["family","random"],model=list(pred)[::-1],
                    rank=widgets.IntSlider(min=1,max=min(m.sum() for m in tests.values()),
                                           continuous_update=False))
```

## 8 · Preserve the evidence

Save all held-out predictions, including the unflattering ones. The CSV pairs each test ID with its reference, four estimates and nearest training ID. The index used internally by pandas is local to this session. The GDB ID remains the join key across software. In Colab these files stay in the runtime working directory until downloaded.

```python
out = Path("runs") if Path("tools/subset.py").exists() else Path.cwd()
out.mkdir(exist_ok=True)
result.to_csv(out/"predictions.csv",index=False,float_format="%.10g")
scores.to_csv(out/"metrics.csv",index=False,float_format="%.10g")
check = pd.read_csv(out/"predictions.csv")
assert len(check)==1297 and check.id.is_unique
for (s,k), r in scores.set_index(["split","model"]).iterrows():
    part = check[check.split==s]
    assert abs((part[k]-part.mu_D).abs().mean()-r.mae)<1e-7
print("Recomputed all eight MAEs from the written predictions.")
```

```text
Recomputed all eight MAEs from the written predictions.
```

## 9 · What I would trust for screening

For held-out non-nitriles the environment counts reduce MAE from **0.909 to 0.837 D**. The paired change is −0.072 D with a conditional 95% interval from −0.102 to −0.041 D. Yet the 95th percentile of absolute error rises from 2.363 to 2.457 D. A ranking workflow that cannot tolerate rare large misses needs a different acceptance criterion.

For nitriles the change reverses sign. MAE increases from **1.691 to 1.853 D**, a difference of +0.163 D with interval +0.139 to +0.185 D. The connectivity model even performs worse than the training mean on MAE. Its signed bias is −1.650 D. The systematic underestimate is visible as orange points below the diagonal. This is evidence against using this trained model for quantitative nitrile screening.

**Read one failure.** QM9 9986 has two nitrile groups and formal charge separation. The reference is 10.243 D and the model returns about 3.033 D. Its nearest training structure, 56471, has a carbonyl and a terminal alkyne. The counts fail to encode the original charge arrangement. As an additional check, QM9 60718 has no nitrile and also has formal charge separation. Its absolute error is about 8.4 D. Failure on highly polar structures is broader than an isolated motif.

**Limits of that interpretation.** All nitriles lack training support, so a nitrile indicator cannot acquire a fitted weight. Other feature distributions differ too. We cannot infer from two test populations that one missing coefficient caused the entire shift. To investigate, reserve a fresh nitrile test pool and vary nitrile coverage in training at a fixed labeling budget. Compare charge-aware and original features on identical rows, and stratify by formal charge separation. Preserve this first run as the historical comparison.

**Transfer to dynamics.** Replace molecule ID with independent initial-condition ID when resampling a trajectory observable. A thousand nearby frames from one trajectory cannot establish the uncertainty of a branching fraction across trajectories. Decide which observation is independent before choosing either a split or a bootstrap.

[Study home](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties) · [Numerical results](https://github.com/Dilawars9/molecular-machine-learning/tree/main/runs)

[Continue to A04 · Geometry and fingerprints](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.md)
