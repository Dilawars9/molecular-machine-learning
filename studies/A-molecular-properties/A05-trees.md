# A05 · When is a nonlinear model worth fitting?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.ipynb) · [Full text](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.md) · [Study index](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/README.md)

A linear model assigns a fixed change in dipole to an additional carbonyl count. In a molecule with several carbonyls the dipole vectors may reinforce or cancel. A split on a second feature can change a prediction conditional on the first. Does that flexibility help when we train and test on the same graph counts as A02?

We will build a regression stump from the training residuals, verify it with scikit-learn, assemble an additive model one correction at a time, and compare that construction with averaging randomized trees. Keep geometry out of this experiment. We already inspected these test sets in [A03](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.md), so comparisons are exploratory.

[Previous · Geometry](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.md) · [QM9 reference](https://doi.org/10.1038/sdata.2014.22)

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

## 1 · Define the inputs and the first residual

Use the 20 integer counts from the source SMILES. Trees compare a column with a threshold, so a strictly increasing rescaling preserves which training rows can go left or right. There is no need to standardize these counts for the tree fit. Keep validation and both test sets outside split selection.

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
A = X.to_numpy(float)
T,t = A[train],y[train]
start = t.mean()
residual = t-start
print("Initial prediction (D)",start)
print("Target and correction (D)\n",np.c_[t[:4],residual[:4]])
print("Unique carbonyl counts",np.unique(X.loc[train,"carbonyl"]))
```

```text
Initial prediction (D) 2.488428393442623
Target and correction (D)
 [[ 2.9603      0.47187161]
 [ 1.0555     -1.43292839]
 [ 1.4076     -1.08082839]
 [ 1.0117     -1.47672839]]
Unique carbonyl counts [0 1 2 3]
```

Here a **correction** is target minus prediction. It is the negative of A03's signed prediction error. Reversing that sign while keeping an additive update would move the model uphill.

## 2 · Derive a one-split regression tree

For a node $S$ with targets $r_i$, a constant $c$ minimizes $\sum_{i\in S}(r_i-c)^2$ at the node mean. Expand the square at this minimum. With sample count $n$, sum $s$ and sum of squares $q$,

$$
\mathrm{SSE}(S)=q-2(s/n)s+n(s/n)^2=q-s^2/n.
$$

A split partitions $S$ into disjoint $L$ and $R$. Because $q_L+q_R=q$, the gain reduces to

$$
G=\frac{s_L^2}{n_L}+\frac{s_R^2}{n_R}-\frac{s^2}{n}
=\frac{n_L n_R}{n}(\bar r_L-\bar r_R)^2.
$$

The second form explains why a dramatic difference in the mean of a tiny leaf need not win. Require at least 20 training molecules on each side. Enumerate midpoints between distinct counts. No training molecule is exactly on a midpoint of adjacent distinct values. A constant column supplies no candidates.

```python
def splits(M,r,minimum=20):
    rows=[]
    for j,col in enumerate(M.T):
        values=np.unique(col)
        for cut in (values[1:]+values[:-1])/2:
            left=col<=cut
            nl=int(left.sum())
            nr=len(r)-nl
            if min(nl,nr)<minimum:
                continue
            a,b=r[left].mean(),r[~left].mean()
            gain=nl*nr/len(r)*(a-b)**2
            rows.append((j,cut,nl,nr,a,b,gain))
    if not rows:
        raise ValueError("No admissible split")
    return sorted(rows,key=lambda row:-row[-1])

def apply_stump(M,node):
    j,cut,_,_,a,b,_=node
    return np.where(M[:,j]<=cut,a,b)

candidates=splits(T,residual)
table=pd.DataFrame(candidates,columns=["j","cut","left","right","mean_L","mean_R","gain"])
table["feature"]=X.columns[table.j]
print(table.head(6).round(4).to_string(index=False))
winner=candidates[0]
step=apply_stump(T,winner)
decrease=residual@residual - (residual-step)@(residual-step)
np.testing.assert_allclose(decrease,winner[-1])
print("Leaf predictions including the intercept",start+np.array(winner[4:6]))
```

```text
 j  cut  left  right  mean_L  mean_R      gain  feature
 5  0.5  1931   1119 -0.4635  0.7999 1130.7853 carbonyl
 0  6.5  1548   1502  0.5592 -0.5763  982.9768        C
 0  7.5  2478    572  0.2545 -1.1027  856.1215        C
 1  9.5  1521   1529  0.5100 -0.5073  789.1413        H
 1 11.5  2310    740  0.2783 -0.8688  737.5081        H
 2  0.5  1371   1679 -0.5178  0.4228  667.6654        N
Leaf predictions including the intercept [2.0249131  3.28829258]
```

A stump has two possible predictions. Check them on all molecules against the [decision tree implementation](https://scikit-learn.org/1.7/modules/tree.html). The library stores node impurity as a mean, so multiply by sample counts before comparing the gain. When two features induce exactly the same partition, their displayed names can differ.

```python
from sklearn.tree import DecisionTreeRegressor
tree=DecisionTreeRegressor(max_depth=1,min_samples_leaf=20,random_state=9).fit(T,residual)
np.testing.assert_allclose(tree.predict(A),apply_stump(A,winner),atol=1e-10)
tr=tree.tree_
sse=tr.impurity*tr.n_node_samples
np.testing.assert_allclose(sse[0]-sse[1:].sum(),winner[-1])
print("Verified root",X.columns[tr.feature[0]],tr.threshold[0],"gain (D²)",round(winner[-1],3))
```

```text
Verified root carbonyl 0.5 gain (D²) 1130.785
```

## 3 · Boost the residuals

Treat each prediction $F_i$ as a coordinate of a vector. For the half squared loss, $\frac{\partial}{\partial F_i}\left[(y_i-F_i)^2/2\right]=F_i-y_i$. The desired correction is the negative gradient $y_i-F_i$. Each stage chooses a tree $h_m$ that approximates this correction using training data.

$$
F_0=\bar y_{\mathrm{train}},\qquad
F_m(x)=F_{m-1}(x)+\eta h_m(x).
$$

For fixed leaves, predicting the mean residual in each leaf gives the least-squares step. Shrinkage $0\lt\eta\leq 1$ takes a fraction of that step. If two rows have identical counts every tree routes them together. Increasing the number of trees cannot overcome that information loss.

Manually fit twelve stages. Each update uses training residuals only. Predict on the other rows to track generalization. The first few training errors should decline, but MAE need not decrease monotonically under a squared-loss objective.

```python
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
eta=.1
F=np.full(len(y),start)
history=[]
for m in range(12):
    node=splits(T,t-F[train])[0]
    F+=eta*apply_stump(A,node)
    history.append([m+1,X.columns[node[0]],node[1],
                    np.mean((F[train]-t)**2),abs(F[valid]-y[valid]).mean()])
print(pd.DataFrame(history,columns=["round","feature","cut","train_MSE","val_MAE"])
      .round(4).to_string(index=False))
assert np.all(np.diff([r[3] for r in history])<=1e-9)
small=GradientBoostingRegressor(n_estimators=12,learning_rate=eta,max_depth=1,
            min_samples_leaf=20,random_state=9).fit(T,t)
np.testing.assert_allclose(F,small.predict(A),atol=1e-8)
```

```text
 round  feature  cut  train_MSE  val_MAE
     1 carbonyl  0.5     2.0451   1.0536
     2        C  6.5     1.9872   1.0395
     3 carbonyl  0.5     1.9330   1.0169
     4        C  6.5     1.8886   1.0066
     5 carbonyl  0.5     1.8469   0.9887
     6        C  7.5     1.8106   0.9761
     7 carbonyl  0.5     1.7786   0.9615
     8        C  6.5     1.7495   0.9543
     9        N  0.5     1.7239   0.9487
    10 carbonyl  0.5     1.6998   0.9368
    11        H  9.5     1.6775   0.9317
    12        C  7.5     1.6573   0.9228
```

## 4 · Compare averaging and sequential corrections

A random forest builds trees on bootstrap samples and considers random subsets of columns at each split. Its predictor is the average of $B$ trees. If individual predictions have variance $\sigma^2$ and equal pairwise correlation $\rho$, summing variances and covariances gives

$$
\mathrm{Var}\left(\frac{1}{B}\sum_b f_b\right)
=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).
$$

This is an illustrative exchangeable-tree calculation. It explains the motivation for random feature subsets. The correlation term survives even with many trees. Boosting instead fits sequentially dependent corrections. Depth one produces an additive function of the individual columns. Greater depth permits interactions along a path.

Use fixed, modest configurations from [scikit-learn's ensemble guide](https://scikit-learn.org/1.7/modules/ensemble.html). Each seed permutes the training pool. For that seed, larger training sets include all earlier rows, and both methods see identical subsets. Variation includes sample selection at small sizes and algorithmic randomness. At full size the molecules are fixed. We do not select a lucky seed.

```python
def learners(seed):
    return {
        "forest": RandomForestRegressor(n_estimators=80,min_samples_leaf=4,
                   max_features=.65,random_state=seed,n_jobs=1),
        "boost": GradientBoostingRegressor(n_estimators=120,learning_rate=.05,
                  max_depth=3,min_samples_leaf=8,random_state=seed)
    }

sizes=[200,600,1500,len(t)]
curves=[]
full={"forest":[],"boost":[]}
for seed in [11,23,51]:
    order=np.random.default_rng(seed).permutation(len(t))
    for size in sizes:
        subset=order[:size]
        for name,reg in learners(seed).items():
            reg.fit(T[subset],t[subset])
            curves.append([seed,size,name,
                           abs(reg.predict(T[subset])-t[subset]).mean(),
                           abs(reg.predict(A[valid])-y[valid]).mean()])
            if size==len(t):
                full[name].append(reg)
curve=pd.DataFrame(curves,columns=["seed","size","model","train","validation"])
print(curve.groupby(["model","size"]).validation.agg(["mean","std"]).round(4).to_string())
curve.to_csv(out/"A05-learning.csv",index=False)
forest=full["forest"][0]
average=np.mean([tree.predict(A[valid]) for tree in forest.estimators_],axis=0)
np.testing.assert_allclose(average,forest.predict(A[valid]))
```

```text
               mean     std
model  size
boost  200   0.8983  0.0225
       600   0.8273  0.0098
       1500  0.8026  0.0014
       3050  0.7787  0.0000
forest 200   0.8566  0.0041
       600   0.8116  0.0097
       1500  0.7791  0.0095
       3050  0.7531  0.0019
```

## 5 · Compare the same held-out molecules

Rebuild A02's standardized ridge using the validation-selected penalty. Average the three full-size fits for each tree family before measuring test errors. MAE of the averaged prediction can differ from the mean of three MAEs. These configurations illustrate algorithms at specific budgets. There is no exhaustive search for a winner.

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
linear,penalty,_=tune(A,y,train,valid)
pred={"ridge":predict(A,linear),"stumps":F}
for key,models in full.items():
    pred[key]=np.mean([reg.predict(A) for reg in models],axis=0)
records=[]
for key,v in pred.items():
    for split,mask in tests.items():
        e=v[mask]-y[mask]
        records.append([key,split,abs(e).mean(),e.mean(),np.quantile(abs(e),.95)])
scores=pd.DataFrame(records,columns=["model","split","mae","bias","p95"])
print(scores.round(4).to_string(index=False))
scores.to_csv(out/"A05-metrics.csv",index=False,float_format="%.10g")
df[["id","split","mu_D"]].assign(**pred).loc[tests["random"]|tests["family"]].to_csv(
    out/"A05-predictions.csv",index=False,float_format="%.10g")
```

```text
 model  split    mae    bias    p95
 ridge random 0.8366  0.0558 2.4573
 ridge family 1.8533 -1.6495 3.4212
stumps random 0.9449  0.0402 2.3009
stumps family 1.8089 -1.6642 3.4394
forest random 0.7324  0.0323 2.1097
forest family 2.0126 -1.8198 3.4884
 boost random 0.7615  0.0451 2.2282
 boost family 1.9397 -1.7567 3.5037
```

## 6 · What does permutation importance measure?

Hold the trained model fixed. On validation molecules, permute a selected set of columns with the **same row permutation**. Subtract the unperturbed MAE from the new MAE. The change measures reliance on the disrupted information under this intervention. It cannot establish what a chemical substitution would do.

Here elemental F and C–F counts coincide. Permuting only one creates an impossible pairing and leaves a proxy intact. Moving both together preserves their relationship but may still generate conflicts with other columns. Compare individual and joint disruptions using identical permutations. A small effect can also arise from sparse support.

```python
V=A[valid]
truth=y[valid]
assert np.array_equal(X.loc[valid,"F"],X.loc[valid,"C_F"])
base=abs(forest.predict(V)-truth).mean()
importance=[]
for k in range(12):
    order=np.random.default_rng(100+k).permutation(len(V))
    for cols in [["F"],["C_F"],["F","C_F"],["carbonyl"],["nitrile"]]:
        j=X.columns.get_indexer(cols)
        perturbed=V.copy()
        perturbed[:,j]=V[order][:,j]
        importance.append(["+".join(cols),k,abs(forest.predict(perturbed)-truth).mean()-base])
imp=pd.DataFrame(importance,columns=["group","repeat","delta"])
print(imp.groupby("group").delta.agg(["mean","std"]).round(5).to_string())
assert np.allclose(imp.loc[imp.group=="nitrile","delta"],0)
```

```text
             mean      std
group
C_F       0.00011  0.00011
F         0.00028  0.00010
F+C_F     0.00068  0.00019
carbonyl  0.31853  0.02143
nitrile   0.00000  0.00000
```

## 7 · Inspect a split and its learning curve

The left panel shows candidate gains from the **first** residual fit. A flat or single-point profile can just mean a column has few distinct values. The right panel shows the validation mean and range over seeds. The shaded region is descriptive, with only three seeds.

```python
def explore(feature=table.feature.iloc[0],model="forest"):
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    rows=table[table.feature==feature].sort_values("cut")
    ax[0].plot(rows.cut,rows.gain,"o-",color=teal)
    top=rows.loc[rows.gain.idxmax()]
    ax[0].scatter(top.cut,top.gain,s=70,color=orange,zorder=4)
    ax[0].set(title=f"First split · {feature}",xlabel="Count threshold",ylabel="SSE decrease (D²)")
    part=curve[curve.model==model].groupby("size")
    avg=part.validation.mean()
    ax[1].plot(sizes,avg,"o-",color=ink,label="Validation")
    ax[1].fill_between(sizes,part.validation.min(),part.validation.max(),alpha=.2,color=ink)
    ax[1].plot(sizes,part.train.mean(),"o--",color=orange,label="Training")
    ax[1].set(title=model.capitalize(),xlabel="Training molecules",ylabel="MAE (D)")
    ax[1].legend(frameon=False)
    plt.show()
explore()
```

![A05-trees · result 1](figures/A05-trees-1.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
controls=show_control(explore,feature=table.feature.unique().tolist(),model=list(full))
```

## 8 · Decide what the trees achieved

The first split at 0.5 separates zero carbonyls from at least one. Reassigning that column on validation rows increases forest MAE by about 0.319 D. In contrast, disrupting both fluorine columns changes MAE by less than 0.001 D. The two measures concern different objects, one training split and one fitted forest.

Forest MAE falls from the ridge baseline of 0.837 to 0.732 D on random non-nitriles. On nitriles it rises from 1.853 to 2.013 D. Boosting gives 0.761 and 1.940 D respectively. Both flexible models still underestimate the family systematically. The zero importance of nitrile membership on validation molecules simply records that validation contained no nitriles. It cannot tell us whether that functional group matters physically.

The lesson for trajectory classification is to repeat the comparison with a defensible split by initial condition, an appropriate loss and a meaningful baseline. A model can reduce interpolation error while the representation still omits a crucial variable.

**Implementation notes.** Compare the first split with [tree criteria](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/tree/_criterion.pyx), the stage updates with [gradient boosting](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/ensemble/_gb.py), and the final averaging with [forests](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/ensemble/_forest.py). See also [Breiman](https://doi.org/10.1023/A:1010933404324) and [Friedman](https://doi.org/10.1214/aos/1013203451).

[Continue to A06 · Molecular response](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.md)
