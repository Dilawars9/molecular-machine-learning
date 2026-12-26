# F07 · Trust, uncertainty and generalization in molecular prediction

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

A molecular prediction can look extraordinarily convincing when the test molecule has already been seen in another orientation. A much subtler failure occurs when the molecules really are new, yet the method used to quantify uncertainty silently assumes that the next chemical family will look like the previous one.

Follow one computed quantity through both failures. Our reference is the magnitude of the permanent dipole at a calculated QM9 geometry. We will deliberately compromise a split inside the training partition, discard that experiment and fit a clean predictor. Then we will calibrate a prediction interval and watch it succeed on one population and fail on another.

## Start a clean calculation

Use a CPU runtime and run the cells in order. This notebook is independent of the other chapters. Its loader checks each SHA-256 digest before reading the data. A checkout uses local files. Colab uses a pinned public revision and writes results to the session directory. In a checkout, results go to `runs/`. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [QM9 sample](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data) pairs 5,000 molecular records with [Ramakrishnan et al.](https://doi.org/10.1038/sdata.2014.22) geometries and calculated properties.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable,"-m","pip","install","-q","ipywidgets>=8","rdkit"])
    from google.colab import output
    output.enable_custom_widget_manager()

import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
teal, orange, ink = "#007970", "#cb531c", "#243b61"
plt.rcParams.update({"figure.dpi":110, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "axes.labelcolor":"#20364b", "font.size":10})

rev="6dbdc5df69c4b708f9b8b63325baa835bf019094"
url="https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
root=next((p for p in (Path.cwd(),*Path.cwd().parents)
           if (p/"tools/replay.py").is_file() and (p/"data").is_dir()),None)
out=root/"runs" if root else Path.cwd()
out.mkdir(exist_ok=True)

def fetch(name,checksum):
    if root:
        payload=(root/"data"/name).read_bytes()
    else:
        with urlopen(url+rev+"/data/"+name,timeout=120) as response:
            payload=response.read()
    if sha256(payload).hexdigest()!=checksum:
        raise ValueError("Unexpected file contents for "+name)
    return payload

qm = pd.read_csv(BytesIO(fetch("qm9.csv","4476c52865859a67ced562da90583b4f48d0a97f697651c511041508162ebe22")))
with np.load(BytesIO(fetch("geometry.npz","259cd2d8cec213ef1ef85178ccc7b3edd560a7ea31c5f0fe689cf9b70f6cfc08")),allow_pickle=False) as arrays:
    geo = {key:arrays[key] for key in arrays.files}
assert np.array_equal(geo["ids"],qm.id.to_numpy())
assert len(geo["start"])==len(qm)+1 and geo["start"][-1]==len(geo["R"])
print("NumPy",np.__version__,"pandas",pd.__version__,"scikit-learn",sklearn.__version__)
```

```text
NumPy 2.4.3 pandas 2.3.3 scikit-learn 1.7.2
```

## 1 · Define the population behind each error

[Ramakrishnan and colleagues](https://doi.org/10.1038/sdata.2014.22) computed molecular properties for optimized structures. Our [sample and exclusions](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data) retain 5,000 distinct non-isomeric connectivity keys. Each response $y_i=\Vert\boldsymbol{\mu}_i\Vert$ is in debye. Both the nuclei and electrons contribute to the dipole. A rotation of the entire neutral molecule rotates its dipole vector while preserving its magnitude. Structural relaxation, changing a tautomer or changing the solvent can alter the magnitude itself.

For a fixed fitted function $f$ and a specified distribution $P$ of future structure–label pairs, the mean absolute error we would like to know is

$$
R_P(f)=\mathbb E_{(X,Y)\sim P}|Y-f(X)|.
$$

For $n$ new independent draws from $P$, linearity of expectation gives

$$
\mathbb E\left[\frac{1}{n}\sum_{i=1}^n|Y_i-f(X_i)|\right]
=\frac{1}{n}\sum_{i=1}^n R_P(f)=R_P(f).
$$

The same expectation also holds under dependence if each term has the correct marginal distribution conditional on the fitted model. Dependence will affect the uncertainty of the mean. Reusing training identities is more serious. Once the fitted model is fixed, a known identity can have an unusually predictable label.

In this archive, **random** means a held-out group drawn from molecules without the reserved nitrile pattern. **Family** means every molecule containing the carbon-linked nitrile pattern `[#6]-[C]#[N]`. Those two errors address different populations. Both are useful if we keep their meanings separate. For an actual discovery campaign with evolving chemical series, [Sheridan's time-split study](https://doi.org/10.1021/ci400084k) illustrates another design.

For this experiment reserve the entire validation partition for calibration. Fix our model and settings before using those labels. This is a worked retrospective analysis of public data. Prior studies in the repository have examined these molecules.

```python
y = qm.mu_D.to_numpy(float)
groups = {name:np.flatnonzero(qm.split==name)
          for name in ["train","validation","random","family"]}
train,cal,random_test,family_test = groups.values()
assert qm.id.is_unique and qm.identity.is_unique
assert np.array_equal(qm.nitrile.to_numpy(bool),qm.split=="family")
assert np.array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(len(qm)))
print(qm.groupby("split").agg(records=("id","size"),nitriles=("nitrile","sum")).to_string())
```

```text
            records  nitriles
split
family          643       643
random          654         0
train          3050         0
validation      653         0
```

## 2 · Give the failure a concrete geometry

Start from the nuclear charges $Z_i$ and coordinates $R_i$. Following the idea behind the [Coulomb matrix of Rupp et al.](https://doi.org/10.1103/PhysRevLett.108.058301), place a charge-dependent term on its diagonal and a pair interaction off the diagonal.

$$
C_{ii}=0.5Z_i^{2.4},\qquad
C_{ij}=\frac{Z_i Z_j}{\Vert R_i-R_j\Vert}\quad (i\ne j).
$$

Here we deliberately keep distances in Å and adopt these numbers as a descriptor convention. Switching to bohr would change the off-diagonal scale relative to the diagonal. These numbers have no role as an electronic energy prediction. The pair terms depend only on distances. Relabeling atoms transforms the matrix to $PCP^T$ for a permutation matrix $P$. If $Cv=\lambda v$, then

$$
(PCP^T)(Pv)=PCv=\lambda(Pv).
$$

Thus the eigenvalues survive the relabeling. Pad to 29 atoms before sorting all eigenvalues in descending algebraic order, including any negative ones. This defines our own fixed-length variant. The compression is lossy. Identical spectra need not imply identical structures. In particular, a close spectrum gives no guarantee of similar electronic charge redistribution.

The feature matrix has one row per geometry and 29 columns. Use the full optimized geometry here because the intended query is a new **given geometry**. If the intended input were only a SMILES string, relying on a reference optimization that would be unavailable at prediction time would invalidate the comparison.

```python
def geometry(i):
    a,b = geo["start"][i:i+2]
    return geo["Z"][a:b],geo["R"][a:b]

def spectrum(z,R,pad=29):
    r2 = ((R[:,None,:]-R[None,:,:])**2).sum(axis=-1)
    np.fill_diagonal(r2,np.inf)
    if len(z)>pad or np.min(r2)<1e-12:
        raise ValueError("Excess atoms or coincident nuclei")
    z = z.astype(float)
    C = z[:,None]*z[None,:]/np.sqrt(r2)
    np.fill_diagonal(C,0.5*z**2.4)
    C = np.pad(C,((0,pad-len(z)),(0,pad-len(z))))
    return np.linalg.eigvalsh(C)[::-1]

X = np.stack([spectrum(*geometry(i)) for i in range(len(qm))])
assert X.shape==(5000,29) and np.isfinite(X).all()
z,R = geometry(train[0])
np.testing.assert_allclose(spectrum(z[::-1],R[::-1]),X[train[0]],atol=1e-10)
print("First six components",X[train[0],:6].round(3))
```

```text
First six components [206.786  76.924  54.3    37.534  26.637  21.445]
```

## 3 · An honest reference and a contaminated library

The nearest-neighbor estimator stores training rows. With query $x$ and reference library $L$, its one-neighbor prediction is

$$
i^\ast(x)=\arg\min_{i\in L}\Vert x-X_i\Vert_2,\qquad
f_1(x)=y_{i^\ast(x)}.
$$

Now take 600 probe molecules from inside the training partition and keep the remaining 2,450 for a reference library. Add rotated, translated copies of the first 300 probes to a second library, *including their original labels*. A rotation preserves each response. The augmented training example is numerically almost identical to its test counterpart in our coordinates. This constructs a known leakage mechanism while leaving the calibration and test partitions entirely untouched.

If fraction $p$ of probes have leaked, the aggregate MAE decomposes exactly into

$$
\widehat R=p\widehat R_{\mathrm{copied}}+(1-p)\widehat R_{\mathrm{other}}.
$$

With almost zero error on copied probes, half the reported error disappears when $p=1/2$ and the other errors remain similar. The additional references can also change predictions for the remaining probes, so we measure both terms.

```python
from scipy.spatial.distance import cdist

def neighbors(query,library,k):
    distance = cdist(query,library,metric="euclidean")
    chosen = distance.argsort(axis=1,kind="stable")[:,:k]
    return chosen,np.take_along_axis(distance,chosen,axis=1)

rng = np.random.default_rng(707)
probe,base = np.split(rng.permutation(train),[600])
Q = np.linalg.qr(rng.normal(size=(3,3)))[0]
Q[:,0] *= np.sign(np.linalg.det(Q))
copied = probe[:300]
aug = np.stack([spectrum(z,r@Q+3) for z,r in map(geometry,copied)])
np.testing.assert_allclose(aug,X[copied],atol=1e-10,rtol=0)
library = np.r_[base,copied]
clean,_ = neighbors(X[probe],X[base],1)
contaminated,dup_distance = neighbors(X[probe],np.vstack((X[base],aug)),1)
clean_id = base[clean[:,0]]
bad_id = library[contaminated[:,0]]
demo = pd.DataFrame(dict(id=qm.id.to_numpy()[probe],copied=np.isin(probe,copied),
                         honest_D=abs(y[probe]-y[clean_id]),
                         contaminated_D=abs(y[probe]-y[bad_id])))
assert not np.intersect1d(base,probe).size
np.testing.assert_array_equal(bad_id[:300],copied)
print(demo.groupby("copied")[["honest_D","contaminated_D"]].mean().round(4))
print("Aggregate MAE (D)",demo[["honest_D","contaminated_D"]].mean().round(4).to_dict())
demo.to_csv(out/"F07-leakage.csv",index=False)

fig,ax = plt.subplots(figsize=(8,3),layout="constrained")
index = np.arange(len(demo))
for key,color,name in [("honest_D",ink,"Disjoint library"),("contaminated_D",orange,"With copies")]:
    ax.scatter(index,demo[key],s=9,color=color,alpha=.65,label=name)
ax.axvspan(-1,299.5,color=teal,alpha=.1)
ax.axvline(299.5,ls="--",color=teal)
ax.set(xlabel="Probe index   ·   only the first 300 were copied",ylabel="Absolute error (D)",
       title="The apparent gain is concentrated on familiar molecules")
ax.legend(frameon=False)
plt.show()
```

```text
        honest_D  contaminated_D
copied
False     1.2194          1.2106
True      1.2203          0.0000
Aggregate MAE (D) {'honest_D': 1.2198, 'contaminated_D': 0.6053}
```

![F07-validation · result 1](figures/F07-validation-1.png)

The aggregate MAE fell from 1.220 to 0.605 D. The copied half has exactly zero error and the other half still averages 1.211 D. This is a useful warning when generating randomized SMILES or rotating molecules before training a neural network. Assign the parent molecule to a partition first. Apply augmentation inside that partition. A similar rule keeps related simulation frames together by trajectory or by shared initial condition.

## 4 · Lock a point predictor and reserve a calibration set

Discard both temporary libraries. Use the 3,050 training molecules once each. Average the seven nearest training labels. Seven is a fixed illustrative choice. The arithmetic mean follows from minimizing a local squared loss, since the derivative with respect to the local constant $c$ is $2\sum_i(c-y_i)$. We evaluate absolute errors as a separate measure of typical deviation.

$$
f_7(x)=\frac{1}{7}\sum_{i\in N_7(x)}y_i,\qquad
s(x,y)=|y-f_7(x)|.
$$

Variation among neighboring labels measures the spread of the reference set around a given descriptor. It may reflect genuine differences in dipole orientation or loss of geometric information in the spectrum. That spread is not yet a prediction interval. Use the **observed errors on unused molecules** to set a radius.

```python
rows = np.r_[cal,random_test,family_test]
nearest,distance = neighbors(X[rows],X[train],7)
sources = train[nearest]
assert np.intersect1d(rows,sources).size==0
prediction = y[sources].mean(axis=1)
spread = y[sources].std(axis=1)
error = prediction-y[rows]
cal_scores = abs(error[:len(cal)])
from sklearn.neighbors import KNeighborsRegressor
ref = KNeighborsRegressor(n_neighbors=7,algorithm="brute").fit(X[train],y[train])
np.testing.assert_allclose(ref.predict(X[rows]),prediction)
print("Calibration residual quartiles (D)",np.quantile(cal_scores,[.25,.5,.75]).round(3))
```

```text
Calibration residual quartiles (D) [0.341 0.733 1.436]
```

### Separating uncertainty about the model from spread in the label

Let $D$ denote a random training sample, $f_D$ its fitted predictor and $m(x)=\mathbb E[Y\mid X=x]$ the conditional mean for a specified kind of input. Define $\bar f(x)=\mathbb E_D[f_D(x)]$. Assume the test label and training sample are independent conditional on $x$. Add and subtract both means inside the error,

$$
Y-f_D(x)=(Y-m(x))+(m(x)-\bar f(x))+(\bar f(x)-f_D(x)).
$$

The first and last terms have mean zero. With the independence assumption their cross-product has expectation zero as well. Squaring and averaging gives

$$
\mathbb E_{D,Y\mid x}[(Y-f_D(x))^2]
=\mathrm{Var}(Y\mid x)+[m(x)-\bar f(x)]^2+
\mathrm{Var}_D(f_D(x)).
$$

The first term describes variation remaining at the information level supplied to the model. This is often called aleatoric uncertainty. For a fully specified geometry, electronic method and converged state, a deterministic calculation can be nearly repeatable. If we replace geometry by a coarse fingerprint, different geometries may look identical while carrying different labels. Variation that looked irreducible can shrink when we supply richer information.

The second term is squared systematic bias. The third measures sensitivity to the particular training sample. Variation across fits can inform the *epistemic* uncertainty associated with limited knowledge. Every member of an ensemble may still make the same biased prediction. Repeating a regression many times cannot measure a shared electronic-structure error. A [study of molecular uncertainty quantification](https://pmc.ncbi.nlm.nih.gov/articles/PMC9898940/) illustrates the additional assumptions needed to assign uncertainty to chemical substructures. The identity here uses squared loss, so it does not decompose the MAE above.

We can expose the bias problem directly. Refit the neighbor predictor on twenty random subsets, each containing 80% of the training identities. Keep all other choices fixed. Measure the spread across fits, then compare it with the actual error. Overlapping subsets make the fitted models dependent. These spreads are sensitivity diagnostics, with no stated probability of covering a future label.

```python
rng_sub = np.random.default_rng(1707)
replicas = []
for _ in range(20):
    selected = rng_sub.choice(train,size=int(.8*len(train)),replace=False)
    pool,_ = neighbors(X[rows],X[selected],7)
    replicas.append(y[selected[pool]].mean(1))
refit_sd = np.std(replicas,axis=0,ddof=1)
for group in ["random","family"]:
    pick = qm.split.to_numpy()[rows]==group
    bias = np.mean(np.mean(replicas,axis=0)[pick]-y[rows][pick])
    print(group,"mean SD across fits (D), signed ensemble bias (D)",
          np.round([refit_sd[pick].mean(),bias],3))
```

```text
random mean SD across fits (D), signed ensemble bias (D) [0.207 0.037]
family mean SD across fits (D), signed ensemble bias (D) [ 0.205 -1.629]
```

The refit spreads average 0.207 D on the random test and 0.205 D on nitriles. The mean signed error of the ensemble shifts from +0.037 to −1.629 D. Training subsets drawn from the same restricted chemistry agree closely on a systematically low answer for the held-out family.

## 5 · Derive a finite-sample interval from ranks

Condition on the fitted model. Assume that the $m$ calibration scores and the score of one future molecule are exchangeable, meaning that permuting them does not change their joint distribution. With distinct scores, each of the $m+1$ rank positions of the future score is equally likely. The probability that its rank is at most $k$ is therefore $k/(m+1)$.

To obtain marginal coverage of at least $1-\alpha$, choose

$$
k=\lceil(m+1)(1-\alpha)\rceil,\qquad q=s_{(k)}.
$$

Here $s_{(k)}$ is the score at rank $k$ in the sorted **calibration** sample. If $k=m+1$, use an infinite radius. For finite $q$, a future score at most $q$ is equivalent to a label within the interval. Inclusive endpoints give conservative treatment of ties. Since a dipole magnitude is nonnegative, intersect the interval with its physical support.

$$
C(x)=[\max(0,f_7(x)-q),f_7(x)+q].
$$

The physical clipping leaves coverage unchanged for valid labels. The [conformal prediction tutorial of Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) develops this logic in greater detail. The probability statement averages over calibration draws and new examples. It does not promise 90% coverage for each molecular scaffold, each fixed calibration set or a population deliberately absent from calibration.

```python
def cutoff(scores,level):
    m = len(scores)
    k = int(np.ceil((m+1)*level))
    assert 1<=k<=m+1
    return k,np.inf if k==m+1 else float(np.sort(scores)[k-1])

def limits(level):
    rank,q = cutoff(cal_scores,level)
    return rank,q,np.maximum(0,prediction-q),prediction+q

rank,radius,low,high = limits(.90)
print("m, rank, radius (D)",len(cal),rank,round(radius,4))
assert rank==589 and np.isinf(cutoff(cal_scores,.9999)[1])
result = qm.iloc[rows][["id","smiles","split","mu_D"]].reset_index(drop=True).copy()
result["estimate_D"] = prediction
result["nearest_id"] = qm.id.to_numpy()[sources[:,0]]
result["distance"] = distance[:,0]
result["neighbor_sd_D"] = spread
result["refit_sd_D"] = refit_sd
result["error_D"] = error
result["abs_D"] = abs(error)
result["low_D"],result["high_D"] = low,high
result["covered"] = (low<=y[rows]) & (y[rows]<=high)
np.testing.assert_array_equal(result.covered,abs(error)<=radius)
result.to_csv(out/"F07-intervals.csv",index=False)
test = result[result.split!="validation"].copy()
print(test.groupby("split").agg(n=("id","size"),mae_D=("abs_D","mean"),
      bias_D=("error_D","mean"),coverage=("covered","mean"),
      local_sd_D=("neighbor_sd_D","mean")).round(4).to_string())
```

```text
m, rank, radius (D) 653 589 2.0818
          n   mae_D  bias_D  coverage  local_sd_D
split
family  643  1.8398 -1.6297    0.5770      0.9710
random  654  0.9210  0.0379    0.8945      0.9527
```

With 653 calibration molecules the rank is 589 and the radius is **2.082 D**. The interval can be as wide as 4.164 D. A wide interval may contain the correct answer while being too coarse for selecting between two candidates. It is useful to report widths alongside the hit rate.

The random test covers 89.45% of its molecules. Coverage falls to **57.70%** for nitriles. Their signed prediction error averages −1.63 D. The average local standard deviations of the seven labels are 0.95 and 0.97 D respectively, giving little advance warning of this systematic failure. The nitrile family was deliberately excluded, so there is no basis for applying the exchangeability guarantee to it.

## 6 · Locate the failures without redefining the test

Use the calibration partition's first-neighbor distances to define four fixed bins. Look inside the closest bin and compare the two populations. Then vary the nominal level as a sensitivity analysis. This visualization is retrospective. Selecting a new level because it looks good on a test family would consume that test set.

```python
cuts = np.quantile(distance[:len(cal),0],[.25,.5,.75])
test["bin"] = np.digitize(test.distance,cuts)+1
print(test.groupby(["split","bin"]).agg(n=("id","size"),mae_D=("abs_D","mean"),
                                         coverage=("covered","mean")).round(3).to_string())

def calibration_plot(level=90):
    rank,q,left,right = limits(level/100)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    ax.plot([.5,1],[.5,1],ls="--",color="0.7")
    for group,color in [("random",teal),("family",orange)]:
        select = result.split.to_numpy()==group
        levels = np.arange(50,100)/100
        hit = [(abs(error[select])<=cutoff(cal_scores,l)[1]).mean() for l in levels]
        success = (abs(error[select])<=q).mean()
        ax.plot(levels,hit,label=group,color=color)
        ax.scatter(level/100,success,s=60,color=color)
        bx.hist(error[select],bins=np.linspace(-11,11,38),density=True,
                histtype="step",lw=2,color=color,label=group)
    ax.set(xlabel="Nominal fraction",ylabel="Observed fraction",title="Coverage under transfer",
           ylim=(0,1.02))
    bx.axvspan(-q,q,color=ink,alpha=.09)
    bx.set(xlabel="Prediction − reference (D)",ylabel="Density (1/D)",
           title=f"{level}% requested  ·  radius {q:.2f} D")
    ax.legend(frameon=False)
    plt.show()

calibration_plot()
```

```text
              n  mae_D  coverage
split  bin
family 1     78  1.830     0.564
       2    109  1.707     0.642
       3    181  1.818     0.575
       4    275  1.910     0.556
random 1    162  0.926     0.870
       2    160  0.867     0.912
       3    162  0.991     0.889
       4    170  0.900     0.906
```

![F07-validation · result 2](figures/F07-validation-2.png)

```python
coverage_view = widgets.interactive(calibration_plot,level=widgets.IntSlider(
    min=50,max=99,value=90,description="Level (%)",continuous_update=False))
display(coverage_view)
```

Even among the closest calibration-defined neighbors, coverage is only 56.4% on 78 nitriles. A distance cutoff alone cannot reconstruct missing chemistry. The histogram also reveals why the failure is asymmetric. A systematic underprediction shifts much of the family to the left of the accepted error window.

## 7 · Return from the histogram to one structure

Inspect high-error molecules alongside the nearest training structure. The reference and the prediction are scalars. The implicit geometry of the charge distribution determines how individual contributions reinforce or cancel. For a molecule with a formally charge-separated Lewis representation, such as QM9 60718, inspect where the charged centers occur. Treat this inspection as a starting hypothesis. Formal graph charges alone do not establish the spatial distribution of the electron density.

```python
from rdkit import Chem
from rdkit.Chem import Draw

def inspect_error(group="random",rank=1):
    subset = test[test.split==group].sort_values(["abs_D","id"],ascending=[False,True])
    i = subset.index[rank-1]
    q,n = rows[i],sources[i,0]
    fig,axes = plt.subplots(1,2,figsize=(9,3.35),layout="constrained")
    for ax,row,kind in zip(axes,[q,n],["Query","Nearest training structure"]):
        mol = Chem.MolFromSmiles(qm.smiles.iloc[row])
        ax.imshow(Draw.MolToImage(mol,size=(460,255)))
        ax.axis("off")
        ax.set_title(f"{kind}   ·   {qm.id.iloc[row]}\nReference {y[row]:.2f} D")
    fig.suptitle(f"Seven-neighbor estimate {prediction[i]:.2f} D   ·   90% interval "
                 f"[{low[i]:.2f}, {high[i]:.2f}] D",color=ink)
    plt.show()

inspect_error()
```

![F07-validation · result 3](figures/F07-validation-3.png)

```python
error_view = widgets.interactive(inspect_error,
    group=widgets.Dropdown(options=["random","family"],description="Test"),
    rank=widgets.IntSlider(min=1,max=100,value=1,description="Error rank",continuous_update=False))
display(error_view)
```

The drawing is a graph depiction. The distance was computed on the optimized three-dimensional structure. Only one of the seven contributing neighbors is drawn. A new electronic calculation, a more informative descriptor and a larger reference set would address different possible sources of error.

A practical next experiment would set aside genuinely new nitriles, obtain a representative calibration set for that use case, then assess the width and coverage simultaneously. If the target becomes a solvent-averaged experimental dipole, repeating calibration against the same gas-phase calculations cannot estimate the new discrepancy. Separate uncertainty about the model's ability to reproduce a calculation from uncertainty about the physical observable itself.

F08 carries the same discipline into deployment. A fitted model needs a precisely specified input, a domain in which its outputs were checked and an explicit action for a structure beyond that domain.

[Previous · Learning algorithms](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.md) · [Next · A complete molecular workflow](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F08-workflow.md)
