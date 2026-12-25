# A02 · Fit a molecular model from the normal equations

[Open in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.md)

A01 exposed identical composition vectors with different dipoles. We now give the model a count of local environments and measure what a linear combination can learn. Follow a coefficient from the original chemical units to a standardized coordinate, through the solve and back to debye. Keep both test populations sealed until A03.

[Previous · Molecular data](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.md) · [QM9 source](https://doi.org/10.1038/sdata.2014.22)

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

## 1 · Make the matrix visible

Each row corresponds to a molecule. Each column records an atom or a substructure count. Adding explicit H before elemental counting matters because hydrogens can be implied by valence. For substructure counting we return to the original graph. The matching rules below are part of our model definition. We can compute them for a new SMILES without knowing the target.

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
A = X.to_numpy(dtype=float)
T, t = A[train], y[train]
n, p = T.shape
print("training", T.shape, t.shape)
print(X.loc[train,["O","N","carbonyl","hydroxyl","C_O","nitrile"]].head().to_string())
print("training dipoles", t[:5])
```

```text
training (3050, 20) (3050,)
   O  N  carbonyl  hydroxyl  C_O  nitrile
2  2  2         0         1    1        0
3  2  0         1         0    2        0
5  0  2         0         0    0        0
6  1  1         0         0    2        0
7  2  2         1         0    2        0
training dipoles [2.9603 1.0555 1.4076 1.0117 3.5085]
```

With molecule index $i$ and feature index $j$, define

$$
\hat y_i=b+\sum_{j=1}^p A_{ij}\beta_j,\qquad r_i=\hat y_i-y_i.
$$

The residual is positive for an overprediction. A unit increase in column $j$ changes this model's output by $\beta_j$ D **if all other columns stay fixed**. Adding an oxygen atom to a real molecule changes several columns at once. The partial coefficient is generally not a physically realizable substitution.

Start with a predictor containing only $b$. For $L=\sum_i (b-y_i)^2$, setting $2nb-2\sum_i y_i=0$ gives the training mean. The second derivative $2n$ is positive. Under absolute loss each residual contributes a slope of +1 or −1 away from a tie, so the minimizer is a median. We retain the mean as a common squared-loss baseline and report the median as an absolute-loss check in A03.

Now pick an arbitrary coefficient vector to see the mechanics of *one* prediction before learning anything. The two weights below are for tracing arithmetic only.

```python
trial = np.zeros(p)
trial[X.columns.get_loc("O")] = .20
trial[X.columns.get_loc("N")] = -.10
b0 = t.mean()
terms = T[0] * trial
manual = b0 + sum(terms)
batch = b0 + T[:3] @ trial
print("Intercept and nonzero contributions (D)", b0, terms[terms!=0])
print("Prediction, target, signed residual", manual, t[0], manual-t[0])
assert np.isclose(manual,batch[0])
print("Correct residual shape", (batch-t[:3]).shape)
print("Accidental outer difference", (batch-t[:3,None]).shape)
```

```text
Intercept and nonzero contributions (D) 2.488428393442623 [-0.2  0.4]
Prediction, target, signed residual 2.688428393442623 2.9603 -0.2718716065573772
Correct residual shape (3,)
Accidental outer difference (3, 3)
```

An array of shape `(3,)` aligns with the last dimension of `(3,1)`. Subtraction therefore compares each prediction to every target. A subsequent global mean returns a plausible scalar even though the pairings are wrong. We reject any target shape except `(n,)` in the fitting function.

## 2 · Why a direct least-squares inverse fails

For a centered design $Z$ and response $u$, ordinary least squares minimizes $\lVert Zw-u\rVert^2$. If $Zv=0$, then $w+c v$ makes exactly the same predictions for every $c$. Here the nitrile count vanishes throughout development. Also inspect elemental F and the count of C–F bonds. This property of the sampled chemistry may fail on other elements or charge states.

Compute the mean and population standard deviation down the molecule axis. Define $s_j^2=n^{-1}\sum_i(A_{ij}-\bar A_j)^2$. For columns with $s_j\gt 0$ take $Z_{ij}=(A_{ij}-\bar A_j)/s_j$. Drop constant columns and save the mask. The same training means, scales and mask will transform future molecules. Estimating these on future data would let that data influence training.

```python
center, scale = T.mean(axis=0), T.std(axis=0)
keep = scale > 0
Z = (T[:,keep]-center[keep])/scale[keep]
u = t-t.mean()
print("Removed", X.columns[~keep].tolist())
print("F equals C_F?", np.array_equal(X.loc[train,"F"], X.loc[train,"C_F"]))
print("Rank and retained dimensions", np.linalg.matrix_rank(Z), Z.shape)
print("Smallest singular values", np.linalg.svd(Z,compute_uv=False)[-4:])
assert np.linalg.matrix_rank(Z)<Z.shape[1]
assert np.max(np.abs(Z.mean(axis=0)))<1e-10
```

```text
Removed ['nitrile']
F equals C_F? True
Rank and retained dimensions 18 (3050, 19)
Smallest singular values [9.77085170e+00 8.67075197e+00 2.97671384e+00 5.16678211e-14]
```

## 3 · Derive the regularized estimator

Use a sum of squared errors. Let $X_s$ be the retained inputs divided by their training standard deviations, still uncentered. Penalize the slopes and leave the intercept free.

$$
L(b_s,w)=\sum_i \left(b_s+\sum_j X_{s,ij}w_j-t_i\right)^2+\lambda\sum_j w_j^2.
$$

The derivative with respect to $b_s$ is $2\sum_i r_i$. Setting it to zero gives $b_s=\bar t-\bar X_s^\mathsf T w$. Substitution subtracts the column means from $X_s$ and the training mean from $t$. We recover $Z$ and $u$ from the preceding cell. For slope $k$ use $\partial r_i/\partial w_k=Z_{ik}$.

$$
\frac{\partial L}{\partial w_k}
=2\sum_i Z_{ik}\left(\sum_j Z_{ij}w_j-u_i\right)+2\lambda w_k.
$$

Collect all slopes into a vector. At a stationary point,

$$
\nabla L=2Z^\mathsf T(Zw-u)+2\lambda w=0,
\qquad
(Z^\mathsf T Z+\lambda I)w=Z^\mathsf T u.
$$

For a nonzero direction $v$, the Hessian satisfies $v^\mathsf T H v=2\lVert Zv\rVert^2+2\lambda\lVert v\rVert^2\gt 0$ for $\lambda\gt 0$. Even the direction exchanging weight between duplicate columns has positive curvature. Ridge selects a unique coefficient vector **in this feature system**. Duplicating a feature can still change the answer because splitting a coefficient equally between duplicates halves its squared penalty.

Check the derivative independently before using a solver. Taylor expanding $L(w\pm h e_j)$ cancels even powers in the difference. The centered difference has truncation error of order $h^2$ for a smooth function, and is exact in exact arithmetic for this quadratic. Very small $h$ eventually loses precision through subtraction.

```python
lam = 10.
w0 = np.linspace(-.13,.16,Z.shape[1])
def loss(w):
    r = Z @ w-u
    return r @ r + lam*(w @ w)

analytic = 2*(Z.T @ (Z@w0-u)+lam*w0)
def central(h):
    return np.array([(loss(w0+h*v)-loss(w0-h*v))/(2*h)
                     for v in np.eye(len(w0))])
for h in (1e-2,1e-5,1e-9):
    print("step, max difference", h, np.max(np.abs(central(h)-analytic)))
np.testing.assert_allclose(central(1e-2),analytic,atol=1e-6,rtol=1e-8)
```

```text
step, max difference 0.01 7.696598913753405e-11
step, max difference 1e-05 8.07485207587888e-08
step, max difference 1e-09 0.0007595817928631732
```

## 4 · Implement the estimator

Use a solve rather than forming an inverse. The Gram matrix costs $O(np^2)$ to assemble and $O(p^2)$ memory. For a very wide fingerprint, prefer iterative methods or a dual formulation after checking dimensions. At zero penalty use a least-squares routine on $Z$ itself. Forming the Gram matrix squares the ratio of largest to smallest nonzero singular values.

To predict directly from raw counts, expand $\bar t+\sum_j w_j(A_{ij}-\bar A_j)/s_j$. The original slopes are $\beta_j=w_j/s_j$ and $b=\bar t-\bar A^\mathsf T\beta$. Assign coefficient zero to every dropped column. This is an explicit convention about unsupported inputs.

The tuning function evaluates 33 predeclared positive penalties on the validation rows and returns the smallest validation MAE. A tie goes to the first minimum. No final refit is performed, keeping the training sample and scale fixed.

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

## 5 · Three independent numerical paths

An augmented design stacks $\sqrt{\lambda}I$ below $Z$ and zeroes below $u$. Its squared residual is exactly the two terms of our loss. Solving that rectangular problem gives a useful check independent of the normal equations. Compare both with scikit-learn's SVD solver on exactly the same standardized design.

If a library minimizes $\operatorname{MSE}+\gamma\lVert w\rVert^2$, multiplication by $n$ yields $\lambda=n\gamma$ in our convention. A penalty copied across libraries can therefore change with batch or training size. See [Ridge objective](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) and the [1.7.2 implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/linear_model/_ridge.py).

```python
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
model = fit_ridge(T,t,lam)
beta, b = model
w = beta[keep]*scale[keep]
aug = np.vstack([Z, np.sqrt(lam)*np.eye(Z.shape[1])])
rhs = np.r_[u, np.zeros(Z.shape[1])]
w_aug = np.linalg.lstsq(aug,rhs,rcond=None)[0]
scaler = StandardScaler().fit(T[:,keep])
lib_model = Ridge(alpha=lam, solver="svd").fit(scaler.transform(T[:,keep]), t)
library = lib_model.predict(scaler.transform(A[valid][:,keep]))
ours = predict(A[valid],model)
print("Max |w - augmented|", np.max(abs(w-w_aug)))
print("Max validation prediction discrepancy (D)", np.max(abs(library-ours)))
np.testing.assert_allclose(w,w_aug,atol=1e-9)
np.testing.assert_allclose(ours,library,atol=1e-9)
np.testing.assert_allclose(predict(T,model).mean(),t.mean(),atol=1e-10)
print("First training prediction decomposed (D)")
print(pd.Series(T[0]*beta,index=X.columns).round(4).to_string())
print("Intercept, sum with intercept, target", b, b+T[0]@beta, t[0])
```

```text
Max |w - augmented| 4.366285111245816e-12
Max validation prediction discrepancy (D) 2.2088997297942115e-12
First training prediction decomposed (D)
C             0.0112
H            -0.1258
N             1.1625
O             1.6870
F             0.0000
carbonyl      0.0000
hydroxyl     -1.5804
ether        -0.0000
amine_like   -0.0811
aromatic_N   -0.1021
C_F           0.0000
C_N          -0.0224
C_O           1.0467
N_O          -0.0192
C_eq_N       -0.0000
C_eq_C        0.0000
ring3         0.0000
aromatic      0.0796
branched_C    0.0000
nitrile       0.0000
Intercept, sum with intercept, target 1.2118857941861492 3.2680962871786 2.9603
```

Read the installed implementation at the point where the singular values are transformed. This small inspection cell is diagnostic and does not call a private solver. The source may move between releases.

Writing $Z=U\Sigma V^\mathsf T$ in thin SVD form gives $w=V \operatorname{diag}(\sigma_j/(\sigma_j^2+\lambda))U^\mathsf T u$. Multiplying once more by $Z$ shows that the fitted response along direction $U_j$ retains the fraction $\sigma_j^2/(\sigma_j^2+\lambda)$. Directions weakly supported by the data are suppressed first.

```python
import inspect
from sklearn.linear_model import _ridge
solver = getattr(_ridge, "_solve_svd", None)
if solver is not None:
    print("Installed solver starts at line",inspect.getsourcelines(solver)[1])
    print("\n".join(line.strip() for line in inspect.getsource(solver).splitlines()
                    if "alpha" in line or "svd(" in line))
U, sig, Vt = np.linalg.svd(Z,full_matrices=False)
check = Vt.T @ ((sig/(sig**2+lam))*(U.T@u))
np.testing.assert_allclose(w,check,atol=1e-9)
```

```text
Installed solver starts at line 285
def _solve_svd(X, y, alpha, xp=None):
U, s, Vt = xp.linalg.svd(X, full_matrices=False)
d = xp.zeros((s.shape[0], alpha.shape[0]), dtype=X.dtype, device=device(X))
d[idx] = s_nnz / (s_nnz**2 + alpha)
```

## 6 · Move the penalty and follow the chemistry

The left panel shows selection error. The right panel follows slopes expressed per training standard deviation. Standardization puts the penalty on comparable changes in features. A large standardized slope can still reflect correlations among environments. The nitrile coefficient remains zero for **every** penalty because no training row constrains it.

```python
best, chosen, errors = tune(A,y,train,valid)
fits = [fit_ridge(T,t,g) for g in grid]
path = np.stack([m[0]*scale for m in fits])
print("Selected lambda and MAE (D)", chosen, errors.min())
print("Training mean validation MAE (D)",np.abs(y[valid]-t.mean()).mean())
assert np.all(path[:,X.columns.get_loc("nitrile")]==0)

def regularization(step=int(errors.argmin())):
    fig,ax = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    ax[0].semilogx(grid,errors,color=ink,lw=2)
    ax[0].scatter(grid[step],errors[step],color=orange,zorder=5)
    ax[0].set(title=f"Validation MAE  ·  {errors[step]:.4f} D",ylabel="MAE (D)")
    for k,c in zip(["carbonyl","hydroxyl","O","C_O"],[ink,orange,teal,"#85509b"]):
        ax[1].semilogx(grid,path[:,X.columns.get_loc(k)],label=k,color=c,lw=2)
    ax[1].legend(frameon=False,fontsize=8)
    ax[1].set(title="Standardized slopes",ylabel="D per training SD")
    for a in ax:
        a.axvline(grid[step],ls=":",color="0.5")
        a.set_xlabel("Penalty (sum-loss convention)")
    plt.show()
regularization()
```

```text
Selected lambda and MAE (D) 31.622776601683793 0.8352105157994585
Training mean validation MAE (D) 1.0819024292420858
```

![A02-ridge · result 1](figures/A02-ridge-1.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
control = show_control(regularization,step=widgets.IntSlider(
    min=0,max=len(grid)-1,value=int(errors.argmin()),continuous_update=False))
```

The fitted design has rank 18 after one column was removed. Elemental F and C–F carry identical information here. Read the purple C–O and orange hydroxyl curves together. Their opposing slopes make the effective contribution of adding an OH environment different from either isolated coefficient. The minimum near 31.6 is shallow, so the final decimal places of the penalty have little scientific meaning.

The slider is a sensitivity analysis. The grid minimum remains the locked decision even if another curve looks attractive. In the large-penalty limit every slope approaches zero and the model tends to the training mean. At small penalty the predictions can stay nearly constant while individual coefficients change.

**What transfers.** Replacing dipole magnitude with isotropic polarizability preserves the matrix algebra. The unit, physical baseline, error scale and useful descriptors need a fresh assessment. Replacing the target with a dipole vector would require directional information and a rotation-consistent prediction rule. Three independent regressions on invariant counts cannot supply that behavior.

[Continue to A03 · Held-out chemistry](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.md)
