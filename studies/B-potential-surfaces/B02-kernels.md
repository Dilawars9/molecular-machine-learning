# B02 · Can a handful of geometries recover the energy surface?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.md) · [Part B](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/README.md)

Start with just nine quantum calculations. At each new geometry, predict a number by combining those nine energies. To decide how much a neighboring calculation should influence the answer, we need both a molecular distance and an assumption about smoothness. We will build the entire predictor, including the linear solve, and measure the price of getting either choice wrong.

The reference is a **rigid formaldehyde scan** at `RHF/6-31G*`. The two coordinates in Å are the C–O length $r$ and the signed oxygen height $h$ above the plane through C and the two H atoms. Every energy is in kcal/mol relative to $r=1.20$ Å and $h=0$. The reference geometry belongs to every fit. We will see how the quality of an interpolated surface changes as we increase the number of calculated points to 36 and then 66. This is a two-dimensional cut through a larger configuration space.

## Start a clean calculation

Choose a CPU runtime in Colab and run the cells in order. All studies work independently. The [calculation records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) describe both rigid scans. The loader checks the two small files against their SHA-256 hashes. In a local checkout, results go to `runs/`. In Colab they go to the current runtime directory. See [local setup](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md) for the reference versions.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable,"-m","pip","install","-q","ipywidgets>=8"])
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

rev="c89b2cb6579ffcf8f106c8d1a11eae1d0987aa9f"
url="https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
root=next((p for p in (Path.cwd(),*Path.cwd().parents)
           if (p/"calculations/scans.py").is_file() and (p/"data/scans.json").is_file()),None)
out=root/"runs" if root else Path.cwd()
out.mkdir(exist_ok=True)

def read_scan(name,checksum):
    if root:
        payload=(root/"data"/name).read_bytes()
    else:
        with urlopen(url+rev+"/data/"+name,timeout=45) as response:
            payload=response.read()
    if sha256(payload).hexdigest()!=checksum:
        raise ValueError("Unexpected file contents for "+name)
    table=pd.read_csv(BytesIO(payload))
    assert table.converged.all() and np.isfinite(table.E).all()
    return table

df=read_scan("formaldehyde.csv","e734cc98cc5a0c7b9f1aed7cfe69b7a6959f382a5fbd84507380bb54803aa2de")
eth=read_scan("ethanol.csv","be6b07c0461a78b9dd61b67147b1b42264e49a85014b27d51e73b8667c77b10d")
X=df[["r","h"]].to_numpy()
y=df.E.to_numpy()
print("NumPy",np.__version__,"scikit-learn",sklearn.__version__)
print("RHF/6-31G* rigid scans, rows",len(df),"formaldehyde and",len(eth),"ethanol")
```

```text
NumPy 2.4.3 scikit-learn 1.7.2
RHF/6-31G* rigid scans, rows 441 formaldehyde and 72 ethanol
```

## 1 · Decide what a neighboring geometry means

A reflection through the CH₂ plane leaves this isolated molecule's electronic energy unchanged. The signed heights $h$ and $-h$ should therefore give equal energies at fixed $r$. Test the reference data before imposing this relation. In particular, a convergence problem at one geometry could masquerade as an asymmetry.

Assign integer grid indices to each row. We use the nonnegative half of the grid once per physical pair. On each side of the plane, the smallest nonzero height is 0.035 Å. Keeping a positive height for training and its negative counterpart for testing would let the model encounter the same physical input twice.

```python
R = np.round(np.linspace(1.08,1.38,21),6)
H = np.round(np.linspace(-.35,.35,21),6)
assert np.isfinite(y).all() and X.shape==(441,2)
ix = np.rint((X[:,0]-R[0])/.015).astype(int)
iz = np.rint(X[:,1]/.035).astype(int)
np.testing.assert_allclose(X,np.c_[R[ix],H[iz+10]],atol=1e-8)
assert len(set(zip(ix,iz)))==441
reference = np.empty((21,21))
reference[iz+10,ix] = y
asymmetry = np.abs(reference-reference[::-1]).max()
print("Largest reflection mismatch (kcal/mol)",asymmetry)
assert asymmetry < 1e-5
positive = iz>=0
print("Unique geometries under reflection",positive.sum())
```

```text
Largest reflection mismatch (kcal/mol) 0.0
Unique geometries under reflection 231
```

An absolute height would enforce the same energy on the two sides, but a smooth function of $|h|$ may have a cusp at zero. If $E$ is smooth and even, its Taylor series about the plane begins with a constant and a term proportional to $h^2$. Encode that directly.

$$
z(r,h)=\left(r,\frac{h^2}{h_0}\right),\qquad h_0=0.35.
$$

Dividing by the maximum sampled height of 0.35 Å gives both features units of length and comparable spans. This is a modeling choice. A fixed step in height produces a much smaller feature change near zero than near the edge. By the chain rule, $\partial E/\partial h=(2h/h_0)\partial E/\partial z_2$ vanishes at the plane for any smooth predictor in $z$. Reflection invariance and zero slope at the plane now hold even if the fit is poor.

```python
def coordinates(points):
    points = np.asarray(points,float)
    return np.column_stack([points[:,0],points[:,1]**2/.35])

Z = coordinates(X)
np.testing.assert_allclose(Z,coordinates(X*[1,-1]))
print("Height and transformed coordinate (Å)")
print(np.c_[H[10:14],H[10:14]**2/.35])
```

```text
Height and transformed coordinate (Å)
[[0.     0.    ]
 [0.035  0.0035]
 [0.07   0.014 ]
 [0.105  0.0315]]
```

## 2 · From a distance to a kernel

Suppose a geometry separated by a distance $\ell$ should have about 61% of the similarity of an exact match. One smooth choice is the Gaussian radial basis function (RBF). Let $z_i$ and $z_j$ denote transformed points.

$$
k(z_i,z_j)=\exp\left(-\frac{\sum_d(z_{id}-z_{jd})^2}{2\ell^2}\right).
$$

The exponent is dimensionless. A separation of $2\ell$ gives a similarity of about 0.135. A **kernel matrix** is simply a table of these similarities. If $A$ has shape $(m,2)$ and $B$ has shape $(n,2)$, the difference array below has shape $(m,n,2)$. Squaring and summing along the last axis keeps the two molecule indices and eliminates the coordinate index. Every diagonal entry of the training matrix must equal one.

The Gaussian also admits an inner-product interpretation. Expand the squared distance. The exponential factors into one factor per point and $\exp(z_i^\mathsf{T}z_j/\ell^2)$. Its power series contains all nonnegative integer powers of the dot product with positive weights. Each power is itself an inner product of products of coordinates. Thus we can perform linear regression on a very rich collection of features by computing their pairwise inner products. See [Rasmussen and Williams, chapter 4](https://gaussianprocess.org/gpml/chapters/RW4.pdf).

```python
def gaussian(A,B,length):
    if length<=0:
        raise ValueError("Length must be positive")
    delta = A[:,None,:]-B[None,:,:]
    return np.exp(-.5*np.sum(delta**2,axis=-1)/length**2)

probe = coordinates(np.array([[1.20,0.],[1.26,0.],[1.32,0.]]))
small = gaussian(probe,probe,.06)
print("Similarities for three planar geometries\n",small.round(4))
np.testing.assert_allclose(small[0],np.exp([0.,-.5,-2.]))
```

```text
Similarities for three planar geometries
 [[1.     0.6065 0.1353]
 [0.6065 1.     0.6065]
 [0.1353 0.6065 1.    ]]
```

## 3 · Why solve for a coefficient per geometry?

Take the mean energy $b$ of the training geometries and hold it fixed. Write $u_i=E_i-b$. Subtracting this offset prevents the model from spending flexibility on an arbitrary energy zero. This fixed-mean convention differs from optimizing a free intercept jointly with the slopes in A02.

Let $\Phi$ contain one feature row per training point, possibly with a very large number of columns. Use a sum loss with positive regularization $\lambda$.

$$
L(w)=\lVert u-\Phi w\rVert^2+\lambda\lVert w\rVert^2.
$$

Set the derivative to zero and rearrange. The right side shows that the fitted $w$ must be a linear combination of training feature vectors.

$$
\lambda w=\Phi^\mathsf{T}(u-\Phi w).
$$

Define $a=(u-\Phi w)/\lambda$ and substitute $w=\Phi^\mathsf{T}a$. With $K=\Phi\Phi^\mathsf{T}$ we get

$$
(K+\lambda I)a=u,\qquad
\hat E(z)=b+\sum_{j=1}^{n} k(z,z_j)a_j.
$$

The coefficients have energy units and may have either sign. Similarities need not sum to one. The system determines the contributions jointly. On the training geometries, $u-Ka=\lambda a$ gives a direct numerical check. Far from every training point all similarities decay toward zero and the predictor approaches the training mean, a potentially dangerous behavior on a steep repulsive wall.

## 4 · Solve the equations on actual energies

For any nonzero vector $v$, $v^\mathsf{T}(K+\lambda I)v=\lVert\Phi^\mathsf{T}v\rVert^2+\lambda\lVert v\rVert^2$ is positive. In exact arithmetic this permits a Cholesky factorization into a lower triangular matrix $L$ and its transpose. Solve $Lq=u$ by forward substitution and $L^\mathsf{T}a=q$ by backward substitution. We never need the inverse. Fitting a dense matrix takes cubic work and quadratic storage in the training size. Predicting one energy takes one kernel evaluation per training point.

```python
from scipy.linalg import solve_triangular

def kernel_fit(points,energy,length,penalty):
    if penalty<=0:
        raise ValueError("Choose a strictly positive penalty")
    K = gaussian(points,points,length)
    b = energy.mean()
    system = K+penalty*np.eye(len(points))
    L = np.linalg.cholesky(system)
    q = solve_triangular(L,energy-b,lower=True)
    a = solve_triangular(L.T,q,lower=False)
    return b,a,np.linalg.cond(system)

def energy_at(query,points,length,model):
    b,a,_ = model
    return b+gaussian(query,points,length)@a

grids = {
    9: ([0,8,20],[0,6,10]),
    36: (range(0,21,4),range(0,11,2)),
    66: (range(0,21,2),range(0,11,2))
}
design = {n:np.isin(ix,cols)&np.isin(iz,rows) for n,(cols,rows) in grids.items()}
assert all(mask.sum()==n and mask[(ix==8)&(iz==0)].all() for n,mask in design.items())
assert np.all(~design[9]|design[36]) and np.all(~design[36]|design[66])
train = design[9]
P,t = Z[train],y[train]
ell,lam = .12,1e-6
model = kernel_fit(P,t,ell,lam)
b,a,condition = model
np.testing.assert_allclose(t-energy_at(P,P,ell,model),lam*a,atol=1e-9)
print("Offset (kcal/mol), condition number",b,condition)
print("Columns are r, h, E, coefficient")
print(np.c_[X[train],t,a].round(4))
```

```text
Offset (kcal/mol), condition number 17.37440058956667 20.71341063525564
Columns are r, h, E, coefficient
[[  1.08     0.      16.3065  15.1314]
 [  1.08     0.21    17.945    9.9601]
 [  1.08     0.35    20.9684  24.0352]
 [  1.2      0.       0.     -29.0389]
 [  1.2      0.21     1.1009 -15.7089]
 [  1.2      0.35     3.1157 -35.7525]
 [  1.38     0.      31.5219  19.1051]
 [  1.38     0.21    32.1424  10.9043]
 [  1.38     0.35    33.2688  25.2053]]
```

### Trace one prediction, term by term

Choose a query in the interior. For each training geometry display similarity multiplied by coefficient. The most similar geometry need not contribute the largest correction. A large coefficient can compensate for cancellation with other basis functions.

The [scikit-learn RBF](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html) uses $\exp(-\gamma d^2)$. Matching exponents gives $\gamma=1/(2\ell^2)$. Pass the centered target to [KernelRidge](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html) and restore the same offset after prediction. Compare with the [implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/kernel_ridge.py). Matching the library checks our algebra. It says nothing about how accurate the surface is.

```python
from sklearn.kernel_ridge import KernelRidge
query = coordinates(np.array([[1.245,.105]]))
similarity = gaussian(query,P,ell)[0]
print("Similarity, coefficient and contribution (kcal/mol)")
print(np.c_[similarity,a,similarity*a].round(4))
print("Prediction (kcal/mol)",b+sum(similarity*a))
lib = KernelRidge(kernel="rbf",alpha=lam,gamma=1/(2*ell**2)).fit(P,t-b)
manual = energy_at(Z,P,ell,model)
print("Largest disagreement (kcal/mol)",abs(manual-(b+lib.predict(Z))).max())
np.testing.assert_allclose(manual,b+lib.predict(Z),atol=1e-8,rtol=1e-9)
```

```text
Similarity, coefficient and contribution (kcal/mol)
[[ 3.75400e-01  1.51314e+01  5.68030e+00]
 [ 2.85000e-01  9.96010e+00  2.83830e+00]
 [ 1.15000e-02  2.40352e+01  2.75800e-01]
 [ 9.00500e-01 -2.90389e+01 -2.61506e+01]
 [ 6.83600e-01 -1.57089e+01 -1.07385e+01]
 [ 2.75000e-02 -3.57525e+01 -9.84100e-01]
 [ 5.13100e-01  1.91051e+01  9.80300e+00]
 [ 3.89500e-01  1.09043e+01  4.24720e+00]
 [ 1.57000e-02  2.52053e+01  3.95300e-01]]
Prediction (kcal/mol) 2.7411200159144773
Largest disagreement (kcal/mol) 5.542233338928781e-13
```

For this nine-point example, the similarity of about 0.90 to the planar reference multiplies a coefficient of about −29.04 kcal/mol. Its term alone is around −26.15 kcal/mol. The other terms and the 17.37 kcal/mol offset bring the total prediction to about 2.74 kcal/mol. Assigning any one term a physical energy contribution would be misleading.

## 5 · Make density comparisons fair

The 9-point grid is a subset of the 36-point grid, itself contained in the 66-point grid. Reserve all 66 sites for possible training. Of the remaining 165 unique points, assign 80 to validation and the other 85 to a final interpolation check. Use the same 80 and the same 85 for every density. The four corners of the folded domain are always observed. This design tests interpolation inside a sampled rectangle. A whole unobserved region poses a different problem, which B03 examines.

For each density minimize validation MAE over a predeclared grid of lengths and penalties. The counts 9, 36 and 66 refer to fitting labels only. The search uses **80 additional labels**. These are retrospective experiments on a computed grid. They would be expensive as a policy for choosing the next quantum calculation. B04 addresses that question.

```python
remaining = np.flatnonzero(positive & ~design[66])
order = np.random.default_rng(214).permutation(remaining)
valid, audit = order[:80],order[80:]
assert len(audit)==85 and len(np.intersect1d(valid,audit))==0
assert not design[66][np.r_[valid,audit]].any()

lengths = [.03,.06,.12,.24,.48,.96]
penalties = [1e-10,1e-6,1e-2]
rows = []
for n,mask in design.items():
    for length in lengths:
        for penalty in penalties:
            fit = kernel_fit(Z[mask],y[mask],length,penalty)
            predictions = energy_at(Z,Z[mask],length,fit)
            error = abs(predictions-y)
            rows.append([n,length,penalty,fit[2],error[mask].mean(),error[valid].mean()])
search = pd.DataFrame(rows,columns=["n","length_A","penalty","condition","train_mae","valid_mae"])
print(search[(search.n==36)&(search.penalty==1e-10)].to_string(index=False))
search.to_csv(out/"B02-search.csv",index=False,float_format="%.12g")
selected = search.loc[search.groupby("n").valid_mae.idxmin()].copy()
```

```text
 n  length_A      penalty    condition    train_mae  valid_mae
36      0.03 1.000000e-10 4.248496e+01 8.028831e-10   1.887883
36      0.06 1.000000e-10 1.471721e+04 2.027898e-09   0.797328
36      0.12 1.000000e-10 6.627294e+08 2.288616e-07   0.166714
36      0.24 1.000000e-10 2.495309e+11 5.251202e-05   0.017446
36      0.48 1.000000e-10 3.235531e+11 6.998848e-04   0.003265
36      0.96 1.000000e-10 3.501217e+11 8.667677e-03   0.016243
```

## 6 · Read the spectrum before accepting the fit

If the eigenvalues of $K$ are $s_j$, regularization shifts each to $s_j+\lambda$. The condition number in the Euclidean norm is

$$
\kappa_2(K+\lambda I)=\frac{s_{\max}+\lambda}{s_{\min}+\lambda}.
$$

The fitted response in each training eigenmode retains a fraction $s_j/(s_j+\lambda)$. When the length is very short, $K$ approaches the identity at distinct points. The system is well conditioned, yet a query between distant samples sees almost no support. At very long lengths, $K$ approaches a matrix of ones with only one independent column. Small eigenvalues make coefficient estimates sensitive to roundoff and small perturbations in electronic energies. A well-conditioned linear solve and a useful interpolant are two distinct tests.

The next cell checks the spectrum on the 36-point design and scores the three selected fits. The audit MAE weights each nonnegative-height geometry once. A worst-case absolute error highlights localized misses that the mean can obscure.

```python
eigen = np.linalg.eigvalsh(gaussian(Z[design[36]],Z[design[36]],.12))
print("Smallest and largest eigenvalues",eigen[[0,-1]])
ratio = (eigen[-1]+lam)/(eigen[0]+lam)
np.testing.assert_allclose(ratio,kernel_fit(Z[design[36]],y[design[36]],.12,lam)[2],
                           rtol=1e-6)
evidence = df.loc[positive,["id","r","h","E"]].copy()
evidence["role"] = np.select([design[66][positive],np.isin(evidence.index,valid)],
                             ["design","validation"],default="audit")
for i,row in selected.iterrows():
    mask = design[int(row.n)]
    fit = kernel_fit(Z[mask],y[mask],row.length_A,row.penalty)
    estimate = energy_at(Z,Z[mask],row.length_A,fit)
    evidence[f"fit_{int(row.n)}"]=mask[positive]
    evidence[f"pred_{int(row.n)}"]=estimate[positive]
    err = abs(estimate[audit]-y[audit])
    selected.loc[i,"audit_mae"] = err.mean()
    selected.loc[i,"audit_max"] = err.max()
    selected.loc[i,"worst_id"] = df.id.iloc[audit[err.argmax()]]
    assert np.isfinite(estimate).all()
evidence.to_csv(out/"B02-predictions.csv",index=False,float_format="%.12g")
selected["worst_id"] = selected.worst_id.astype(int)
print(selected.to_string(index=False))
selected.to_csv(out/"B02-metrics.csv",index=False,float_format="%.10g")
```

```text
Smallest and largest eigenvalues [2.10596972e-08 1.40231542e+01]
 n  length_A      penalty    condition  train_mae  valid_mae  audit_mae  audit_max  worst_id
 9      0.24 1.000000e-02 4.427056e+02   1.071527   1.225698   1.377531   3.441191       125
36      0.48 1.000000e-10 3.235531e+11   0.000700   0.003265   0.003173   0.012918        40
66      0.24 1.000000e-10 4.670977e+11   0.000211   0.001408   0.001216   0.017010       418
```

## 7 · Change the support of the fit

The reference and predicted maps use a shared energy scale. White circles are the geometries actually fitted, including those on the plane. Reflection makes the lower half redundant, so it requires no additional coefficients. The last panel shows prediction minus reference, centered at zero with its own labeled scale. If you change settings, monitor the numerical scale as well as the colors. Each colored cell represents an original grid site. No intermediate quantum calculations have been added.

The initial view uses the selected 36-point model. Shorten the length at fixed density to expose interpolation gaps. Raise the penalty at long length to see how strongly regularization smooths the surface. The controls allow exploratory inspection of the full grid after the three models and reported numbers have been fixed.

```python
from matplotlib.colors import Normalize
choice = selected.loc[selected.n==36].iloc[0]

def surfaces(sites=36,length=float(choice.length_A),penalty=float(choice.penalty)):
    mask = design[sites]
    fit = kernel_fit(Z[mask],y[mask],length,penalty)
    values = energy_at(Z,Z[mask],length,fit)
    estimate = np.empty_like(reference)
    estimate[iz+10,ix] = values
    delta = estimate-reference
    span = max(abs(delta).max(),1e-10)
    norm = Normalize(min(reference.min(),estimate.min()),max(reference.max(),estimate.max()))
    fig,ax = plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    for axis,plane,title in zip(ax[:2],[reference,estimate],["RHF reference","Kernel prediction"]):
        colors = axis.pcolormesh(R,H,plane,shading="nearest",norm=norm,cmap="viridis")
        axis.set_title(title)
    signed = ax[2].pcolormesh(R,H,delta,shading="nearest",cmap="RdBu_r",vmin=-span,vmax=span)
    ax[2].set_title("Signed error")
    for axis in ax:
        axis.scatter(X[mask,0],X[mask,1],s=17,c="white",edgecolors=ink,lw=.65)
        axis.set_xlabel("C–O length (Å)")
        axis.set_xticks([1.08,1.18,1.28,1.38])
    ax[0].set_ylabel("Signed O height (Å)")
    fig.colorbar(colors,ax=ax[:2],label="Energy (kcal/mol)",shrink=.83)
    fig.colorbar(signed,ax=ax[2],label="Error (kcal/mol)",shrink=.83)
    fig.suptitle(f"Rigid formaldehyde  ·  {sites} sites  ·  length {length:g} Å  ·  "
                 f"penalty {penalty:g}  ·  condition {fit[2]:.2e}",fontsize=12)
    plt.show()
surfaces()
```

![B02-kernels · result 1](figures/B02-kernels-1.png)

```python
controls = widgets.interactive(surfaces,
    sites=widgets.Dropdown(options=list(design),value=36,description="Sites"),
    length=widgets.Dropdown(options=lengths,value=float(choice.length_A),description="Length (Å)"),
    penalty=widgets.Dropdown(options=penalties,value=float(choice.penalty),description="Penalty"))
display(controls)
```

## 8 · What did the additional calculations buy?

The mean absolute error on the same 85 audit geometries falls from **1.378 kcal/mol** at nine sites to **0.00317** at 36 and **0.00122** at 66. But the largest miss rises from 0.0129 at 36 sites to 0.0170 kcal/mol at 66. The length selected on validation also changes, from 0.48 Å to 0.24 Å. This comparison measures the result of increasing sampling density and retuning the model together. The controls isolate density at a fixed length and penalty.

For the 36-point design the short 0.03 Å kernel at penalty $10^{-10}$ reproduces training energies to within about a billionth of a kcal/mol on average, yet misses validation points by **1.89 kcal/mol** on average. The selected 0.48 Å kernel has a larger training error and substantially smaller validation error. Its regularized condition number exceeds $10^{11}$. Keep double precision and do not interpret the last printed digits as physically meaningful. A penalty this small can disappear entirely when added to a unit diagonal in single precision.

**Scope of the comparison.** These errors quantify emulation of RHF on this grid. They exclude error in the electronic structure method and basis. Changing basis, relaxing the remaining coordinates, or removing a whole stretch interval changes the scientific question.

The fitted object is a scalar energy on this rigid two-coordinate scan. A small interpolation error cannot certify the other internal modes, energy derivatives, or dynamics. For context on the additional requirements of force fields see the [review by Unke and colleagues](https://doi.org/10.1021/acs.chemrev.0c01111).

[Previous · Molecular coordinates](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B01-coordinates.md) · [Next · Testing extrapolation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.md)
