# B03 · Where does interpolation end?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.md) · [Part B](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/README.md)

Suppose a new geometry is only 0.015 Å from a calculated point. Is a prediction equally trustworthy when all nearby calculations lie on one side of it? We will remove exactly 44 points from a formaldehyde scan in three different ways, reconstruct the missing region and measure how the arrangement of the remaining calculations affects the result.

Keep one more question in view. If the model gets the minimum right, can we trust its curvature or a torsional barrier? We will check each observable directly against the rigid RHF/6-31G* scans. Agreement measures how well we reproduce the specified electronic calculations on these coordinates. It leaves electronic-structure error and relaxation of other degrees of freedom untested.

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

## 1 · Decide which geometries are independent

Let $r$ denote the C–O length and $h$ the signed oxygen height above the plane of the other three atoms. At fixed $r$, increasing $h$ also changes the in-plane projection of the C–O bond. Reflection through the plane takes $h$ to $-h$. The isolated molecule has the same energy in both configurations.

Keep one representative per symmetry pair. A random split of the original 441 rows could put one side of a pair into the training set and the other into the test set. A predictor that knows reflection symmetry could then answer a test question it had already seen.

Represent the grid by integer indices so comparisons never hinge on the binary representation of a decimal bond length. Each column in the upcoming maps has one value of $r$ and eleven heights.

```python
surface = df.loc[df.h >= 0].sort_values(["r","h"]).reset_index(drop=True)
P = surface[["r","h"]].to_numpy(float)
target = surface.E.to_numpy(float)
rs, hs = np.unique(P[:,0]), np.unique(P[:,1])
nr, nh = len(rs), len(hs)
assert (nr,nh)==(21,11) and len(surface)==nr*nh
assert not surface.duplicated(["r","h"]).any()
col = np.repeat(np.arange(nr),nh)
row = np.tile(np.arange(nh),nr)
anchor = np.isclose(P[:,0],1.20) & (row==0)
assert anchor.sum()==1 and abs(target[anchor][0])<1e-7
print("Columns, heights, distinct geometries",nr,nh,len(P))
print("Column spacing and height spacing (Å)",np.diff(rs)[0].round(4),np.diff(hs)[0].round(4))
```

```text
Columns, heights, distinct geometries 21 11 231
Column spacing and height spacing (Å) 0.015 0.035
```

## 2 · Hold the budget fixed and move the hole

All protocols use 187 energies, including the energy defining zero at $r=1.20$ Å and $h=0$. This ensures the same reference calculation is available to every fit. The prediction task is specified before scoring.

| Test | Geometries removed | Scientific question |
|---|---|---|
| Random | 44 distinct rows, except the anchor | What happens for scattered missing calculations? |
| Gap | Four complete columns from 1.305 to 1.350 Å | Can we bridge a missing stretch interval bounded on both sides? |
| Edge | Four complete columns from 1.335 to 1.380 Å | Can we extend the surface beyond the longest bond in training? |

Equal sample counts alone do not isolate the effect of extrapolation. The test geometries also change. For a **paired comparison** reserve attention for the overlapping columns 1.335 and 1.350 Å. Their 22 direct energies are absent from both blocked fits. The gap model sees longer bonds beyond these columns, whereas the edge model has no training bond longer than 1.320 Å.

```python
def scattered(seed):
    mask = np.zeros(len(P),dtype=bool)
    chosen = np.random.default_rng(seed).choice(np.flatnonzero(~anchor),44,replace=False)
    mask[chosen] = True
    return mask

masks = {"random":scattered(31), "gap":(col>=15)&(col<=18), "edge":col>=17}
common = masks["gap"] & masks["edge"]
assert common.sum()==22
for key,mask in masks.items():
    assert mask.sum()==44 and not mask[anchor].any()
    print(key, "train, test", (~mask).sum(), mask.sum(),
          "training r limits", rs[col[~mask]].min(),rs[col[~mask]].max())
```

```text
random train, test 187 44 training r limits 1.08 1.38
gap train, test 187 44 training r limits 1.08 1.38
edge train, test 187 44 training r limits 1.08 1.32
```

## 3 · Give every model the same physical symmetry

B02 folded the two height signs into a squared-height coordinate. Here we construct a second smooth even representation to make the symmetry explicit at the kernel level. The two approaches generally produce different similarities, so we use this one kernel throughout all three comparisons.

Start with a Gaussian similarity $k$ on coordinates divided by fixed length scales. We use 0.090 Å for stretch and 0.175 Å for height, spanning six and five grid intervals respectively. These illustrative choices are held fixed across splits. A production search would need an inner validation split with the intended deployment geometry.

Write $M(r,h)=(r,-h)$. If $k$ is an inner product between features, replace each feature by the average of its two reflected versions. Expanding that inner product gives four terms. The identities $k(Mx,Mz)=k(x,z)$ and $k(Mx,z)=k(x,Mz)$ leave only two distinct terms.

$$
k_{\mathrm{even}}(x,z)=\frac{k(x,z)+k(x,Mz)}{2}.
$$

The resulting predictor is smooth, even in $h$ and has zero height derivative at the plane. Using just positive heights during training now avoids duplicate information without creating a cusp at zero.

Center energies on the training mean $b$. For training inputs $T$ with responses $t$, solve one regularized system and then predict all query rows $Q$.

$$
(K_{TT}+\lambda I)c=t-b\mathbf{1},\qquad
\hat E(Q)=b\mathbf{1}+K_{QT}c.
$$

The first matrix has one row and one column per training geometry. The second has one row per query and a column per training geometry. Query labels play no role in the fit. As a query moves far from every training point, its kernel entries approach zero and the prediction returns to $b$. That limit has no reason to be a dissociation energy.

```python
length = np.array([.090,.175])
ridge = 1e-7

def even_kernel(Q,T):
    dr = (Q[:,None,0]-T[None,:,0])/length[0]
    a,b = Q[:,None,1]/length[1], T[None,:,1]/length[1]
    return np.exp(-.5*dr**2)*(.5*np.exp(-.5*(a-b)**2)+.5*np.exp(-.5*(a+b)**2))

def fit(K,t):
    baseline = t.mean()
    coef = np.linalg.solve(K+ridge*np.eye(len(t)),t-baseline)
    return baseline,coef

def reconstruct(mask):
    T,t = P[~mask],target[~mask]
    baseline,coef = fit(even_kernel(T,T),t)
    return baseline+even_kernel(P,T)@coef

pred = {key:reconstruct(mask) for key,mask in masks.items()}
np.testing.assert_allclose(even_kernel(P*[1,-1],P), even_kernel(P,P),atol=1e-14)
assert all(np.isfinite(v).all() for v in pred.values())
```

## 4 · Check distances, whole-region errors and matched errors

For each query define the nearest scaled distance as the minimum Euclidean distance to a training input after division by the two length scales. This dimensionless quantity measures proximity. It cannot distinguish a one-sided neighborhood from a bracketed one.

Keep the error sign as prediction minus reference. MAE measures a typical absolute discrepancy. The maximum absolute error exposes the worst sampled point. The signed bias detects systematic overestimation or underestimation. Every reported energy error is in kcal/mol.

```python
def summarize(key,region,select):
    T = P[~masks[key]]
    displacement = (P[select,None,:]-T[None,:,:])/length
    nearest = np.linalg.norm(displacement,axis=2).min(axis=1)
    error = pred[key][select]-target[select]
    return [key,region,len(error),nearest.mean(),abs(error).mean(),
            np.sqrt(np.mean(error**2)),error.mean(),abs(error).max()]

records = [summarize(k,"test",m) for k,m in masks.items()]
records += [summarize(k,"matched",common) for k in ["gap","edge"]]
scores = pd.DataFrame(records,columns=["split","region","n","distance","mae","rmse",
                                        "bias","max_abs"])
print(scores.round(6).to_string(index=False))
scores.to_csv(out/"B03-metrics.csv",index=False,float_format="%.12g")
audit = surface[["id","r","h","E"]].copy()
for key,mask in masks.items():
    audit[key+"_test"] = mask
    audit[key+"_prediction"] = pred[key]
audit.to_csv(out/"B03-surface.csv",index=False,float_format="%.12g")

random_mae=[]
for seed in range(30):
    m = scattered(seed)
    random_mae.append(abs(reconstruct(m)[m]-target[m]).mean())
print("30 random splits, MAE min/median/max",np.quantile(random_mae,[0,.5,1]))
```

```text
 split  region  n  distance      mae     rmse      bias  max_abs
random    test 44  0.168939 0.002074 0.006284 -0.001235 0.035273
   gap    test 44  0.250000 0.021057 0.022512 -0.021057 0.033136
  edge    test 44  0.416667 0.365722 0.524047 -0.365722 1.162811
   gap matched 22  0.250000 0.026710 0.027042 -0.026710 0.033136
  edge matched 22  0.250000 0.062150 0.077168 -0.062150 0.153119
30 random splits, MAE min/median/max [0.00066653 0.00112069 0.00249481]
```

The random replicates reuse the same scan. Their range describes sensitivity to where we made holes, not an uncertainty interval for future molecules. On the shared columns the two fits have the same distribution of nearest distances. The gap model has its closest right neighbor at 1.365 Å and the edge model its closest left neighbor at 1.320 Å. The errors tell us what the nearest-distance summary misses.

```python
assert np.isclose(records[3][3],records[4][3])
for j in [17,18]:
    select = col==j
    print("r (Å)",rs[j],"gap and edge MAE (kcal/mol)",
          [round(float(abs(pred[k][select]-target[select]).mean()),6) for k in ("gap","edge")])
```

```text
r (Å) 1.335 gap and edge MAE (kcal/mol) [0.030628, 0.018425]
r (Å) 1.35 gap and edge MAE (kcal/mol) [0.022791, 0.105875]
```

## 5 · Locate the failure on the potential surface

The maps share the same axes. White dots mark available calculations. The signed-error panel masks the training points and uses a symmetric log scale so very small interpolation errors and large extrapolation errors can coexist on a fixed color scale. The common color scale on the first two panels spans the reference surface. Extreme prediction colors can saturate there, so read the numerical error panel alongside it.

```python
from matplotlib.colors import SymLogNorm
limit = max(float(np.max(abs(pred[k][m]-target[m]))) for k,m in masks.items())
norm = SymLogNorm(linthresh=1e-4,vmin=-limit,vmax=limit)

def maps(split="edge"):
    mask = masks[split]
    values = pred[split]
    error = np.where(mask,values-target,np.nan)
    fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained",sharey=True)
    for ax,a,title in zip(axes[:2],[target,values],["RHF reference","Kernel ridge"]):
        im=ax.pcolormesh(rs,hs,a.reshape(nr,nh).T,cmap="viridis",
                         shading="nearest",vmin=target.min(),vmax=target.max())
        ax.scatter(*P[~mask].T,s=4,color="white",alpha=.65)
        ax.set_title(title)
    fig.colorbar(im,ax=axes[:2],label="Energy (kcal/mol)")
    axes[2].set_facecolor("#e8edf2")
    err=axes[2].pcolormesh(rs,hs,error.reshape(nr,nh).T,cmap="RdBu_r",
                           shading="nearest",norm=norm)
    axes[2].set_title("Test error · "+split)
    fig.colorbar(err,ax=axes[2],label="Signed error (kcal/mol)")
    for ax in axes:
        ax.set(xlabel="C–O length (Å)",xticks=[1.08,1.17,1.26,1.35])
    axes[0].set_ylabel("O height (Å)")
    fig.suptitle("Rigid formaldehyde scan · RHF/6-31G*")
    plt.show()
maps()
```

![B03-extrapolation · result 1](figures/B03-extrapolation-1.png)

```python
surface_control = widgets.interactive(maps,split=["edge","gap","random"])
display(surface_control)
```

## 6 · Differentiate the prediction and check the minimum

On the planar cut, find the lowest sampled point of the direct scan. The central second difference follows by adding Taylor expansions at $r_0+d$ and $r_0-d$, which cancels odd powers. This gives a local estimate with truncation error proportional to $d^2$.

$$
E''(r_0)\approx\frac{E(r_0+d)-2E(r_0)+E(r_0-d)}{d^2}.
$$

Use the same grid stencil at the **same reference location** for every prediction. For validation of the implementation, differentiate the kernel too. The first derivative of a Gaussian multiplies it by $-(r-r_i)/\ell_r^2$. The product rule gives

$$
\frac{\partial^2\hat E}{\partial r^2}
=\sum_i c_i k_{\mathrm{even}}(x,x_i)
\left(\frac{(r-r_i)^2}{\ell_r^4}-\frac{1}{\ell_r^2}\right).
$$

The reflected term has the same stretch factor. We can therefore check the analytic model derivative with a much smaller finite-difference step on the fitted function. Only the coarse 0.015 Å stencil is available for the direct reference. A frozen-coordinate curvature is a path property, distinct from a mass-weighted Hessian eigenvalue.

```python
flat = row==0
j0 = int(target[flat].argmin())
assert 0<j0<nr-1
x0 = np.array([[rs[j0],0.]])
d = rs[1]-rs[0]

def curvature(values):
    left,center,right = values[flat][j0-1:j0+2]
    return (left-2*center+right)/d**2

print("Planar minimum (Å), coarse curvature (kcal/mol/Å²), analytic model curvature")
print("Reference",rs[j0],round(curvature(target),3))
for key,mask in masks.items():
    T = P[~mask]
    b,c = fit(even_kernel(T,T),target[~mask])
    factor = ((x0[0,0]-T[:,0])/length[0])**2-1
    deriv = (even_kernel(x0,T)[0]*factor)@c/length[0]**2
    step = 1e-4
    probe = x0 + np.array([[-step,0.],[0.,0.],[step,0.]])
    fd = np.array([1.,-2.,1.])@(b+even_kernel(probe,T)@c)/step**2
    np.testing.assert_allclose(fd,deriv,rtol=2e-4,atol=.02)
    print(key,rs[pred[key][flat].argmin()],round(curvature(pred[key]),3),round(deriv,3))
```

```text
Planar minimum (Å), coarse curvature (kcal/mol/Å²), analytic model curvature
Reference 1.185 2435.725
random 1.185 2439.804 2438.648
gap 1.185 2440.448 2439.428
edge 1.185 2438.095 2436.709
```

A useful local comparison can coexist with a poor outer surface. The minimum and its neighbors may be training points. This is a check of the reconstructed curve, not an independent test of an unseen well. The 0.015 Å grid also cannot resolve sub-grid shifts in the minimum.

## 7 · A missing arc on ethanol's torsional circle

Formaldehyde exposed a boundary along a bond length. The C–C–O–H angle $\phi$ is periodic. We can traverse the seam in either direction, but a long arc with no calculations can still conceal a high-energy structure.

Place each angle in **radians** on a unit circle, $u(\phi)=(\cos\phi,\sin\phi)$. Expanding its squared chord distance to another angle gives

$$
\lVert u(\phi)-u(\theta)\rVert^2
=2-2\cos(\phi-\theta)=4\sin^2((\phi-\theta)/2).
$$

Inserting this into a Gaussian gives the [periodic kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.ExpSineSquared.html) with period $2\pi$. Both ends of the angle interval now have exactly the same neighbors.

Spend exactly 11 energy evaluations on each of two different designs. Keep each equal-magnitude positive and negative angle together. The anti geometry at −180° defines zero and belongs to both fits. The first design has calculations every 30° except at 0°. The second removes all points closer than 75° to zero and reallocates the budget. We ask whether each design reproduces the energy rise from anti to the scanned geometry at 0°, and where it puts the highest point. A maximum on a frozen torsional path need not be a saddle point of the full energy surface.

```python
phi = eth.phi.to_numpy(float)
energy = eth.E.to_numpy(float)
assert np.array_equal(np.sort(phi),np.arange(-180,180,5))

def circle(A,B,ell=.70):
    delta = np.deg2rad(A[:,None]-B[None,:])
    return np.exp(-2*np.sin(delta/2)**2/ell**2)

np.testing.assert_allclose(circle(np.array([-180.]),phi),circle(np.array([180.]),phi))
selections = {"distributed":[30,60,90,120,150,180],
              "missing_arc":[75,90,105,120,150,180]}
torsion = eth[["id","phi","E"]].copy()
zero,anti = np.where(phi==0)[0][0],np.where(phi==-180)[0][0]
reference = energy[zero]-energy[anti]
print("Direct energy rise (kcal/mol), peak angle (deg)",reference,phi[energy.argmax()])

for name,angles in selections.items():
    used = np.isin(abs(phi),angles)
    assert used.sum()==11 and used[anti] and not used[zero]
    assert not set(abs(phi[used])) & set(abs(phi[~used]))
    b,c = fit(circle(phi[used],phi[used]),energy[used])
    curve = b+circle(phi,phi[used])@c
    torsion[name+"_train"] = used
    torsion[name] = curve
    rise = curve[zero]-curve[anti]
    print(name, "rise, signed error (kcal/mol), peak angle (deg)",
          round(rise,4),round(rise-reference,4),phi[curve.argmax()])
torsion.to_csv(out/"B03-ethanol.csv",index=False,float_format="%.12g")
```

```text
Direct energy rise (kcal/mol), peak angle (deg) 2.1580698483 0.0
distributed rise, signed error (kcal/mol), peak angle (deg) 2.082 -0.076 0.0
missing_arc rise, signed error (kcal/mol), peak angle (deg) 0.9852 -1.1729 115.0
```

## 8 · Read the two paths together

The shaded vertical bands show the deliberately withheld stretch intervals on the planar formaldehyde slice. On the right, colored dots mark training angles. The plot duplicates −180° at +180° for continuity only. The point enters each fit exactly once.

```python
def paths():
    fig,(left,right) = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    left.plot(rs,target[flat],color=ink,lw=2.5,label="Direct")
    for key,color in [("gap",teal),("edge",orange)]:
        removed = rs[masks[key][flat]]
        left.axvspan(removed.min()-d/2,removed.max()+d/2,color=color,alpha=.1)
        left.plot(rs,pred[key][flat],ls="--",color=color,label=key)
    left.set(xlabel="C–O length (Å)",ylabel="Relative energy (kcal/mol)",
             title="Rigid formaldehyde · planar")
    def closed(v):
        order=np.argsort(phi)
        return np.r_[phi[order],180],np.r_[v[order],v[anti]]
    right.plot(*closed(energy),color=ink,lw=2.5,label="Direct")
    for key,color in [("distributed",teal),("missing_arc",orange)]:
        used = torsion[key+"_train"].to_numpy()
        right.plot(*closed(torsion[key].to_numpy()),ls="--",color=color,
                   label=key.replace("_"," "))
        right.scatter(phi[used],energy[used],s=56 if key=="distributed" else 19,
                      color=color,zorder=4)
    right.set(xlabel="C–C–O–H angle (degrees)",ylabel="Relative energy (kcal/mol)",
              title="Rigid ethanol · OH rotation",xticks=[-180,-90,0,90,180])
    for ax in (left,right):
        ax.legend(frameon=False,fontsize=8)
    plt.show()
paths()
```

![B03-extrapolation · result 2](figures/B03-extrapolation-2.png)

## 9 · Which scientific claims survived?

**Interpolation.** On the 44 scattered holes the MAE is 0.0021 kcal/mol. It reaches 0.0211 across the interior gap and 0.3657 at the extrapolated edge. The final number summarizes a different region. Restricting to the same 22 structures gives 0.0267 in the gap and 0.0622 at the edge. The closer edge column at 1.335 Å is actually more accurate in the edge fit. At 1.350 Å the edge fit misses by 0.106 kcal/mol on average, compared with 0.023 in the gap. Both geometry and bracketing matter.

**Shape.** All three models reproduce the sampled planar minimum at 1.185 Å and return a coarse local curvature within 0.2% of the direct value. The edge model nevertheless has a worst held-out error above 1 kcal/mol. Accurate behavior in the low-energy well provides little evidence about that outer limit.

**Torsion.** The direct rigid path rises by 2.158 kcal/mol from anti to 0°. The distributed design predicts 2.082 and the missing-arc design only 0.985 kcal/mol. It even relocates the highest sampled point to the vicinity of ±115°. Either sign can win by numerical roundoff. Periodicity joins the endpoints correctly but supplies no evidence about the interior of a long unsampled arc.

A full-dimensional study of [ethanol potential energy surfaces](https://pubmed.ncbi.nlm.nih.gov/39361051/) goes beyond aggregate errors to test stationary points, normal-mode frequencies and torsional potentials. Our rigid scans isolate a small subset of those diagnostics. To evaluate dynamics we would need independent trajectories, gradients and dynamical observables. [Fu and co-workers](https://arxiv.org/abs/2210.07237) examine why a small prediction error need not guarantee accurate simulations.

This experiment exposes the cost of missing a region after labeling the whole grid. In B04 we can hide the unqueried energies, choose which calculation to request next and test whether the choice improves the surface at a fixed budget.

[Previous · Kernel ridge regression](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.md) · [Next · Gaussian processes and active learning](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.md)
