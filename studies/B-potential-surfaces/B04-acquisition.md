# B04 · Which electronic calculation should come next?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.md) · [Part B](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/README.md)

A geometry is cheap to specify. Its electronic energy may be expensive to obtain. Suppose we have eight single points on the rigid formaldehyde surface and can afford 32 more. We will decide where to spend them, track the marginal value of each batch and test whether small reported uncertainties really mean small errors.

We can rehearse that decision because the full RHF/6-31G* grid already exists. Our acquisition function receives coordinates only. The regression routine receives just the selected energies. Two disjoint sets of withheld calculations score the decisions afterwards. This is a retrospective test of a sampling strategy on one molecule. The target is the cost of approximating this particular slice of the ground-state surface.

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

## 1 · Decide what counts as new information

Use the C–O length $r$ and the oxygen height $h$ above the CH₂ plane. Mirror images at opposite heights have the same energy in this calculation. Retain only the nonnegative half. Including one mirror in training and the other in evaluation would exaggerate generalization.

The three longest bond lengths form a locked **test strip**. They require extrapolation along $r$. Inside the shorter-bond region, draw 24 **validation** geometries once to monitor interpolation. All other points make up the **pool**. Here “interior” means inside the shorter-bond domain. A validation site may still lie on a boundary or outside the convex hull of a sparse design. The test strip is locked for this acquisition experiment. It overlaps regions explored in earlier studies, so the comparison is retrospective throughout. The anchor at 1.20 Å and zero height fixes the energy reference. Count this calculation in every budget. Energy shifts using a minimum found from all the labels would give the learner information it has not paid for.

```python
half = df.loc[df.h >= -1e-10].sort_values(["r","h"]).reset_index(drop=True)
x = half[["r","h"]].to_numpy(float)
anchor = np.flatnonzero(np.isclose(x[:,0],1.20) & np.isclose(x[:,1],0))
assert len(anchor)==1 and len(x)==231
anchor = int(anchor[0])
test = np.flatnonzero(x[:,0] >= 1.35-1e-10)
eligible = np.setdiff1d(np.arange(len(x)),test)
validation = np.sort(np.random.default_rng(221).choice(
    np.setdiff1d(eligible,[anchor]),24,replace=False))
pool = np.setdiff1d(eligible,validation)
assert anchor in pool and len(test)==33
assert np.array_equal(np.sort(np.r_[pool,validation,test]),np.arange(len(x)))
print("Pool, validation, test",len(pool),len(validation),len(test))
print("Test distances (Å)",np.unique(x[test,0]))
```

```text
Pool, validation, test 174 24 33
Test distances (Å) [1.35  1.365 1.38 ]
```

## 2 · From kernel ridge regression to a distribution over functions

The ridge interpolator gave one fitted function. A Gaussian process (GP) specifies a probability law for function values at any finite collection of inputs. Its mean specifies the prediction before observing data. Its covariance specifies which energy deviations we expect to move together.

Take zero prior mean for relative energy and a Gaussian covariance. For geometry $i$ put $x_i=(r_i,h_i)$. The covariance is

$$
k(x_i,x_j)=s_f^2\exp\left[-\frac{1}{2}\left(
\frac{(r_i-r_j)^2}{\ell_r^2}+\frac{(h_i-h_j)^2}{\ell_h^2}
\right)\right].
$$

Each squared distance is dimensionless. One length scale in either direction gives correlation $\exp(-1/2)$. Before observing labels we fix $\ell_r=0.065$ Å, $\ell_h=0.14$ Å and $s_f=12$ kcal/mol. These are illustrative choices, not fitted constants of formaldehyde. We use raw nonnegative heights in this GP. In contrast to the even kernel of B03, this prior does not enforce a zero height derivative at the plane. The different scales allow a quicker change under a bond stretch than under a displacement of the same size. The prior eventually pulls predictions back to zero outside its support. That behavior is physically suspect for both compressed bonds and dissociation.

Take $n$ selected calculations with energies $y$ and $m$ query points with latent energies $f_q$. Denote the training covariance by $K$, the training-to-query block by $B$ and the query covariance by $D$. Independent observation noise with variance $\sigma_n^2$ contributes only to $C=K+\sigma_n^2 I$. In this example we do not posit physical noise in the electronic energies. A small diagonal regularizer will stabilize the numerical solve.

Stack the selected observations above the query values in one joint vector. Specify its zero-mean Gaussian law by four covariance blocks.

$$
z=(y^\mathsf{T},f_q^\mathsf{T})^\mathsf{T},\qquad
z\sim\mathcal{N}(0,J).
$$

$$
J_{11}=C,\quad J_{12}=B,\quad J_{21}=B^\mathsf{T},\quad J_{22}=D.
$$

The top block row has $n$ rows. The lower one has $m$. The cross-covariance $B$ has shape $n\times m$. Its transpose in the lower left preserves symmetry.

To derive the conditional distribution, subtract a linear prediction $Ay$ from $f_q$. Its residual has cross-covariance $B^\mathsf{T}-AC$ with $y$. Choose $A=B^\mathsf{T}C^{-1}$. The cross-covariance then vanishes. Because the residual and $y$ are jointly Gaussian they are independent. Expand the residual covariance to get

$$
D-AB-B^\mathsf{T}A^\mathsf{T}+ACA^\mathsf{T}
=D-B^\mathsf{T}C^{-1}B.
$$

Conditioning fixes $Ay$ and leaves the residual distribution alone. Hence

$$
\mu_q=B^\mathsf{T}C^{-1}y,\qquad
\Sigma_q=D-B^\mathsf{T}C^{-1}B.
$$

The mean is a kernel ridge prediction under these conventions. The diagonal of the second term measures how much prior variance the selected geometries remove. For noisy future measurements one would add their observation variance separately. See [Rasmussen and Williams, chapter 2, especially Algorithm 2.1](https://gaussianprocess.org/gpml/chapters/RW2.pdf).

## 3 · Implement the posterior without a matrix inverse

Divide the covariance blocks by $s_f^2$. Let $R$ denote the resulting correlation matrix for the entire coordinate grid. Build $L$ with $LL^\mathsf{T}=R_{SS}+jI$ for selected indices $S$. The jitter $j$ is dimensionless. In energy units it corresponds algebraically to a variance $s_f^2j$. It compensates for finite precision and should not be interpreted as a measured electronic error.

Compute $V=L^{-1}R_{Sq}$ and $u=L^{-1}y_S$. Then $\mu_q=V^\mathsf{T}u$. For geometry $a$ the variance is $s_f^2(1-\sum_i V_{ia}^2)$. Summing down the rows of $V$ leaves one value per query. Avoid building the full $m$ by $m$ posterior covariance when only individual intervals are needed.

```python
from scipy.linalg import solve_triangular

length = np.array([.065,.14])
amplitude = 12.
jitter = 1e-10
distance2 = np.sum(((x[:,None,:]-x[None,:,:])/length)**2,axis=2)
R = np.exp(-.5*distance2)

def factors(selected,query,j=jitter):
    K = R[np.ix_(selected,selected)]
    L = np.linalg.cholesky(K+j*np.eye(len(selected)))
    V = solve_triangular(L,R[np.ix_(selected,query)],lower=True)
    variance = 1. - (V*V).sum(axis=0)
    if variance.min() < -1e-8:
        raise ArithmeticError("Variance too negative for a roundoff correction")
    return L,V,np.maximum(variance,0.)

def posterior(selected,energies,query,j=jitter):
    assert energies.shape==(len(selected),)
    L,V,var = factors(selected,query,j)
    u = solve_triangular(L,energies,lower=True)
    return V.T@u, amplitude*np.sqrt(var)

print("Full grid correlation matrix",R.shape)
print("Full grid condition numbers before and after jitter",
      f"{np.linalg.cond(R):.2e}",f"{np.linalg.cond(R+jitter*np.eye(len(x))):.2e}")
```

```text
Full grid correlation matrix (231, 231)
Full grid condition numbers before and after jitter 1.26e+19 6.92e+11
```

With one selected point at distance $d$ in scaled coordinates, the posterior mean is its energy times $\exp(-d^2/2)/(1+j)$. The remaining fraction of prior variance is $1-\exp(-d^2)/(1+j)$. Even when the observed energy is exactly zero, the variance decreases. A short calculation on the actual anchor and a second check against [scikit-learn's GaussianProcessRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html) test both branches of the code.

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF

def labels(indices):
    return half.E.to_numpy(float)[indices]

def initial(seed):
    draw = np.random.default_rng(seed).choice(
        np.setdiff1d(pool,[anchor]),7,replace=False)
    return np.r_[anchor,draw]

_,_,single = factors([anchor],pool)
np.testing.assert_allclose(single,1-np.exp(-distance2[anchor,pool])/(1+jitter),atol=1e-12)
first = initial(0)
target = labels(first)
assert abs(target[0])<1e-7
mu,sd = posterior(first,target,pool)
gp = GaussianProcessRegressor(kernel=ConstantKernel(amplitude**2)*RBF(length),
                              alpha=amplitude**2*jitter,optimizer=None,normalize_y=False)
gp.fit(x[first],target)
mu_lib,sd_lib = gp.predict(x[pool],return_std=True)
np.testing.assert_allclose(mu,mu_lib,atol=1e-7)
np.testing.assert_allclose(sd,sd_lib,atol=2e-7)
print("Largest mean and SD differences (kcal/mol)",
      f"{abs(mu-mu_lib).max():.2e}",f"{abs(sd-sd_lib).max():.2e}")
print("First observed geometry, energy and posterior SD",
      x[anchor],target[0],sd[pool==anchor][0])
```

```text
Largest mean and SD differences (kcal/mol) 3.91e-14 2.37e-10
First observed geometry, energy and posterior SD [1.2 0. ] 0.0 0.00012000000496442215
```

The library takes `alpha` in covariance units, so we multiply the jitter by the squared amplitude. Disabling its optimizer keeps the two priors identical. A different fitted kernel would test a different statistical model. See [the library's prediction code](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/gaussian_process/_gpr.py).

### Assemble one joint Gaussian explicitly

Use the first eight observations and three unobserved pool geometries. The four blocks appear in the same order as above. Predicting all three together lets us check the off-diagonal covariance too. For this small example the Schur complement can be compared with the full joint covariance transformed by the residual map. Both routes should give the same positive semidefinite matrix. Only the training block receives jitter.

```python
queries=np.setdiff1d(pool,first)[:3]
C=amplitude**2*(R[np.ix_(first,first)]+jitter*np.eye(len(first)))
B=amplitude**2*R[np.ix_(first,queries)]
D=amplitude**2*R[np.ix_(queries,queries)]
joint=np.block([[C,B],[B.T,D]])
A=np.linalg.solve(C,B).T
residual_map=np.column_stack([-A,np.eye(len(queries))])
sigma=D-A@B
mu3,sd3=posterior(first,target,queries)
np.testing.assert_allclose(A@target,mu3,atol=1e-8)
np.testing.assert_allclose(sigma,residual_map@joint@residual_map.T,atol=1e-8)
np.testing.assert_allclose(sigma.diagonal(),sd3**2,atol=1e-8)
assert np.linalg.eigvalsh(joint).min()>-1e-8
assert np.linalg.eigvalsh(sigma).min()>-1e-8
print("Joint matrix shape",joint.shape)
print("Posterior covariance in (kcal/mol)²\n",sigma.round(4))
```

```text
Joint matrix shape (11, 11)
Posterior covariance in (kcal/mol)²
 [[47.7712 32.8556 17.2953]
 [32.8556 23.8832 13.7462]
 [17.2953 13.7462  9.2489]]
```

## 4 · Spend equal budgets

All three policies start at the same eight geometries for each of 12 seeds. We add one geometry at a time until the budget reaches 40. Intermediate scores at 8, 16, 24, 32 and 40 are checkpoints. They cannot influence selection.

- **Random** draws uniformly among unused pool points.
- **Farthest** maximizes the minimum scaled distance to a selected point. This geometric baseline uses exactly the GP's two length scales.
- **Variance** maximizes the GP posterior variance. A scalar Gaussian with variance $v$ has differential entropy $\log(2\pi e v)/2$. This policy therefore selects the most uncertain remaining point under the fixed prior. It need not minimize the eventual integrated error.

For fixed coordinates and hyperparameters the posterior covariance does not depend on energy values. We can generate these paths before reading the additional labels. This is a sequential design based on the assumed correlation structure. A procedure that refitted length scales after every energy would be label-dependent. For an example of more elaborate strategies on intermolecular surfaces see [Active learning in Gaussian process interpolation of potential energy surfaces](https://doi.org/10.1063/1.5051772).

A new Cholesky factorization costs order $n^3$ per step. We can afford that here. For thousands of geometries a rank-one update or an approximate GP deserves separate testing.

```python
policies = ["random","farthest","variance"]
seeds = range(12)
budgets = [8,16,24,32,40]

def design(seed,policy):
    chosen = initial(seed).tolist()
    rng = np.random.default_rng(1000+seed)
    while len(chosen)<budgets[-1]:
        left = np.setdiff1d(pool,chosen)
        if policy=="random":
            pick = rng.choice(left)
        else:
            if policy=="farthest":
                score = distance2[np.ix_(chosen,left)].min(axis=0)
            elif policy=="variance":
                _,_,score = factors(chosen,left)
            else:
                raise ValueError(policy)
            # Break numerical ties in the fixed grid order.
            pick = left[np.argmax(score.round(11))]
        chosen.append(int(pick))
    return np.array(chosen)

paths = {(seed,p):design(seed,p) for seed in seeds for p in policies}
log = []
for (seed,p),path in paths.items():
    assert len(np.unique(path))==40 and np.isin(path,pool).all()
    np.testing.assert_array_equal(path[:8],initial(seed))
    for step,k in enumerate(path,1):
        log.append([seed,p,step,half.id.iloc[k],*x[k]])
pd.DataFrame(log,columns=["seed","policy","step","id","r","h"]).to_csv(
    out/"B04-paths.csv",index=False)
for p in policies:
    print(p,"first addition (Å)",x[paths[0,p][8]])
```

```text
random first addition (Å) [1.125 0.21 ]
farthest first addition (Å) [1.335 0.14 ]
variance first addition (Å) [1.335 0.14 ]
```

## 5 · Score point estimates and intervals separately

At each checkpoint reveal only the selected energies to the regressor. Then score the estimates on both withheld sets. Given predictions $\mu_i$ and latent standard deviations $s_i$, a model-based 95% marginal interval is $\mu_i\pm 1.96s_i$. For $m$ reference calculations compute

$$
\mathrm{MAE}=\frac{1}{m}\sum_i|\mu_i-y_i|,\qquad
C_{95}=\frac{1}{m}\sum_i I(|\mu_i-y_i|\leq 1.96s_i).
$$

Here $I$ equals one when the condition holds and zero otherwise. Coverage alone rewards wide intervals, so we also report their mean full width. A small MAE can coexist with severe overconfidence. Neighboring geometries are correlated, and all seeds share the same evaluation grid. The fractions are descriptive diagnostics of this scan. A 95% marginal statement does not guarantee that the whole surface lies inside the bands simultaneously.

```python
records=[]
pointwise=[]
for (seed,p),path in paths.items():
    for budget in budgets:
        chosen = path[:budget]
        observed = labels(chosen)
        for region,idx in [("validation",validation),("test",test)]:
            mean,std = posterior(chosen,observed,idx)
            err = abs(mean-labels(idx))
            if budget==40:
                pointwise.extend((seed,p,region,i,m,s) for i,m,s in
                                 zip(half.id.to_numpy()[idx],mean,std))
            assert np.all(std>0) and np.isfinite(err).all()
            records.append([seed,p,budget,region,err.mean(),err.max(),
                            np.mean(err<=1.96*std),3.92*std.mean()])
pd.DataFrame(pointwise,columns=["seed","policy","region","id","mean","sd"]).to_csv(
    out/"B04-final.csv",index=False,float_format="%.12g")
metrics = pd.DataFrame(records,columns=["seed","policy","budget","region",
                                        "mae","max_error","coverage95","width95"])
metrics.to_csv(out/"B04-metrics.csv",index=False,float_format="%.10g")
summary = metrics.groupby(["region","budget","policy"])[["mae","coverage95","width95"]].mean()
print("Mean across 12 starts at the final budget")
print(summary.xs(40,level="budget").round(4).to_string())
for region in ("validation","test"):
    final = metrics[(metrics.region==region)&(metrics.budget==40)]
    paired = final.pivot(index="seed",columns="policy",values="mae")
    for ref in ("random","farthest"):
        d = paired.variance-paired[ref]
        print(region,"variance minus",ref,round(d.mean(),5),"kcal/mol",
              int((d<0).sum()),"wins out of",len(d))
```

```text
Mean across 12 starts at the final budget
                        mae  coverage95  width95
region     policy
test       farthest  2.9747      0.8485   7.2665
           random    3.4648      0.7172   7.6703
           variance  2.6554      0.6894   5.5829
validation farthest  0.0764      0.9861   0.4226
           random    0.1192      0.9792   0.6090
           variance  0.0778      0.9549   0.3772
validation variance minus random -0.04137 kcal/mol 11 wins out of 12
validation variance minus farthest 0.0014 kcal/mol 7 wins out of 12
test variance minus random -0.8094 kcal/mol 10 wins out of 12
test variance minus farthest -0.31926 kcal/mol 7 wins out of 12
```

The pairing is intentional. A fortunate starting set can help every method. Comparing each method to another at the same start removes that nuisance from the comparison. The plots show means and the middle half of the observed seed outcomes. The shaded regions measure sensitivity to design choices, whereas the GP variance measures uncertainty under a probabilistic model.

```python
colors = dict(random=ink,farthest=orange,variance=teal)
fig,axes = plt.subplots(2,2,figsize=(10,6.6),layout="constrained")
for col,region in enumerate(["validation","test"]):
    for p in policies:
        group = metrics[(metrics.region==region)&(metrics.policy==p)].groupby("budget")
        for row,key in enumerate(["mae","coverage95"]):
            g = group[key]
            a = axes[row,col]
            a.plot(budgets,g.mean(),"o-",color=colors[p],label=p,ms=4)
            a.fill_between(budgets,g.quantile(.25),g.quantile(.75),color=colors[p],alpha=.12)
            a.set_xticks(budgets)
    axes[0,col].set(title=["Interior validation","Long-bond test"][col],
                    yscale="log",ylabel="MAE (kcal/mol)")
    axes[1,col].axhline(.95,color=".4",ls=":",lw=1)
    axes[1,col].set(xlabel="Selected electronic calculations",ylabel="95% coverage",ylim=(-.05,1.05))
axes[0,0].legend(frameon=False,fontsize=8)
fig.suptitle("Rigid formaldehyde scan · fixed GP prior")
plt.show()
```

![B04-acquisition · result 1](figures/B04-acquisition-1.png)

## 6 · Inspect a decision in coordinate space

Each panel uses the same coordinates. White circles mark the acquired calculations and the orange cross marks the **next** acquisition, if any. The dashed line separates the locked test strip on the right. The first two panels share an energy scale, and the last two share a scale in kcal/mol for comparing absolute residuals with 95% interval half-widths. Coordinates where the error exceeds that half-width miss the nominal interval.

The full half-grid appears here only for retrospective inspection. In a live calculation we would have the middle prediction and interval information before acquiring new labels. A complete reference error map requires the remaining labels.

```python
def inspect_design(policy="variance",budget=24,seed=0):
    path=paths[seed,policy]
    chosen=path[:budget]
    mean,std=posterior(chosen,labels(chosen),np.arange(len(x)))
    truth=labels(np.arange(len(x)))
    values=[truth,mean,abs(truth-mean),1.96*std]
    bounds=[(min(truth.min(),mean.min()),max(truth.max(),mean.max())),
            (0,max(values[2].max(),values[3].max()))]
    fig,panels=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for k,(ax,z,title) in enumerate(zip(panels.flat,values,
              ["RHF reference","GP mean","Absolute error","95% half-width"])):
        lo,hi=bounds[k//2]
        pic=ax.pcolormesh(np.unique(x[:,0]),np.unique(x[:,1]),z.reshape(21,11).T,
                          shading="nearest",cmap=["viridis","magma"][k//2],vmin=lo,vmax=hi)
        ax.scatter(*x[chosen].T,s=18,facecolors="white",edgecolors=ink,linewidths=.6)
        if budget<len(path):
            ax.scatter(*x[path[budget]],s=68,color=orange,marker="x",lw=2)
        ax.axvline(1.3425,color="white",ls="--",lw=1)
        ax.set(xlabel="C–O length (Å)",ylabel="O height (Å)",title=title)
        if k%2:
            fig.colorbar(pic,ax=panels[k//2,:],label="kcal/mol")
    fig.suptitle(f"Rigid formaldehyde · {policy} · {budget} energies · seed {seed}")
    plt.show()
inspect_design()
```

![B04-acquisition · result 2](figures/B04-acquisition-2.png)

```python
def interactive_view(**controls):
    panel=widgets.interactive(inspect_design,**controls)
    display(panel)
    return panel

controls=interactive_view(policy=["variance","farthest","random"],
    budget=widgets.IntSlider(min=8,max=40,value=24,continuous_update=False),
    seed=widgets.IntSlider(min=0,max=11,value=0,continuous_update=False))
```

## 7 · What would justify another calculation?

At 40 points the variance policy averages **0.078 kcal/mol** on interior validation and **2.655 kcal/mol** on the stretched test geometries. It improves on random selection on the test strip in 10 of 12 paired starts. Farthest-point sampling is competitive. Its mean interior MAE is slightly lower than variance sampling, even though variance sampling wins seven of those twelve individual comparisons. The magnitude of a win matters as well as its frequency.

For the variance policy, nominal 95% bands cover about **95.5%** of interior points but only **68.9%** of the extrapolation cases. Even on the same test region, going from 32 to 40 points reduces mean error while decreasing mean coverage from 80.6% to 68.9%. Look at the change in mean full width from 8.01 to 5.58 kcal/mol. The bands tighten faster than all the errors disappear. A ranking by mean error can therefore give a different recommendation from a ranking by coverage. Neither result establishes that the GP has identified the right prior for a new molecule.

In a prospective calculation the validation and test references also cost time. The 40-point budget counts acquired energies including the anchor. Add 24 validation and 33 test references for a complete single-run audit, or reuse them across policies as we did here. This replay does not measure wall-clock acceleration. In particular, a failed SCF would consume time without delivering an energy.

For a new surface, first identify which region matters for the observable. If motion explores stretched geometries, change the acquisition domain to include such geometries and reserve a **new** independent audit region. A small interpolation error on the old domain cannot certify that expansion. Before using this model for dynamics we would also need independent gradients, off-scan distortions and a check of trajectory stability.

[Previous · Testing extrapolation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.md) · [Return to the project](https://github.com/Dilawars9/molecular-machine-learning)
