# F01 · Machine learning in computational chemistry

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

A neutral molecule in our data has three atoms that are neither carbon nor hydrogen and a calculated dipole of 0.3013 D. Another has the same count and a dipole of 15.6361 D. Imagine receiving a third structure with the instruction to estimate its dipole using only that one number. The uncomfortable part of the assignment is deciding what it is possible to learn.

This chapter starts by building a predictor simple enough to inspect completely. We then change the object being predicted, first to the energy of a rotating bond and then to the probability of occupying an excited state. That sequence separates three choices that are easy to confuse when reading the literature. We choose **what information to keep**, **how to learn from it**, and **which future calculation the result should support**.

## Start a clean calculation

Use a CPU runtime and run the cells in order. This notebook is independent of the other chapters. Its loader checks each SHA-256 digest before reading the data. A checkout uses local files. Colab uses a pinned public revision and writes results to the session directory. In a checkout, results go to `runs/`. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [QM9 sample](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data) pairs 5,000 molecular records with [Ramakrishnan et al.](https://doi.org/10.1038/sdata.2014.22) geometries and calculated properties. The [rigid scans](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) are PySCF RHF/6-31G* single points. The [fulvene records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/fulvene) come from [Toldo et al.](https://doi.org/10.6084/m9.figshare.14446998.v1), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The total download is about 41 MB.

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
eth = pd.read_csv(BytesIO(fetch("ethanol.csv","be6b07c0461a78b9dd61b67147b1b42264e49a85014b27d51e73b8667c77b10d")))
assert eth.converged.all() and np.isfinite(eth.E).all()
with np.load(BytesIO(fetch("geometry.npz","259cd2d8cec213ef1ef85178ccc7b3edd560a7ea31c5f0fe689cf9b70f6cfc08")),allow_pickle=False) as arrays:
    geo = {key:arrays[key] for key in arrays.files}
assert np.array_equal(geo["ids"],qm.id.to_numpy())
assert len(geo["start"])==len(qm)+1 and geo["start"][-1]==len(geo["R"])
with np.load(BytesIO(fetch("fulvene/adjnac.npz","30ead3076046c926d6dac35983b25e0e270e3a27caab1e796311ab99453ce95a")),allow_pickle=False) as archive:
    nx = {key:archive[key] for key in ("traj","step","state","partition","energy")}
print("NumPy",np.__version__,"pandas",pd.__version__,"scikit-learn",sklearn.__version__)
```

```text
NumPy 2.4.3 pandas 2.3.3 scikit-learn 1.7.2
```

## 1 · From an electronic calculation to a learning problem

For given nuclei and a specified electronic problem, write the clamped-nuclei equation as

$$
\hat H_{\mathrm{el}}(Z,R)\Psi_s=E_s^{\mathrm{el}}(Z,R)\Psi_s.
$$

The nuclear charges $Z$, positions $R$, total charge, spin and choice of state matter. A calculation also has a method, a basis, convergence settings and a convention for reporting the observable. Denote this collection of choices by $c$. When we ask a code for a result $y$, write the whole operation as $y=\mathcal{Q}(Z,R,c)$. For a dipole magnitude, the observation might be the norm of the electronic plus nuclear dipole at a geometry optimized using the chosen protocol.

For neutral molecules the vector in atomic units is

$$
\boldsymbol{\mu}=\sum_A Z_A R_A-\int r\rho(r)\mathrm{d}^3r,
\qquad y=\Vert\boldsymbol{\mu}\Vert .
$$

The density integrates to the number of electrons. Under a common translation by $b$, the vector acquires $b(\sum_A Z_A-N_e)$, which vanishes for a neutral system. Rotation changes the vector components but leaves the norm unchanged. We already have two constraints on a sensible predictor before looking at a single data row. [A01](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.md) constructs this quantity from an actual density matrix.

A **supervised learning** calculation uses examples with known outputs. A representation $\phi$ turns the available input into a list of numbers $x$. Given training pairs $(x_i,y_i)$, choose a function $f_\theta$ by adjusting its parameters $\theta$ to minimize a measure of disagreement with the examples. The stored result of that procedure is a fitted model. Evaluating the model at a new input is called inference.

$$
x_i=\phi(Z_i,R_i,c_i),\qquad
\hat\theta=\arg\min_\theta\frac{1}{n}\sum_{i=1}^{n}
\ell(y_i,f_\theta(x_i)),\qquad
\hat y_{\mathrm{new}}=f_{\hat\theta}(x_{\mathrm{new}}).
$$

Here $\ell$ is a **loss**, a penalty for one prediction. The average in the middle is the empirical risk. The hat marks an estimate. We use a squared loss shortly and derive its minimum without needing calculus. F03–F04 develop the vector notation and derivatives used in more general fits. The minimization only compares members of the chosen family of functions. Changing the representation or the family changes which outputs the optimizer can possibly produce. In chemical applications the most consequential decision is often hidden inside $\phi$.

## 2 · Turn real molecular records into one feature

We use dipole magnitudes in debye from [QM9](https://doi.org/10.1038/sdata.2014.22), calculated using B3LYP/6-31G(2df,p). The repository retains 5,000 distinct connectivities. The calculation protocol is shared, so it is implicit in this model. Changing it would change the meaning of the labels.

The molecular data occupy two different tables. One row of `qm` corresponds to a molecule. The atomic numbers and coordinates in `geo` are concatenated over molecules. Consecutive offsets delimit the atoms belonging to one row. This arrangement avoids filling each molecule to the size of the largest one. First inspect one record and verify that the identifiers align. The 2D drawings use the supplied molecular graph. The numerical labels come from the published electronic calculations.

```python
from rdkit import Chem
from rdkit.Chem import Draw
from IPython.display import Image as NotebookImage

def molecule(i):
    a,b=geo["start"][i:i+2]
    return geo["Z"][a:b],geo["R"][a:b]

tr=qm.split.eq("train").to_numpy()
y=qm.mu_D.to_numpy()
idx=np.flatnonzero(tr)[0]
z,R=molecule(idx)
print(qm.loc[idx,["id","smiles","mu_D","split"]].to_string())
print("Atomic numbers",z)
print("First three positions (Å)\n",R[:3])

def hetero_count(z):
    return int(np.isin(z,[7,8,9]).sum())

h=np.array([hetero_count(molecule(i)[0]) for i in range(len(qm))])
assert set(np.unique(geo["Z"]))=={1,6,7,8,9}
assert qm.identity.is_unique and np.isfinite(y).all()
print(pd.crosstab(h,qm.split,rownames=["N + O + F"]).to_string())
```

```text
id                   124996
smiles    CC1=C(CO)C(N)=NO1
mu_D                 2.9603
split                 train
Atomic numbers [6 6 6 6 8 6 7 7 8 1 1 1 1 1 1 1 1]
First three positions (Å)
 [[ 0.19002764  1.54286115  0.15724484]
 [-0.0235393   0.07157636  0.08874668]
 [-1.13701459 -0.70780678  0.00614797]]
split      family  random  train  validation
N + O + F
0               0      33    137          21
1              54     107    553         108
2             222     204   1018         212
3             265     180    829         187
4              87      99    359          87
5              14      27    132          32
6               1       3     19           6
7               0       1      3           0
```

The feature $h$ counts nitrogen, oxygen and fluorine. It discards the distinction between these elements, nearly all of the molecular graph and every bond direction. Our first model assigns one scalar $\theta_j$ to every count $j$. For example, all 829 training molecules with three such atoms must receive exactly the same prediction. Examine the extreme pair in that group.

```python
group3=np.flatnonzero(tr & (h==3))
examples=group3[[y[group3].argmin(),y[group3].argmax()]]
mols=[Chem.MolFromSmiles(qm.smiles[i]) for i in examples]
assert all(Chem.GetFormalCharge(m)==0 for m in mols)
pic=Draw.MolsToGridImage(mols,molsPerRow=2,subImgSize=(345,215),
        legends=[f"QM9 {qm.id[i]}    {y[i]:.4f} D" for i in examples],returnPNG=True)
display(NotebookImage(data=pic if isinstance(pic,bytes) else pic.data))
print(qm.loc[examples,["id","smiles","mu_D"]].to_string(index=False))
```

![F01-landscape · result 1](figures/F01-landscape-1.png)

```text
    id                   smiles    mu_D
122853             COC(=O)CCCCO  0.3013
 81578 [NH3+]C1C2CC1C2C([O-])=O 15.6361
```

On the right, oppositely charged groups occupy distinct sites in a net neutral molecule. The group count says nothing about this separation or the cancellation of local contributions. A formal charge in a graph also differs from a partial charge obtained by partitioning the electron density. The picture suggests an explanation for the large dipole. Inferring a quantitative charge distribution from one scalar dipole magnitude would be underdetermined.

## 3 · Learning by averaging, derived two ways

Choose the squared error $\ell(y,a)=(y-a)^2$. For the $n_j$ examples with $h_i=j$ we need to minimize

$$
L_j(a)=\sum_{i:h_i=j}(y_i-a)^2.
$$

Write $y_i-a=(y_i-\bar y_j)+(\bar y_j-a)$ and square. The cross term sums to zero because the deviations from the group mean add to zero. Therefore

$$
L_j(a)=\sum_{i:h_i=j}(y_i-\bar y_j)^2+n_j(a-\bar y_j)^2.
$$

The first term is fixed by the observations. The second is nonnegative and vanishes at the mean. Alternatively, $L_j'(a)=2n_ja-2\sum_{i:h_i=j}y_i$ vanishes at the same point and $L_j''(a)=2n_j$ is positive in an occupied group. Both arguments expose the empty-group problem. If $n_j=0$, the training objective does not determine $a$.

For three heteroatoms use the observations to draw the loss itself. Move the proposed prediction in the notebook. The lower envelope comes from information discarded in the representation. This conditional spread occurs even though we did not inject random noise into any electronic calculation.

```python
means={}
for j in np.unique(h[tr]):
    labels=y[tr & (h==j)]
    means[int(j)]=labels.sum()/len(labels)
baseline=y[tr].mean()
assert set(h).issubset(means)
pred=np.array([means[j] for j in h])

def loss_landscape(count=3,estimate=5.0):
    obs=y[tr & (h==count)]
    mean=means[count]
    a=np.linspace(0,9,240)
    mse=((obs[:,None]-a[None,:])**2).mean(0)
    np.testing.assert_allclose(mse,obs.var()+(a-mean)**2)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.7,3.7),layout="constrained")
    ax.hist(obs,bins=np.linspace(0,max(9,obs.max()+.1),31),color=teal,alpha=.75)
    ax.axvline(mean,color=ink,label=f"Mean {mean:.2f} D")
    ax.axvline(estimate,color=orange,ls="--",label=f"Trial {estimate:.2f} D")
    ax.set(xlabel="Reference magnitude (D)",ylabel="Training molecules",
           title=f"N + O + F = {count}   ·   n = {len(obs)}")
    ax.legend(frameon=False)
    bx.plot(a,mse,color=ink)
    bx.axhline(obs.var(),color=teal,ls="--",label="Minimum at group mean")
    bx.scatter([mean,estimate],[obs.var(),((obs-estimate)**2).mean()],c=[teal,orange],s=55,zorder=3)
    bx.set(xlabel="Common prediction (D)",ylabel="Mean square error (D²)",
           title=f"Cost of moving away   +{(estimate-mean)**2:.2f} D²")
    bx.legend(frameon=False,loc="upper center")
    plt.show()

loss_landscape()
```

![F01-landscape · result 2](figures/F01-landscape-2.png)

```python
loss_view=widgets.interactive(loss_landscape,
    count=widgets.IntSlider(min=0,max=7,value=3,description="Count",continuous_update=False),
    estimate=widgets.FloatSlider(min=0,max=9,value=5,step=.05,description="Trial (D)",continuous_update=False))
display(loss_view)
```

The fitted value at three is 2.980 D. A count of seven has only three training examples. A precise numerical answer in that bin can change dramatically if we resample those molecules. Even if the true relationship were smooth across neighboring counts, independent bin means could jump around. Pooling information across bins imposes a new assumption about the relationship.

A constant predictor is the same derivation applied to a single group. Splitting by count must reduce or preserve training mean square error because the grouped model can always choose all its parameters equal. With the fitted group means, the gain in training performance has an exact form.

$$
\frac{1}{n}\sum_i(y_i-\bar y)^2
=\frac{1}{n}\sum_i(y_i-\hat y_i)^2+
\frac{1}{n}\sum_i(\hat y_i-\bar y)^2.
$$

The first term on the right averages the spread within groups. The second describes how far their means move from the global mean. Both use training observations here. Substituting new observations generally brings back a cross term.

```python
within=np.mean((y[tr]-pred[tr])**2)
between=np.mean((pred[tr]-baseline)**2)
np.testing.assert_allclose(within+between,y[tr].var())
print("Training mean (D)",round(baseline,4))
print("Total, within, between (D²)",np.round([y[tr].var(),within,between],5))
print("Fraction explained on training molecules",round(between/y[tr].var(),4))
```

```text
Training mean (D) 2.4884
Total, within, between (D²) [2.11557 1.55379 0.56179]
Fraction explained on training molecules 0.2655
```

## 4 · Change the molecules used to judge the model

A **training set** determines parameters. A **validation set** helps choose among models. A **test set** evaluates a fixed decision. These roles describe how information is used. Revising a predictor repeatedly after seeing its test errors turns that test into another source of model-selection information.

Here we keep a fixed rule throughout. The random test contains new non-nitriles. The family test contains only nitriles, excluded from training. Root mean square error gives large misses extra influence and returns to debye after the square root. The mean signed error distinguishes underprediction from overprediction. We define the sign as prediction minus reference.

```python
records=[]
for split in ["train","validation","random","family"]:
    keep=qm.split.eq(split).to_numpy()
    for name,p in [("constant",np.full(len(y),baseline)),("count",pred)]:
        error=p[keep]-y[keep]
        records.append([split,name,len(error),np.mean(abs(error)),
                        np.sqrt(np.mean(error**2)),np.mean(error)])
scores=pd.DataFrame(records,columns=["split","model","n","mae_D","rmse_D","bias_D"])
print(scores.round(4).to_string(index=False))
scores.to_csv(out/"F01-scores.csv",index=False)
qm[["id","split","mu_D"]].assign(hetero=h,pred_D=pred).to_csv(out/"F01-dipoles.csv",index=False)
```

```text
     split    model    n  mae_D  rmse_D  bias_D
     train constant 3050 1.0870  1.4545 -0.0000
     train    count 3050 0.8778  1.2465 -0.0000
validation constant  653 1.0819  1.3637  0.0184
validation    count  653 0.9484  1.2260  0.0900
    random constant  654 1.1150  1.4497  0.0356
    random    count  654 0.9096  1.2506  0.0711
    family constant  643 1.7908  2.0658 -1.6942
    family    count  643 1.6853  1.9568 -1.4716
```

The count explains about 26.6% of the training variance. On the random test it reduces RMSE from 1.450 to 1.251 D. The family error remains 1.957 D and the mean signed error is −1.472 D. All of those counts occur in training. This is a concrete example of a representation hiding a change of chemistry. A check that merely rejects a number outside the training range would pass every one of these cases.

The fitted function estimates a conditional mean under a particular sampling scheme. Even with infinitely many observations from that scheme, a change in the mixture of bonding patterns at fixed count could move the conditional mean. Changing the loss changes the target as well. Absolute error is minimized by a median because moving the prediction upward increases the error for every point below and decreases it for every point above. These slopes balance at the middle of the ordered observations.

## 5 · Three meanings of a data row

Now put the independent chemical structures beside two very different data sets. The [ethanol scan](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) changes one hydroxyl torsion while holding the remaining coordinates fixed. All 72 rows have the same heteroatom count. The [Newton-X fulvene data](https://doi.org/10.6084/m9.figshare.14446998.v1) contain 200 initial conditions from one preparation protocol. A frame belongs to a path and inherits its history. For a clean comparison we display the first 50 fs, observed for every trajectory.

For the surface hopping calculation define $A_i(t)=1$ for a path on the upper surface after a nuclear cycle, zero otherwise. For a given preparation, its mean estimates an active-state probability. A single path is a binary realization. The probability is a property of an ensemble. A classifier can also predict a probability conditional on features of a path. For example, at a fixed time assume that the $n$ paths in a group are independent draws with a common excitation probability. If $k$ are excited, the negative log likelihood of a common Bernoulli probability is

$$
L(p)=-k\log p-(n-k)\log(1-p).
$$

Differentiating gives $-k/p+(n-k)/(1-p)$. Setting this to zero yields $np=k$ when both outcomes occur. If they all agree the maximum likelihood estimate is at the corresponding boundary. This derivation explains the familiar fraction $k/n$ and why it matters which objects enter the denominator.

```python
early=nx["step"]<=500
path_ids=np.unique(nx["traj"])
ticks=nx["step"][early].reshape(len(path_ids),-1)
np.testing.assert_array_equal(ticks,np.tile(np.arange(501),(200,1)))
np.testing.assert_array_equal(nx["traj"][early],np.repeat(path_ids,501))
A=nx["state"][early].reshape(200,-1)
times=np.arange(501)/10
fraction=A.mean(axis=0)
print("Rows in the archive",len(nx["state"]),"independent starts assumed",len(path_ids))
print("Active S1 at 10 and 20 fs",A[:,[100,200]].sum(0),"out of",len(A))
pd.DataFrame(dict(time_fs=times,n=len(A),excited=A.sum(0),fraction=fraction)).to_csv(
    out/"F01-occupancy.csv",index=False)

def compare_objects(trajectory=133,step=100):
    fig,(a,b,c)=plt.subplots(1,3,figsize=(12.6,3.7),layout="constrained")
    a.scatter(h[tr],y[tr],s=9,alpha=.19,color=teal)
    a.scatter(list(means.keys()),list(means.values()),color=ink,s=28,label="Mean")
    a.set(title="Different molecules",xlabel="N + O + F",ylabel="Dipole magnitude (D)")
    a.legend(frameon=False)
    b.plot(eth.phi,eth.E,color=teal,marker=".",lw=1.6)
    b.set(title="One ethanol molecule",xlabel="C–C–O–H angle (°)",ylabel="Relative energy (kcal/mol)")
    path=A[np.flatnonzero(path_ids==trajectory).item()]
    c.step(times,path,where="post",color=orange,lw=1.3,label=f"TRAJ{trajectory}")
    c.plot(times,fraction,color=ink,lw=2,label="200 paths")
    c.axvline(times[step],ls=":",color=ink)
    c.scatter(times[step],fraction[step],color=teal,s=42,zorder=4)
    c.set(title=f"Fulvene  ·  {times[step]:.1f} fs  ·  {fraction[step]:.1%} on S₁",
          xlabel="Time (fs)",ylabel="Active S₁ indicator or fraction",ylim=(-.06,1.08))
    c.legend(frameon=False,fontsize=8,loc="center right")
    plt.show()

compare_objects()
```

```text
Rows in the archive 120152 independent starts assumed 200
Active S1 at 10 and 20 fs [62 77] out of 200
```

![F01-landscape · result 3](figures/F01-landscape-3.png)

```python
objects_view=widgets.interactive(compare_objects,
    trajectory=widgets.IntSlider(min=1,max=200,value=133,description="Path",continuous_update=False),
    step=widgets.IntSlider(min=0,max=500,step=1,value=100,description="Step",continuous_update=False))
display(objects_view)
```

At 10 fs the excited fraction is 62/200. At 20 fs it has risen to 77/200. The first downward switch and the active state at a later time are distinct outcomes. [C04](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.md) follows the return events and compares the result with electronic populations from the amplitudes. This plot describes the simulation, with preparation, electronic method and hopping algorithm all held fixed.

A geometry-only model for ethanol is sensible on this rigid path because the signed dihedral reconstructs every moving coordinate. The same claim would be unsafe for the active state of a fulvene trajectory. Nuclear momenta, electronic amplitudes and earlier stochastic events also matter. Dividing each path randomly into training and test frames can give a flattering estimate of performance on a new initial condition.

## 6 · Locate an ML method inside the scientific calculation

Terms such as *supervised*, *neural*, *active* and *transfer* describe different design decisions. One project can use all four. It can fit a neural network to labeled energies, initialize its parameters from a previous fit and request new labels during dynamics. [Butler et al.](https://doi.org/10.1038/s41586-018-0337-2) provide a broad view of the field.

### The source of the learning signal

**Regression** predicts a numerical quantity such as a dipole or excitation energy. **Classification** assigns a class or a score to an input. A probabilistic classifier estimates the probability of an outcome, such as reaching a twisted region during a fixed time window. [C05](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.md) makes the cutoff explicit. Even a perfect forecast of that event would not determine the final photoproduct.

**Unsupervised learning** finds structure in the inputs without using a specified property as the target. Projection can preserve directions of large-amplitude motion. Clustering can group related structures. The [ULaMDyn analysis](https://doi.org/10.1039/D4DD00374H) shows how such representations help interpret excited-state trajectories. A cluster can arise from repeated visits or a high density of saved frames, so identifying a mechanism also requires chronology and electronic evidence.

**Self-supervised learning** creates its own prediction task from the structure of the data. In a contrastive molecular model, two altered views of a molecule can be trained to have similar embeddings, meaning learned numerical descriptions. The assumed alterations encode a physical judgment. Deleting a substituent might remove the feature responsible for an excitation. [MolCLR](https://doi.org/10.1038/s42256-022-00447-x) is an example of contrastive graph pretraining.

### Which electronic calculation to approximate

A **surrogate** approximates a chosen calculation at lower evaluation cost. In a direct fit one learns the expensive target itself. In [Δ-learning](https://doi.org/10.1021/acs.jctc.5b00099) one can start with a cheaper calculation and learn its correction,

$$
\widehat E_{\mathrm{high}}(R)=
E_{\mathrm{low}}(R)+f_\theta(\phi(R)),
\qquad y(R)=E_{\mathrm{high}}(R)-E_{\mathrm{low}}(R).
$$

The low-level prediction must also be available at inference. Different energy zeros or unmatched geometries contaminate the correction. More generally **multi-fidelity learning** combines observations of different cost or quality. **Transfer learning** reuses a learned representation or parameters for a new task, as in [ANI-1ccx](https://doi.org/10.1038/s41467-019-10827-4). A **foundation model** is pretrained for reuse across applications. [MolE](https://doi.org/10.1038/s41467-024-53751-y) provides an example for molecular graphs. The intended reuse does not establish accuracy for the spin states or bond-breaking region of a new system.

In a **physics-informed** design, a symmetry or differential relation can constrain an entire family of predictions. One can define forces as $F_A=-\nabla_A \hat E$, tying every force to the same scalar potential. A small energy error does not guarantee a small derivative error. F02 tests this explicitly. [Unke et al.](https://doi.org/10.1021/acs.chemrev.0c01111) review machine-learned force fields.

### Choosing data and designing molecules

In **active learning**, a model helps decide where to spend the next electronic calculation. Disagreement between fitted models is one possible signal. A committee can agree and still miss chemistry absent from all its training data. [Smith et al.](https://doi.org/10.1063/1.5023802) illustrate the sampling idea. [B04](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.md) compares acquisition policies on a known reference grid.

A **generative model** assigns probability to structures or strings and can propose candidates for inverse design. **Reinforcement learning** adjusts a policy over actions in response to a reward, for example increasing the probability of molecules with a desired predicted property. [REINVENT 4](https://doi.org/10.1186/s13321-024-00812-5) combines these ideas. A strong optimizer can exploit errors in a property model. Independent electronic calculations or measurements of proposed candidates remain indispensable.

### The experimental counterpart

In [Ahneman et al.'s C–N cross-coupling study](https://pubmed.ncbi.nlm.nih.gov/29449509/), experimental reaction performance supplies the response and calculated molecular descriptors inform the model. The observational unit is a reaction under specified conditions. Repeated reactions involving one substrate are informative about condition changes, but a test of transfer to an unfamiliar substrate must withhold that substrate. Instrument, batch, solvent, temperature and analytical definition of yield can all change what a label means.

## 7 · Returning to excited-state chemistry

A practical workflow starts by recording a state definition, molecular geometry and method alongside each numerical output from PySCF, ORCA, OpenMolcas or OpenQP. In a vertical spectrum project the targets could be excitation energies and oscillator strengths at prepared geometries. Sorting roots by energy and following a state's electronic character through a crossing answer different questions.

To drive nonadiabatic dynamics, a model must supply the quantities expected by the propagator at geometries the propagator actually visits. For example, an adiabatic interface may require energies, gradients and coupling information. A sign flip of one real electronic eigenvector leaves its energy unchanged but reverses its off-diagonal derivative coupling to another state. Training on inconsistent signs can drive a regression toward an unphysical average. [SchNarc](https://doi.org/10.1021/acs.jpclett.0c00527) illustrates ML coupled to SHARC, and [MELTS](https://doi.org/10.1021/acs.jctc.5c01454) brings active learning to Newton-X surface hopping.

These applications place the model at different points in the workflow. Training on completed Newton-X paths to forecast a later twist leaves the underlying dynamics unchanged. Replacing electronic evaluations inside the propagator changes the geometries that will subsequently be sampled. The second project needs tests of trajectory stability, state populations and branching as well as held-out electronic errors. The next chapter starts with a single periodic coordinate, where the entire learned function and its derivative can be inspected directly.

[Next · Physical models and learned functions](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.md)
