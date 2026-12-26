# C05 · Can ten femtoseconds of motion predict a later twist in fulvene?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.md) · [Part C](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/README.md)

Stop a Newton-X trajectory at 10 fs. Suppose an expensive calculation can continue for only a fraction of the starting conditions. Which ones look likely to visit a strongly twisted geometry during **40–50 fs**? Can we attach probabilities to these predictions and trust them when deciding where to spend that calculation time?

We will build a forecast from the positions alone, estimate every coefficient with a Newton solver, compare with a constant forecast and inspect individual errors in the molecular frame. The labels come from the [published fulvene trajectories](https://doi.org/10.6084/m9.figshare.14446998.v1). The forecasting experiment, observation windows and model are new analyses of the coupling-vector-adjusted ensemble. The result concerns this particular simulation protocol. No experimental yields enter the fit.

## Start a clean calculation

Run this notebook in order on a CPU. It reads all 200 trajectories of the **h-adjusted** fulvene ensemble of [Toldo et al.](https://doi.org/10.6084/m9.figshare.14446998.v1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Our [data record](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data/fulvene) describes the source, conversions and sampling. [C01](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.md) derives the frame table from raw records. No simulation software or paid runtime is required.

The loader checks the SHA-256 digest of a 39 MB array archive. It uses the local file in a checkout and a fixed public revision elsewhere. `xyz[k]` in Å belongs to `df.iloc[k]`, time is in fs, the potential energies in Hartree and their gap in eV. The post-cycle surface is `state` and the electronic weight on the upper state is `p1`. Results go to `runs/` locally or the current runtime directory in Colab. [Reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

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

rev="7d066a2eaa68da774ea284861be4da606d390bd3"
url="https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
root=next((p for p in (Path.cwd(),*Path.cwd().parents)
           if (p/"tools/fulvene.py").is_file() and (p/"data/fulvene").is_dir()),None)
out=root/"runs" if root else Path.cwd()
out.mkdir(exist_ok=True)

def fetch(name,checksum):
    if root:
        payload=(root/"data/fulvene"/name).read_bytes()
    else:
        with urlopen(url+rev+"/data/fulvene/"+name,timeout=120) as response:
            payload=response.read()
    if sha256(payload).hexdigest()!=checksum:
        raise ValueError("Unexpected file contents for "+name)
    return payload

bohr_A, hartree_eV = 0.529177210903, 27.211386245988
with np.load(BytesIO(fetch("adjnac.npz","30ead3076046c926d6dac35983b25e0e270e3a27caab1e796311ab99453ce95a")),
             allow_pickle=False) as data:
    xyz = data["bohr"] * bohr_A
    coeff = data["coeff"]
    coeff = coeff[:,:,0] + 1j*coeff[:,:,1]
    time,E0,E1,active,total = data["energy"].T
    df = pd.DataFrame(dict(traj=data["traj"].astype(int),step=data["step"].astype(int),
        time_fs=time,pre=data["pre"].astype(int),state=data["state"].astype(int),
        mult=data["mult"].astype(int), logged=data["log"],accepted=data["counts"][:,0],
        rejected=data["counts"][:,1],E0=E0,E1=E1,active=active,total=total,
        gap_eV=(E1-E0)*hartree_eV,p1=abs(coeff[:,1])**2,
        split=np.array(["train","validation","test"])[data["partition"]]))
df["hop"]=df.state!=df.pre
assert not df.duplicated(["traj","step"]).any() and df.traj.nunique()==200
assert np.array_equal(df.hop,df.logged) and len(xyz)==len(df)
print("Newton-X 2.2 • fulvene ADJNAC |",len(df),"frames |",df.traj.nunique(),"trajectories")
print("NumPy",np.__version__,"pandas",pd.__version__,"scikit-learn",sklearn.__version__)
```

```text
Newton-X 2.2 • fulvene ADJNAC | 120152 frames | 200 trajectories
NumPy 2.4.3 pandas 2.3.3 scikit-learn 1.7.2
```

## 1 · Freeze the question before fitting

Figure 7 and Eq. 19 of [do Casal and colleagues](https://ore.eu/article/view/49) motivate a threshold of 30° around the exocyclic bond. The paper discusses populations of **hops** in different torsion and bond-length regions, including a late wave of downward hops. Our question concerns a **geometry** on either surface. Every initial condition gets one vote even if multiple switches or returns occur.

Let $R_i(t)$ denote the Cartesian positions on trajectory $i$ and let $\phi$ measure methylene twist in degrees. We want the conditional probability

$$
p(x)=\Pr(Y=1\mid X=x),\qquad
X_i=f\big(R_i(0),R_i(0.1),\ldots,R_i(10)\big),\qquad
Y_i=\mathbf{1}\left[\max_{40\le t\le 50}\phi(R_i(t))\ge 30^\circ\right].
$$

Time is in fs. The maximum runs over saved observations 0.1 fs apart. A single observed visit counts. A trajectory can be positive even if it was already twisted at 10 fs. If instead we required the first passage after 40 fs we would have to exclude earlier visits in the label. A finite series can miss excursions between observations.

We need every label window, including those on trajectories that terminate before 60 fs. Checking the actual step vectors is stronger than counting rows. A duplicated step and an omitted step can cancel in that count. We explicitly restrict the feature function's input to the prefix so that a smoother, maximum or derivative can never look ahead.

```python
assert len(xyz)==len(df) and df.groupby("traj").split.nunique().eq(1).all()
assert not df.duplicated(["traj","step"]).any()
meta=df.drop_duplicates("traj").set_index("traj")[["split"]].sort_index()
ids=meta.index.to_numpy()
train,valid,test=[meta.split.eq(s).to_numpy() for s in ("train","validation","test")]
assert np.all(train.astype(int)+valid+test==1)
assert all(m.any() for m in (train,valid,test))

def extract_window(first,last):
    steps=np.arange(first,last+1)
    keys=pd.MultiIndex.from_product([ids,steps],names=["traj","step"])
    pos=pd.MultiIndex.from_frame(df[["traj","step"]]).get_indexer(keys)
    if (pos<0).any():
        raise ValueError("Missing observations. Review censoring before assigning labels.")
    rows=pos.reshape(len(ids),len(steps))
    assert np.allclose(df.time_fs.to_numpy()[rows],steps[None,:]/10)
    return xyz[rows].astype(float)

prefix=extract_window(0,100)
future=extract_window(400,500)
print("Prefix and outcome arrays",prefix.shape,future.shape)
print("Trajectories by partition",meta.split.value_counts().to_dict())
```

```text
Prefix and outcome arrays (200, 101, 12, 3) (200, 101, 12, 3)
Trajectories by partition {'train': 120, 'test': 40, 'validation': 40}
```

## 2 · Turn Eq. 19 into a label

Keep the one-based labels from C01–C04 in the equations and figure. Subtract one for each NumPy index. The axis points from ring atom C5 to exocyclic atom C6. For a ring neighbor $a$ and methylene hydrogen $b$, form the vectors from each end of this bond to its substituent. Project each perpendicular to the unit bond axis $e$. The angle between projections gives the unsigned dihedral.

$$
e=\frac{R_6-R_5}{\lVert R_6-R_5\rVert},\qquad
P=I-ee^\mathsf{T},\qquad
u=P(R_a-R_5),\qquad v=P(R_b-R_6).
$$

$$
d_{ab}=\frac{180^\circ}{\pi}\arccos\left(
\frac{u^\mathsf{T}v}{\lVert u\rVert\lVert v\rVert}\right).
$$

Projection removes the component along the shared bond. Normalization removes the substituent lengths. Clipping the cosine absorbs floating-point overshoot near 0° and 180°. A vanishing projection would leave the angle undefined, so we reject such a geometry.

A planar cis pair gives 0°, a planar trans pair gives 180°. Subtract the trans values from 180° before averaging, keeping the initial atom assignments throughout.

$$
\phi=\frac{d_{1,11}+d_{4,12}+(180^\circ-d_{1,12})+(180^\circ-d_{4,11})}{4}.
$$

This coordinate follows labeled atoms through the rotation. A half-turn puts the hydrogens on exchanged sides and can give 180° even for a planar geometry. Reassigning cis pairs at every frame would instead fold the coordinate. The distinction matters when transferring the label to molecules that can execute full rotations. Distortion of the ring and pyramidalization also affect these four angles.

```python
def angles(R):
    def unit(x):
        size=np.linalg.norm(x,axis=-1,keepdims=True)
        if np.any(size<1e-8):
            raise ValueError("Undefined axis or dihedral")
        return x/size
    e=unit(R[...,5,:]-R[...,4,:])
    def transverse(a,b):
        v=R[...,a,:]-R[...,b,:]
        return unit(v-e*(v*e).sum(axis=-1,keepdims=True))
    left=[transverse(a,4) for a in (0,3)]
    right=[transverse(b,5) for b in (10,11)]
    def pair(i,j):
        c=(left[i]*right[j]).sum(axis=-1)
        return np.rad2deg(np.arccos(np.clip(c,-1,1)))
    return np.stack([pair(0,0),pair(1,1),180-pair(0,1),180-pair(1,0)],axis=-1)

def twist(R):
    return angles(R).mean(axis=-1)

initial=angles(prefix[:,0])
assert (initial<90).all(), "Check the initial cis and trans assignments"
Q=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
np.testing.assert_allclose(twist(prefix[:2]@Q+3),twist(prefix[:2]),atol=1e-7)
print("Largest initial deviation of each pair (degrees)",initial.max(axis=0).round(2))
```

```text
Largest initial deviation of each pair (degrees) [28.19 28.88 26.95 29.02]
```

## 3 · Describe a trajectory prefix without leaking its future

A large angle at 10 fs could be increasing or decreasing. Measure a finite change over the preceding 2 fs to distinguish these two cases. Include both the twist and the exocyclic bond length $r$, the two coordinates used in the paper's structural analysis. The six inputs are the initial values, final values and backward secants for these two coordinates.

$$
s_q(10)=\frac{q(10)-q(8)}{2\ \mathrm{fs}}
=\frac{1}{2\ \mathrm{fs}}\int_{8}^{10}\dot q(t)\mathrm{d}t.
$$

A secant averages the motion over an interval. A centered time derivative at 10 fs would require a frame after the forecast cutoff. Even a single such frame would make the predictor unavailable at the claimed time. Energies, hop records, terminal time and trajectory ID are absent from the inputs.

```python
def features(R):
    assert R.shape[1:]==(101,12,3)
    q=twist(R)
    r=np.linalg.norm(R[...,5,:]-R[...,4,:],axis=-1)
    def history(x):
        return x[:,0],x[:,-1],(x[:,-1]-x[:,80])/2
    return np.column_stack([*history(q),*history(r)])

names=["phi0_deg","phi10_deg","s_phi_deg_fs","r0_A","r10_A","s_r_A_fs"]
X=features(prefix)
assert np.isfinite(X).all()
late=twist(future)
peak=late.max(axis=1)
y=(peak>=30).astype(int)
assert 0<y[train].mean()<1
print("Training positives and total",y[train].sum(),train.sum())
print(pd.DataFrame(X[train],columns=names).describe().loc[["mean","std","min","max"]].round(4).to_string())
```

```text
Training positives and total 23 120
      phi0_deg  phi10_deg  s_phi_deg_fs    r0_A   r10_A  s_r_A_fs
mean    7.9492    14.0386        0.8712  1.3531  1.5945    0.0117
std     3.7289     7.2755        0.8315  0.0360  0.0492    0.0113
min     1.8791     2.5850       -1.0088  1.2641  1.4651   -0.0101
max    19.7918    39.2173        3.5274  1.4405  1.7283    0.0389
```

Of the 120 training conditions, 23 are positive. Always predicting the majority class would be correct for 97 of them and would miss every trajectory of interest. A useful uncertainty estimate needs a tougher comparison. We also have just 23 positive examples for six slopes. Keep the number of adjustable choices small and shrink the slopes.

The stored split assigns each trajectory to one partition. The 200 initial geometries are distinct. We treat these trajectories as independent draws for the present comparison. If several random hopping seeds shared a starting nuclear phase point, all siblings would need the **same split**. If initial conditions came from one correlated MD run, separate contiguous blocks or independent parent runs before extracting examples. Neither an ID nor a unique geometry proves statistical independence.

## 4 · What a constant forecast already knows

Write the event probability as $p$. Conditional on the inputs, model a binary label by $P(Y=y)=p^y(1-p)^{1-y}$. For $m$ events in $n$ independent training rows the constant model has negative log likelihood

$$
L(p)=-m\log p-(n-m)\log(1-p),\qquad
L'(p)=-\frac{m}{p}+\frac{n-m}{1-p}.
$$

Setting the derivative to zero gives $p=m/n$. The second derivative is positive for $0\lt p\lt 1$. This empirical prevalence gives every unseen trajectory the same probability. Using the test fraction would give the baseline advance knowledge of the very labels it must predict. With all-zero training labels the estimate would hit a boundary and assign infinite loss to any later positive. Such a dataset would require more positive examples or an explicit prior.

Now allow the log odds to depend on standardized columns. Estimate training means and root mean squared deviations with denominator $n$. A degree, an Å and an Å per fs then receive comparable regularization for typical fluctuations. The model remains linear in these transformed inputs.

$$
z_{ij}=\frac{x_{ij}-\mu_j}{s_j},\qquad
\eta_i=\beta_0+\sum_j z_{ij}\beta_j=\log\frac{p_i}{1-p_i},\qquad
p_i=\frac{1}{1+\exp(-\eta_i)}.
$$

Exponentiating the log odds and solving for $p_i$ gives the sigmoid on the right. An increase of one training standard deviation in column $j$ multiplies the odds by $\exp(\beta_j)$ if all other columns remain fixed. Correlated bond lengths and velocities can make that hypothetical displacement physically implausible.

```python
prevalence=y[train].mean()
constant=np.full(len(y),prevalence)
center=X[train].mean(axis=0)
scale=X[train].std(axis=0,ddof=0)
assert (scale>0).all()
Z=np.column_stack([np.ones(len(X)),(X-center)/scale])
A,b=Z[train],y[train]
D=np.diag([0.]+[1.]*len(names))
start=np.zeros(A.shape[1])
start[0]=np.log(prevalence/(1-prevalence))

def sigmoid(u):
    return np.exp(-np.logaddexp(0.,-u))

np.testing.assert_allclose(sigmoid(Z@start),constant)
print("Constant probability",round(prevalence,4),"and log odds",round(start[0],4))
```

```text
Constant probability 0.1917 and log odds -1.4392
```

## 5 · Build the optimizer from the likelihood

Substituting the sigmoid into the negative log likelihood for one observation gives

$$
\ell_i=-y_i\log p_i-(1-y_i)\log(1-p_i)
=\log(1+\exp\eta_i)-y_i\eta_i.
$$

Use `np.logaddexp` to avoid exponentiating an arbitrarily large positive number. With an intercept in the first column of $Z$, define $D$ diagonal with entries $0,1,\ldots,1$. The intercept is free to track prevalence. Penalizing it would pull the baseline toward one half, a poor reference for this event. Use a **sum** of training losses.

$$
J(\beta)=\sum_{i\in\mathrm{train}}\ell_i+
\frac{\lambda}{2}\beta^\mathsf{T}D\beta.
$$

Differentiating the log term gives the sigmoid. Its derivative is $p_i(1-p_i)$. Each logit is linear in $\beta$, so the chain rule contributes one copy of the design row to the gradient and an outer product to the Hessian. For training matrix $A$ and training label vector $b$,

$$
g=A^\mathsf{T}(p-b)+\lambda D\beta,\qquad
H=A^\mathsf{T}WA+\lambda D,\qquad
W_{ii}=p_i(1-p_i).
$$

$W$ is diagonal. For any direction $v$, the data curvature is a weighted sum of squared entries of $Av$. With finite logits, positive penalty and both classes present, the slopes have positive penalty curvature and the intercept has positive data curvature. The solution is unique. Highly confident predictions give small weights, so Newton steps can still become large in finite precision.

Expand $J(\beta+d)$ to second order. The model change is $g^\mathsf{T}d+d^\mathsf{T}Hd/2$. Setting its derivative with respect to $d$ to zero gives $Hd=-g$. Solve that linear system and halve the step until it gives sufficient decrease in the actual objective. Computing `W @ A` by row multiplication avoids allocating a square matrix of sample weights.

```python
def objective(beta,penalty):
    eta=A@beta
    p=sigmoid(eta)
    value=(np.logaddexp(0.,eta)-b*eta).sum()+0.5*penalty*(beta@D@beta)
    gradient=A.T@(p-b)+penalty*(D@beta)
    curvature=A.T@((p*(1-p))[:,None]*A)+penalty*D
    return value,gradient,curvature

def solve(penalty):
    beta=start.copy()
    for iteration in range(60):
        value,g,H=objective(beta,penalty)
        if np.linalg.norm(g,ord=np.inf)<1e-7:
            return beta
        d=np.linalg.solve(H,-g)
        assert g@d<0
        rate=1.
        while objective(beta+rate*d,penalty)[0]>value+1e-4*rate*(g@d):
            rate*=0.5
            if rate<1e-12:
                raise RuntimeError("Step search stalled")
        beta+=rate*d
    raise RuntimeError("Unconverged coefficient vector")

# Check both derivatives away from the intercept-only starting point.
trial=start+np.linspace(-.2,.3,len(start))
v=np.linspace(1.,-.3,len(start))
eps=1e-5
_,g,H=objective(trial,2.)
plus=objective(trial+eps*v,2.)
minus=objective(trial-eps*v,2.)
np.testing.assert_allclose((plus[0]-minus[0])/(2*eps),g@v,atol=1e-7)
np.testing.assert_allclose((plus[1]-minus[1])/(2*eps),H@v,atol=1e-7)
print("Gradient and Hessian passed central directional differences.")
```

```text
Gradient and Hessian passed central directional differences.
```

## 6 · Lock the penalty on validation trajectories

Choose the penalty with the lowest mean validation log loss from a short grid. No test outcomes enter the choice. To preserve the same minimizer when switching from a sum of losses to a mean, divide the entire objective by the number of training cases. That gives $\lambda/n$ as the penalty coefficient. We retain the original training fit and its scaling after selection. Refitting on training plus validation would define a different prediction rule.

An independent implementation check uses the same design, an unpenalized intercept and inverse regularization strength $C=1/\lambda$. The unpenalized intercept also implies that the sum of fitted probabilities on training data equals the observed event count. This is one consequence of setting the first component of the gradient to zero. It says nothing about reliability on new trajectories.

```python
from sklearn.linear_model import LogisticRegression

def surprise(y,p):
    assert np.all((p>0)&(p<1))
    return -np.where(y==1,np.log(p),np.log1p(-p))

penalties=[0.1,1.,10.,100.]
fits={lam:solve(lam) for lam in penalties}
search=pd.DataFrame([dict(penalty=lam,
             validation_loss=surprise(y[valid],sigmoid(Z[valid]@beta)).mean())
             for lam,beta in fits.items()])
winner=search.validation_loss.idxmin()
search["selected"]=search.index==winner
lam=search.loc[winner,"penalty"]
beta=fits[lam]
logistic=sigmoid(Z@beta)
np.testing.assert_allclose(logistic[train].sum(),b.sum(),atol=1e-6)
ref=LogisticRegression(C=1/lam,tol=1e-10,max_iter=500).fit(A[:,1:],b)
np.testing.assert_allclose(logistic,ref.predict_proba(Z[:,1:])[:,1],atol=1e-6)
print(search.round(5).to_string(index=False))
print(pd.DataFrame({"feature":names,"slope":beta[1:],"odds_factor":np.exp(beta[1:])})
      .round(3).to_string(index=False))
```

```text
 penalty  validation_loss  selected
     0.1          0.38537     False
     1.0          0.38124     False
    10.0          0.38032      True
   100.0          0.40908     False
     feature  slope  odds_factor
    phi0_deg  0.250        1.284
   phi10_deg  0.427        1.532
s_phi_deg_fs  0.430        1.537
        r0_A -0.101        0.904
       r10_A  0.109        1.115
    s_r_A_fs  0.166        1.180
```

## 7 · Separate probability quality from ranking

For an event of true probability $q$, the expected squared error at forecast $p$ is

$$
q(1-p)^2+(1-q)p^2=q(1-q)+(p-q)^2.
$$

Only the second term depends on the prediction. It is smallest at $p=q$. Averaging squared errors gives the **Brier score**. Mean log loss also rewards honest probabilities and punishes a confident miss especially strongly. Smaller values are better for both.

When only a few runs can continue, the order also matters. At a probability cutoff, precision is the observed fraction of selected trajectories that are positive. Recall is the fraction of all observed positives selected. Lower the cutoff one distinct score at a time, adding ties together. The stepwise area under this precision–recall curve is **average precision**.

$$
\mathrm{AP}=\sum_k (R_k-R_{k-1})P_k,\qquad
R_0=0,\qquad P_k=\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FP}_k},\qquad
R_k=\frac{\mathrm{TP}_k}{\sum_i y_i}.
$$

A constant forecast has only one step, so its AP is the observed prevalence **in the evaluated partition**, even though the probability assigned came from training. Higher AP is better. A strictly increasing transformation of predicted probabilities preserves AP while potentially ruining calibration.

```python
def pr_curve(y,p):
    if y.sum()==0:
        raise ValueError("Recall is undefined without events")
    order=np.argsort(-p,kind="stable")
    last=np.r_[p[order][1:]!=p[order][:-1],True]
    hits=np.cumsum(y[order])[last]
    taken=np.arange(1,len(y)+1)[last]
    return hits/y.sum(),hits/taken

def score(y,p):
    recall,precision=pr_curve(y,p)
    return dict(n=len(y),events=y.sum(),log_loss=surprise(y,p).mean(),
                brier=np.mean((p-y)**2),
                average_precision=np.diff(np.r_[0.,recall])@precision)

scores=pd.DataFrame([dict(split=split,model=model,**score(y[m],p[m]))
       for split,m in [("validation",valid),("test",test)]
       for model,p in [("constant",constant),("logistic",logistic)]])
print(scores.round(4).to_string(index=False))
forecasts=meta.assign(peak_deg=peak,observed=y,constant=constant,logistic=logistic)
forecasts[names]=X
forecasts.to_csv(out/"C05-forecasts.csv")
scores.to_csv(out/"C05-scores.csv",index=False)
search.to_csv(out/"C05-penalties.csv",index=False)
```

```text
     split    model  n  events  log_loss  brier  average_precision
validation constant 40       6    0.4287 0.1292             0.1500
validation logistic 40       6    0.3803 0.1131             0.4685
      test constant 40      11    0.6086 0.2063             0.2750
      test logistic 40      11    0.5731 0.1968             0.4283
```

## 8 · How precise is the apparent advantage?

The validation losses for penalties 1 and 10 differ by less than 0.001. We keep the stated winner, 10, without attributing physical meaning to its precise value. The 40 test cases contain **11 positives**, compared with six on validation. Changing prevalence alone can change average precision.

On test trajectories, the logistic forecast lowers mean log loss from 0.6086 to 0.5731 and raises AP from 0.275 to 0.428. Does the ranking locate the most promising few runs? Thresholding at 0.5 selects three runs. Only one of them is positive. That recovers just one of eleven visits. The first few ranks and the overall AP answer different questions.

To check probability reliability, bin the forecasts and compare the mean probability in each occupied bin with the fraction observed. Calibration would require $\mathrm{E}[Y\mid p]=p$. Averaging across a bin then gives the diagonal relationship in expectation. Coarse bins can conceal structure, and a small sample can make a calibrated model look erratic. The plotted counts matter.

```python
from sklearn.metrics import average_precision_score
yt,pt=y[test],logistic[test]
recall,precision=pr_curve(yt,pt)
np.testing.assert_allclose(average_precision_score(yt,pt),score(yt,pt)["average_precision"])
edges=np.array([0.,.1,.2,.3,.5,1.])
groups=np.digitize(pt,edges[1:-1],right=True)

fig,axes=plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained")
ax=axes[0]
ax.plot([0,1],[0,1],ls="--",color=ink,lw=1)
for i in range(len(edges)-1):
    m=groups==i
    if not m.any():
        continue
    x0,y0=pt[m].mean(),yt[m].mean()
    ax.scatter(x0,y0,s=m.sum()*11,color=teal)
    ax.annotate(f"{yt[m].sum()}/{m.sum()}",(x0,y0),xytext=(9,2),
                textcoords="offset points",fontsize=9)
ax.set(title="Calibration   ·   events / cases",xlabel="Mean predicted probability",
       ylabel="Observed event fraction",xlim=(-.04,1.03),ylim=(-.06,1.03))
ax=axes[1]
ax.step(np.r_[0,recall],np.r_[1,precision],where="pre",color=teal,lw=2,label="Logistic")
ax.axhline(yt.mean(),ls="--",color=ink,label="Constant")
chosen=pt>=.5
assert chosen.any()
ax.scatter(yt[chosen].sum()/yt.sum(),yt[chosen].mean(),s=55,color=orange,zorder=3,
           label="Cutoff 0.50")
ax.set(title="Selecting trajectories",xlabel="Recall",ylabel="Precision",
       xlim=(-.04,1.03),ylim=(-.04,1.03))
ax.legend(frameon=False,loc="upper right")
plt.show()
```

![C05-forecast · result 1](figures/C05-forecast-1.png)

For example, among 11 cases with predictions above 0.10 and at most 0.20, **five** twisted. That bin's mean prediction was 0.148. Three cases exceed a predicted probability of 0.50, with one positive. This is weak support for assigning absolute probabilities to individual starting conditions. Changing calibration or decision thresholds in response to these test observations would require a fresh independent evaluation.

Uncertainty in the **difference** between models can be smaller than the uncertainty in two separate scores because both methods face the same difficult cases. Form one difference per trajectory and resample those rows together, with replacement.

$$
d_i=\ell(y_i,p_i)-\ell(y_i,p_{\mathrm{constant}}),\qquad
\Delta^{(b)}=\frac{1}{n}\sum_{j=1}^n d_{I_j^{(b)}}.
$$

Here each sampled index is uniform on the test trajectories. The percentile interval estimates sampling variability conditional on these fitted models and independence of the test units. It misses variation from different training samples, splitting and hyperparameter choice. Resampling 101 correlated frames per label would give a misleading impression of precision.

```python
differences=surprise(yt,pt)-surprise(yt,constant[test])
rng=np.random.default_rng(707)
boot=rng.choice(differences,size=(5000,len(differences)),replace=True).mean(axis=1)
low,high=np.quantile(boot,[.025,.975])
print(f"Change in mean log loss {differences.mean():+.4f}   95% paired interval [{low:+.4f}, {high:+.4f}]")
print(f"Cases with p ≥ 0.50  {chosen.sum()}   events among them  {yt[chosen].sum()}   total events  {yt.sum()}")
```

```text
Change in mean log loss -0.0355   95% paired interval [-0.1418, +0.0663]
Cases with p ≥ 0.50  3   events among them  1   total events  11
```

The interval spans zero. Even the sign of the improvement is uncertain with 40 test cases. If the goal is a transferable ranking, a useful next test would freeze this representation and fit, then evaluate newly sampled initial conditions or a different hopping protocol. If two protocols share phase points, exclude every training sibling before calling the comparison independent.

## 9 · Inspect a wrong call in the molecular frame

Select a test trajectory and move the step slider. The left panel follows the full motion through 50 fs. Only the green window supplied features. The orange window supplied the label. The right panel looks along the exocyclic bond, with the projected direction to C1 held horizontal. The two central carbons coincide in this projection. Relative angles retain exactly the information used by the torsion code.

To construct that view, normalize the projection toward C1 to obtain $a$. Define $b=e\times a$. Since $e$ and $a$ are perpendicular unit vectors, $b$ completes an orthonormal frame. For each position relative to C4, its dot products with $a$ and $b$ give the plotted coordinates in Å. Recomputing the frame at each time removes overall translation and rotation. Changes in projected length can reflect either stretching or tilt.

The displayed future is available only for retrospective diagnosis. The forecast uses a fixed cutoff at 10 fs, even as the slider passes through the outcome.

```python
def inspect_forecast(traj=72,step=100):
    i=meta.index.get_loc(traj)
    assert test[i]
    rows=np.flatnonzero(df.traj.eq(traj)&df.step.le(500))
    np.testing.assert_array_equal(df.step.to_numpy()[rows],np.arange(501))
    R=xyz[rows]
    t=df.time_fs.to_numpy()[rows]
    phi=twist(R)
    np.testing.assert_allclose(phi[400:].max(),peak[i])
    fig,(ax,side)=plt.subplots(1,2,figsize=(10.2,3.85),layout="constrained",
                               gridspec_kw={"width_ratios":[1.75,1]})
    ax.axvspan(0,10,color=teal,alpha=.13,label="Observed")
    ax.axvspan(40,50,color=orange,alpha=.13,label="Scored")
    ax.axhline(30,color=orange,ls="--",lw=1)
    ax.axvline(t[step],color=ink,ls=":",lw=1)
    ax.plot(t,phi,color=ink,lw=1.6)
    ax.scatter(t[step],phi[step],color=teal,s=48,zorder=5)
    ax.set(xlim=(-.5,50.5),ylim=(-2,max(55,phi.max()+12)),xlabel="Time (fs)",
           ylabel="Mean twist (degrees)",
           title=f"TRAJ{traj}    p = {logistic[i]:.3f}    late maximum = {peak[i]:.1f}°")
    ax.legend(frameon=False,loc="upper left",ncol=2,fontsize=9)

    r=R[step]-R[step,4]
    e=r[5]/np.linalg.norm(r[5])
    a=r[0]-(r[0]@e)*e
    a/=np.linalg.norm(a)
    u,v=r@a,r@np.cross(e,a)
    for k in [0,3,10,11]:
        color=ink if k<6 else orange
        side.plot([0,u[k]],[0,v[k]],color=color,lw=2)
        side.scatter(u[k],v[k],s=72 if k<6 else 36,color=color)
        label_distance=1.72 if k<6 else .61
        radius=np.hypot(u[k],v[k])
        side.text(u[k]*label_distance/radius,v[k]*label_distance/radius,("C" if k<6 else "H")+str(k+1),
                  ha="center",va="center",fontsize=9,color=color,
                  bbox=dict(boxstyle="round,pad=0.12",facecolor="white",edgecolor="none"))
    side.scatter(0,0,s=95,color=teal,zorder=4)
    side.set(xlim=(-2.1,2.1),ylim=(-2.1,2.1),aspect="equal",xlabel="Projection along a (Å)",
             ylabel="Projection along b (Å)",title=f"{t[step]:.1f} fs    twist = {phi[step]:.1f}°")
    plt.show()

inspect_forecast()
```

![C05-forecast · result 2](figures/C05-forecast-2.png)

```python
forecast_view=widgets.interactive(inspect_forecast,
    traj=widgets.Dropdown(options=ids[test].tolist(),value=72,description="Trajectory"),
    step=widgets.IntSlider(min=0,max=500,value=100,step=1,description="Step",
                           continuous_update=False))
display(forecast_view)
```

The largest forecast belongs to **TRAJ72**. Its twist is already 23.35° at the observation cutoff, but its 40–50 fs maximum is only 16.21°. Compare **TRAJ67**, assigned 0.147 despite reaching 77.66°. These examples expose the cost of representing 36 Cartesian coordinates and their history with six scalars. They cannot identify which omitted force, velocity or stochastic surface switch caused the difference. Demonstrating a causal role would require controlled restarts.

## 10 · What can be transferred to a new dynamics project?

The forecast estimates a structural event conditional on six prefix summaries. It cannot replace a nonadiabatic propagator. For a new molecule, define an observable with a verified atom mapping, choose the time at which a computational decision must be made, then separate initial conditions before estimating any feature transform. If a new potential produces different branching or terminates more often near small gaps, check that label availability is comparable across protocols.

Selective continuation changes the sampled ensemble. Keeping only the highest probabilities might find examples of a desired motion while biasing an estimate of its frequency. For an unbiased frequency study, retain random coverage. For example, choose a known continuation probability $\pi_i$ strictly above zero for each prefix. Let $C_i$ be the resulting Bernoulli inclusion flag, drawn independently of the unobserved future conditional on the prefix. Then

$$
\widehat{f}=\frac{1}{N}\sum_{i=1}^N\frac{C_iY_i}{\pi_i},\qquad
\mathrm{E}\left[\frac{C_iY_i}{\pi_i}\mid X_i,Y_i\right]=Y_i.
$$

This follows immediately from the conditional mean of $C_i$ being $\pi_i$. Evaluate a term only when its trajectory was continued. A deterministic filter violates positive inclusion for excluded runs, and tiny inclusion probabilities create unstable weights. This design argument also assumes a successful outcome measurement whenever selected. It cannot repair unknown censoring due to failed electronic structure calculations.

### Sources and implementation checks

- [Toldo, do Casal, Pinheiro and Barbatti, Fulvene DC-FSSH](https://doi.org/10.6084/m9.figshare.14446998.v1) provide the Newton-X trajectories. The [associated article](https://ore.eu/article/view/49) defines the four-dihedral coordinate and 30° boundary in its fulvene section.
- [Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, chapter 4](https://doi.org/10.1007/978-0-387-84858-7) develop logistic regression and iterative reweighting. The [scikit-learn implementation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) provides an independent optimizer check.
- [Gneiting and Raftery on proper scoring rules](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) explain the incentive for honest probability estimates. [Saito and Rehmsmeier](https://doi.org/10.1371/journal.pone.0118432) discuss precision–recall analysis for imbalanced labels.
- [Horvitz and Thompson](https://doi.org/10.1080/01621459.1952.10483446) give the inclusion-probability principle used in the final sampling argument.

[Previous · Hopping dynamics](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.md) · [Return to the project](https://github.com/Dilawars9/molecular-machine-learning)
