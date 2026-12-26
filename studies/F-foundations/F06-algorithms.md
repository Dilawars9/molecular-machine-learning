# F06 · Four ways to learn the same molecular response

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

Take one optimized molecule and estimate the ease with which an electric field distorts its electronic cloud. One model will add contributions from nine measurements. A second will place it in a region of chemical space and average over that region. A third will measure its distance to learned centers. A fourth will learn its own nonlinear combinations of the nine inputs.

Holding the observations fixed makes the models' assumptions visible. We will derive and implement each rule, then watch their apparent advantages change when a familiar collection of molecules gives way to an excluded functional group.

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

## 1 · Fix the evidence before changing the learner

The target is isotropic static electronic polarizability in bohr³ from [the QM9 calculations](https://doi.org/10.1038/sdata.2014.22). To first order in a weak electric field $\mathcal F$ at fixed nuclei,

$$
\mu_i(\mathcal F)=\mu_i(0)+\sum_j\alpha_{ij}\mathcal F_j+O(\Vert\mathcal F\Vert^2),
\qquad y=\frac{\mathrm{Tr}(\alpha)}{3}.
$$

Under rotation the response tensor becomes $Q\alpha Q^T$. Moving the first matrix to the end under the trace leaves $\mathrm{Tr}(\alpha Q^T Q)=\mathrm{Tr}(\alpha)$. We can therefore use a rotation-invariant input for this particular scalar. Recovering the off-diagonal tensor elements would require more information.

Polarizability generally grows with molecular size in a related series. Five counts for H, C, N, O and F provide a starting point. Append four of F05's Gaussian distance sums over heavy-atom pairs. Pool all heavy elements together so we can see what even a coarse shape measurement adds to the learner's input. The centers are 1.4, 2.4, 3.4 and 4.4 Å, the width is 0.35 Å. Each pair enters once. Hydrogen positions contribute nothing to these four channels.

The [fixed split](https://github.com/Dilawars9/molecular-machine-learning/blob/main/data/README.md) leaves 3,050 non-nitriles for training and 653 for validation. We will select one setting per family by validation mean absolute error. Two disjoint test panels measure transfer to further non-nitriles and to all withheld nitriles. The original record selection and earlier notebook analyses make these comparisons exploratory.

Use training means and standard deviations to standardize every input $z_j=(x_j-\bar x_j)/s_j$. The training matrix `A` contains just those standardized rows used to fit. Scale the response as well. A standardized forecast $p$ returns to physical units as $\bar y+s_y p$. This keeps gradient magnitudes manageable for the network.

```python
from threadpoolctl import threadpool_limits
y = geo["alpha"]
train,valid,random,family = [qm.split.eq(s).to_numpy() for s in
                             ("train","validation","random","family")]
assert (np.stack([train,valid,random,family]).sum(0)==1).all()
assert np.array_equal(family,qm.nitrile.to_numpy(bool))
assert qm.identity.nunique()==len(qm)
def describe(i):
    l,r = geo["start"][i:i+2]
    z = geo["Z"][l:r]
    R = geo["R"][l:r][z>1]
    counts = np.array([(z==k).sum() for k in [1,6,7,8,9]])
    a,b = np.triu_indices(len(R),1)
    d = np.linalg.norm(R[a]-R[b],axis=1)
    radial = np.exp(-.5*((d[:,None]-[1.4,2.4,3.4,4.4])/.35)**2).sum(0)
    return np.r_[counts,radial]

X = np.stack([describe(i) for i in range(len(qm))])
sd = X[train].std(0)
assert (sd>0).all()
Z = (X-X[train].mean(0))/sd
A = Z[train]
mean,scale = y[train].mean(),y[train].std()
b = (y[train]-mean)/scale
print("Train, validation, random, nitrile",*[int(mask.sum()) for mask in [train,valid,random,family]])
print("Training mean and SD (bohr³)",round(mean,3),round(scale,3))
print("First raw row",X[0].round(3))
```

```text
Train, validation, random, nitrile 3050 653 654 643
Training mean and SD (bohr³) 75.525 8.415
First raw row [10.     7.     2.     0.     0.     7.389 11.133 11.282  2.558]
```

## 2 · A global additive response

The simplest constant under squared loss is the training mean. Differentiating $\sum_i(y_i-c)^2$ with respect to $c$ and setting the derivative to zero gives $c=\bar y$. This will be the common reference. The median would instead minimize absolute training error.

Let $B$ be the matrix of input features and $G$ its training rows after subtracting the training column means. Centering lets the intercept absorb the offset without shrinking it. For the centered standardized target vector $b$ the [ridge objective](https://doi.org/10.1080/00401706.1970.10488634) is

$$
J(w)=\Vert Gw-b\Vert^2+\lambda\Vert w\Vert^2,
\qquad
\nabla J=2G^T(Gw-b)+2\lambda w.
$$

Rearranging the stationarity equation gives $(G^T G+\lambda I)w=G^Tb$. For a positive penalty, the quadratic form along any nonzero direction $v$ is $\Vert Gv\Vert^2+\lambda\Vert v\Vert^2$, strictly positive. A linear solve yields the unique optimum even for correlated features. We keep a reusable solver since a different choice of $B$ will shortly give a nonlinear predictor.

A linear response in feature space can still be strongly nonlinear in a bond length because the radial features already vary nonlinearly. The model imposes one global slope per channel. It has no separate parameter for the interaction of a particular nitrogen with a carbon at a particular distance.

```python
trials = {}
def add(model,setting,standard):
    prediction = mean+scale*standard
    assert prediction.shape==y.shape and np.isfinite(prediction).all()
    trials[model,setting] = prediction

def ridge(B,penalty):
    M = B[train].mean(0)
    G = B[train]-M
    beta = np.linalg.solve(G.T@G+penalty*np.eye(B.shape[1]),G.T@b)
    return (B-M)@beta

for penalty in [.1,10.,100.]:
    add("ridge",penalty,ridge(Z,penalty))

from sklearn.linear_model import Ridge
check = Ridge(alpha=10.).fit(A,b)
np.testing.assert_allclose(mean+scale*check.predict(Z),trials["ridge",10.],atol=1e-9)
print("Ridge slopes for standardized inputs (bohr³)",(scale*check.coef_).round(2))
```

```text
Ridge slopes for standardized inputs (bohr³) [ 1.9  15.07 10.13  5.14  0.95 -2.11 -0.63 -0.44  0.27]
```

The printed coefficients refer to a one-standard-deviation change at fixed values of all remaining descriptors. The fitted carbon coefficient is large, yet adding carbon while holding every pair sum fixed may be chemically impossible. Interpreting a partial slope as a free atom's polarizability would go beyond the calculation.

## 3 · An adaptive local average

A regression tree divides the input space by successively testing a single coordinate against a threshold. In a leaf containing $n$ targets with sum $S$ the prediction is their mean. Expand the residual sum of squares about that mean.

$$
\mathrm{SSE}=\sum_i(b_i-S/n)^2=\sum_i b_i^2-S^2/n.
$$

Subtract the two child errors from the parent error. The sums of squares cancel because the children partition the parent.

$$
\Delta=\frac{S_L^2}{n_L}+\frac{S_R^2}{n_R}-\frac{S^2}{n}
=\frac{n_L n_R}{n}(\bar b_L-\bar b_R)^2.
$$

We can now examine a full column with one sort and a cumulative sum. Split only between different feature values. Use the largest observed value of the lower group as the cutoff and put equality on the left. A midpoint would give the same training partition but could send a new sample down a different branch. Repeat within each child with at least 16 observations per resulting leaf. The depth limits the number of successive decisions. This greedy [tree construction](https://scikit-learn.org/stable/modules/tree.html) cannot guarantee the globally best tree of a given depth.

```python
def fit_tree(x,t,depth,minimum=16):
    n = len(t)
    if depth==0 or n<2*minimum:
        return t.mean()
    best = 0.
    split = None
    for j in range(x.shape[1]):
        idx = np.argsort(x[:,j],kind="stable")
        ordered = x[idx,j]
        left_n = np.arange(minimum,n-minimum+1)
        left_n = left_n[ordered[left_n-1]<ordered[left_n]]
        if not len(left_n):
            continue
        sums = np.cumsum(t[idx])
        u = sums[left_n-1]
        v = sums[-1]-u
        gain = u**2/left_n + v**2/(n-left_n) - sums[-1]**2/n
        k = gain.argmax()
        if gain[k]>best:
            best = gain[k]
            split = j,ordered[left_n[k]-1]
    if split is None:
        return t.mean()
    j,cut = split
    mask = x[:,j]<=cut
    return (j,cut,fit_tree(x[mask],t[mask],depth-1,minimum),
            fit_tree(x[~mask],t[~mask],depth-1,minimum))

def predict_tree(root,x):
    while isinstance(root,tuple):
        j,cut,lower,upper = root
        root = lower if x[j]<=cut else upper
    return root

for depth in [3,6,10]:
    root_node = fit_tree(A,b,depth)
    add("tree",depth,np.array([predict_tree(root_node,z) for z in Z]))
j,cut,*_ = root_node
print("Root split, zero-based feature and raw threshold",j,round(cut*sd[j]+X[train,j].mean(),3))
```

```text
Root split, zero-based feature and raw threshold 1 6.0
```

The first split uses the carbon count, separating counts up to six from the rest. Descendant splits can make a different rule for nitrogen in each branch. Every forecast remains an average of observed training targets and hence lies within their range. Moving a geometry infinitesimally across a split can nevertheless trigger a finite jump. This matters for a prospective force calculation even if the property errors are small.

## 4 · Let the unlabeled molecules define a basis

Before looking at the targets we can learn a map of the inputs. A unit direction $v$ gives projected training coordinates $Av$. Their variance is proportional to $v^TA^TAv$. Introducing a multiplier for unit length and differentiating yields $A^TAv=\lambda v$. For a singular value decomposition $A=U S V^T$, the columns of $V$ are the eigenvectors and the squared singular values are the eigenvalues. Retaining the first two directions gives a [principal component](https://doi.org/10.1038/s43586-022-00184-w) plot. High variance in molecular size can dominate a direction even when a low-variance structural detail is crucial for response.

Use a second unsupervised method to construct the predictor's basis. In [k-means](https://doi.org/10.1109/TIT.1982.1056489), assign each standardized training molecule to its nearest center. Differentiating each group's squared distance sum with respect to its center makes the best center its arithmetic mean. Alternate until the centers stop moving.

$$
\min_{c_1,\ldots,c_K}\sum_i\min_j \Vert z_i-c_j\Vert^2.
$$

These centers live in all nine dimensions. They can have fractional atom counts. They are coordinates for interpolation and need not correspond to synthesizable molecules.

For a new molecule form the responses of 48 Gaussian functions to its distances from these centers. A [radial basis network](https://www.complex-systems.com/abstracts/v02_i03_a05/) with a linear readout has the form

$$
H_{ij}=\exp\left(-\frac{\Vert z_i-c_j\Vert^2}{2\ell^2}\right),
\qquad
p(z_i)=a+\sum_j H_{ij}w_j.
$$

There are two Gaussian widths in this chapter. The first acts on **atom pairs** in Å. The second acts on **whole molecules** in standardized feature space. Very narrow functions respond to few molecules. With very broad functions most columns approach a constant and become nearly redundant. We will vary the second width while holding the atoms-to-features map fixed.

Because the model is linear in $H$, its implicit similarity kernel is $k(z,z')=h(z)^Th(z')$, where $h(z)$ collects the 48 responses before centering. For any vector $u$, the training Gram matrix gives $u^TH H^T u=\Vert H^Tu\Vert^2\ge 0$. This finite kernel differs from directly using Gaussian similarities between all pairs of training molecules as the Gram matrix. B02 develops that alternative. Here we only need to solve a 48-dimensional system.

```python
_,singular,Vt = np.linalg.svd(A,full_matrices=False)
plane = Z@Vt[:2].T
print("Training variance in 2D",round((singular[:2]**2).sum()/(singular**2).sum(),3))
def sqdist(x,c):
    return np.maximum((x*x).sum(1)[:,None]+(c*c).sum(1)-2*x@c.T,0.)

def centers(x,K=48):
    c = x[np.random.default_rng(21).choice(len(x),K,replace=False)].copy()
    for it in range(100):
        labels = sqdist(x,c).argmin(1)
        if len(np.unique(labels))!=K:
            raise ValueError("An empty cluster needs reinitialization")
        updated = np.stack([x[labels==j].mean(0) for j in range(K)])
        if np.allclose(updated,c,atol=1e-10,rtol=0):
            return c
        c = updated
    raise ValueError("Unconverged clustering")

with threadpool_limits(limits=1):
    C = centers(A)
    D2 = sqdist(Z,C)
    for width in [.75,1.5,3.]:
        H = np.exp(-D2/(2*width**2))
        add("radial",width,ridge(H,.1))
print("Closest center, median distance",np.round(
    [np.median(np.sqrt(D2[mask].min(1))) for mask in [train,random,family]],3))
```

```text
Training variance in 2D 0.47
Closest center, median distance [1.292 1.349 1.555]
```

## 5 · Learn hidden features from errors

Now let the response labels influence the internal features. For a batch of $n$ standardized molecules, stack 16 nonlinear responses in a hidden matrix $H$. A matrix $W$ of shape $9\times16$ mixes input channels, $h$ contains hidden offsets, $v$ reads out a scalar and $a$ shifts it. The vector $\mathbf 1$ broadcasts each offset across the batch.

$$
U=AW+\mathbf 1 h^T,\qquad H=\tanh(U),\qquad p=Hv+a\mathbf 1,\qquad
L=\frac{\Vert p-b\Vert^2}{2n}.
$$

With an identity activation, composing these two affine maps would merely give another affine map. The hyperbolic tangent bends each hidden response and saturates for large absolute input. Its derivative is $1-\tanh^2(u)$, obtained by differentiating its exponential representation. Saturated units therefore pass little gradient.

Start with $\delta=(p-b)/n$. A change in $v_j$ changes prediction $i$ by $H_{ij}$ times that change. The scalar offset affects every prediction equally. The chain rule gives

$$
\nabla_v L=H^T\delta,\qquad \frac{\partial L}{\partial a}=\sum_i\delta_i.
$$

For one hidden preactivation only molecule $i$ is affected. The readout weight scales its contribution and the activation contributes its local derivative. Writing $T$ for the gradient with respect to $U$,

$$
T_{ij}=\delta_i v_j(1-H_{ij}^2),\qquad
\frac{\partial L}{\partial W_{kj}}=\sum_i A_{ik} T_{ij},\qquad
\nabla_h L=T^T\mathbf 1.
$$

Thus the input-weight gradient is $A^T T$. This reuse of intermediate derivatives is [backpropagation](https://doi.org/10.1038/323533a0). It gives derivatives. A separate optimization rule decides how to update the weights.

Check all four parameter blocks together by perturbing them along a random direction $d$. For a smooth function, the central difference cancels the leading even-order term, giving

$$
\frac{L(\theta+\epsilon d)-L(\theta-\epsilon d)}{2\epsilon}
=\sum_j d_j\frac{\partial L}{\partial\theta_j}+O(\epsilon^2).
$$

A check in one direction cannot detect an error orthogonal to that direction. It is a useful inexpensive way to catch a missing transpose or division by the batch size.

```python
def network(x,params):
    W,h,v,a = params
    hidden = np.tanh(x@W+h)
    return hidden,hidden@v+a

def loss_gradient(params):
    W,h,v,a = params
    H,p = network(A,params)
    err = p-b
    delta = err/len(b)
    T = (delta[:,None]*v)*(1-H**2)
    return .5*np.mean(err**2),[A.T@T,T.sum(0),H.T@delta,delta.sum()]

rng = np.random.default_rng(91)
units = 16
params = [rng.normal(size=(9,units))/3,np.zeros(units),
          rng.normal(size=units)/np.sqrt(units),np.array(0.)]
direction = [rng.normal(size=q.shape) for q in params]
def along(step):
    return loss_gradient([p+step*d for p,d in zip(params,direction)])[0]
eps = 1e-6
numerical = (along(eps)-along(-eps))/(2*eps)
analytic = sum(np.sum(g*d) for g,d in zip(loss_gradient(params)[1],direction))
np.testing.assert_allclose(numerical,analytic,atol=1e-7,rtol=1e-6)
print("Gradient projection and finite difference",round(analytic,8),round(numerical,8))
```

```text
Gradient projection and finite difference 0.95535598 0.95535598
```

## 6 · Watch a fit develop

Use full-batch gradient descent with a step size of 0.05. The two random weight blocks start at scales proportional to the inverse square root of their input dimension so that summing many roughly unit-scale terms does not immediately drive every unit into saturation. All hidden units start differently. Starting every weight at zero would keep both $H$ and $v$ zero and block feature learning.

An **epoch** is one pass through the training set. Our full batch uses all 3,050 molecules for each update, so an epoch and a step coincide. With mini-batches of 64 molecules, one shuffled pass would require 47 full batches and a final batch of 42. This matters when comparing training schedules across papers.

For a vector of parameters $\theta$ write $g_i$ for the gradient of one molecule's loss at those parameters. In a uniform subset $B$ of size $m$ sampled without replacement from $n$ cases, each index has probability $m/n$ of inclusion. At fixed parameters, linearity of expectation gives

$$
\mathbb E\left[\frac{1}{m}\sum_{i\in B}g_i\right]
=\frac{1}{m}\sum_{i=1}^n\frac{m}{n}g_i
=\frac{1}{n}\sum_{i=1}^n g_i.
$$

Use the final scalar bias as a microscope. Its per-molecule derivative is the standardized signed residual, so we can check the averaging identity directly. The smaller last batch must carry less weight. Once we update parameters between batches, these derivatives refer to different points on the loss surface and the identity no longer equates the two training paths.

```python
residual = network(A,params)[1]-b
order = np.random.default_rng(916).permutation(len(b))
batches = [order[i:i+64] for i in range(0,len(b),64)]
sizes = np.array([len(idx) for idx in batches])
averages = np.array([residual[idx].mean() for idx in batches])
full = loss_gradient(params)[1][-1]
np.testing.assert_allclose(np.average(averages,weights=sizes),full)
print("Batches and last batch size",len(batches),sizes[-1])
print("Full, weighted and unweighted means",
      np.round([full,np.average(averages,weights=sizes),averages.mean()],6))
```

```text
Batches and last batch size 48 42
Full, weighted and unweighted means [0.009507 0.009507 0.008542]
```

Record checkpoints after 50, 300 and 1,200 updates from the same initialization. Training time is our model selection variable here. The loss used to calculate gradients is squared error, but the plotted criterion is mean absolute error in physical units. They need not improve together at every step.

```python
history = []
with threadpool_limits(limits=1):
    for step in range(1201):
        if step%10==0:
            _,pred = network(Z,params)
            if step in [50,300,1200]:
                add("network",step,pred)
            history.append([step,*[np.mean(abs(mean+scale*pred[mask]-y[mask]))
                                    for mask in [train,valid]]])
        if step<1200:
            loss,grads = loss_gradient(params)
            params = [w-.05*g for w,g in zip(params,grads)]

history = np.asarray(history)
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
ax.scatter(*plane[train].T,s=7,color=teal,alpha=.25)
ax.scatter(*(C@Vt[:2].T).T,s=22,color=ink,marker="x")
ax.set(xlabel="PC1",ylabel="PC2",title="Training molecules and 48 centers")
for column,label,color in [(1,"Train",teal),(2,"Validation",orange)]:
    bx.plot(history[:,0],history[:,column],label=label,color=color)
bx.set(xlabel="Full gradient steps",ylabel="MAE (bohr³)",yscale="log",title="Learning the hidden features")
bx.legend(frameon=False)
plt.show()
```

![F06-algorithms · result 1](figures/F06-algorithms-1.png)

The first two axes capture about 47% of the training variance. Apparent overlap in this plot can hide substantial separation along the other seven directions. In the chart on the right, even the validation curve is still improving near the final checkpoint. Selecting the last checkpoint would establish a preference among the offered budgets only. A second seed or a different step size might change the comparison.

## 7 · Evaluate the locked predictions

Select one configuration per method using only the validation panel. Keep the training fits unchanged. Each method received three candidate settings, a transparent small search with very different computational costs and capacities. The fixed center count, tree leaf size, initialization and network width all remain assumptions.

For errors $e_i=\hat y_i-y_i$ calculate

$$
\mathrm{MAE}=\frac{1}{n}\sum_i|e_i|,
\qquad \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i e_i^2},
\qquad \mathrm{bias}=\frac{1}{n}\sum_i e_i.
$$

The first is a typical absolute discrepancy in the sense of an average. Squaring gives extra influence to large errors. The signed mean can hide cancellations. A bias close to a positive MAE indicates errors mostly in the direction of overprediction in magnitude-weighted terms.

```python
def mae(p,mask):
    return np.mean(abs(p[mask]-y[mask]))

search = pd.DataFrame([dict(model=model,setting=key,train=mae(p,train),validation=mae(p,valid))
                       for (model,key),p in trials.items()])
winners = search.groupby("model").validation.idxmin()
search["selected"] = search.index.isin(winners)
print(search.round(3).to_string(index=False))
selected = {row.model:trials[row.model,row.setting] for row in search.loc[winners].itertuples()}
predictions = qm[["id","split"]].assign(alpha=y,constant=mean,**selected)
scores = []
for split,mask in [("random",random),("family",family)]:
    for model in ["constant",*selected]:
        error = predictions[model].to_numpy()[mask]-y[mask]
        scores.append(dict(split=split,model=model,n=mask.sum(),mae=np.mean(abs(error)),
                           rmse=np.mean(error**2)**.5,bias=error.mean()))
scores = pd.DataFrame(scores)
print(scores.round(3).to_string(index=False))
search.to_csv(out/"F06-search.csv",index=False)
predictions.to_csv(out/"F06-predictions.csv",index=False)
scores.to_csv(out/"F06-scores.csv",index=False)
```

```text
  model  setting  train  validation  selected
  ridge     0.10  1.420       1.301      True
  ridge    10.00  1.435       1.329     False
  ridge   100.00  1.888       1.744     False
   tree     3.00  3.479       3.338     False
   tree     6.00  2.229       2.417     False
   tree    10.00  1.793       2.046      True
 radial     0.75  4.231       4.027     False
 radial     1.50  2.739       2.603     False
 radial     3.00  2.047       1.867      True
network    50.00  3.152       3.029     False
network   300.00  2.406       2.239     False
network  1200.00  1.639       1.469      True
 split    model   n   mae  rmse  bias
random constant 654 6.487 8.625 0.194
random  network 654 1.766 2.623 0.063
random   radial 654 2.156 3.383 0.162
random    ridge 654 1.492 2.102 0.022
random     tree 654 2.304 3.283 0.083
family constant 643 5.509 7.384 1.602
family  network 643 3.756 4.337 3.446
family   radial 643 3.521 4.415 2.515
family    ridge 643 4.215 4.631 3.967
family     tree 643 3.492 4.486 2.319
```

Ridge gives the lowest random-panel MAE at 1.492 bohr³. Its nitrile-panel MAE rises to 4.215 bohr³, with a signed bias of +3.967 bohr³. The network changes from 1.766 to 3.756 bohr³. The tree and radial model give nitrile MAEs of 3.492 and 3.521 bohr³. A difference of 0.029 bohr³ on one family should not be turned into a general algorithm ranking. Several selected settings are at the edge of the small search grid.

The same nine features describe both populations. None explicitly marks a carbon–nitrogen triple bond. The radial channels pool all heavy atom types. Even if they indirectly encode short distances, training provides no labeled nitrile examples. The median distance to the closest training center rises from about 1.35 on random cases to 1.56 on nitriles. This is a coverage diagnostic under one metric. It cannot explain the bias on its own.

## 8 · Inspect the molecule behind a signed error

For any selected query, find the training molecule nearest in the nine standardized coordinates. The drawings show connectivity. Their relative orientation carries no information used by the model. The displayed distance uses the entire feature vector. The four bars share the same reference value. Positive errors mean overestimation.

The control spans the first 643 molecules of each panel in archive order for a common slider range. All 654 random cases enter the metrics above. Drawing the molecular graphs here helps distinguish chemical similarity from proximity under our compressed geometry representation.

```python
from rdkit import Chem
from rdkit.Chem import Draw
def inspect_case(panel="family",rank=1):
    available = np.flatnonzero(random if panel=="random" else family)
    i = available[rank-1]
    distance = np.linalg.norm(A-Z[i],axis=1)
    j = np.flatnonzero(train)[distance.argmin()]
    fig,(ax,bx,cx) = plt.subplots(1,3,figsize=(11.4,3.5),layout="constrained")
    for graph,idx,title in [(ax,i,"Query"),(bx,j,"Nearest training")]:
        mol = Chem.MolFromSmiles(qm.smiles.iloc[idx])
        graph.imshow(Draw.MolToImage(mol,size=(365,230)))
        graph.axis("off")
        graph.set_title(f"{title}   ·   {qm.id.iloc[idx]}\nα = {y[idx]:.2f} bohr³")
    labels = ["ridge","tree","radial","network"]
    residuals = predictions.loc[i,labels].to_numpy()-y[i]
    cx.barh(labels,residuals,color=[teal if r<0 else orange for r in residuals])
    cx.axvline(0,color=ink,lw=.9)
    bound = max(abs(residuals).max()*1.13,1.)
    cx.set(xlim=(-bound,bound),xlabel="Prediction − reference (bohr³)",
           title=f"Signed errors   ·   distance {distance.min():.2f}")
    plt.show()
    print(qm.smiles.iloc[i]," | nearest",qm.smiles.iloc[j])

inspect_case()
```

![F06-algorithms · result 2](figures/F06-algorithms-2.png)

```text
CC(C)C(N)(C#C)C#N  | nearest CC1NC1C(C)(O)C#C
```

```python
controls = widgets.interactive(inspect_case,
    panel=widgets.Dropdown(options=["family","random"],value="family",description="Panel"),
    rank=widgets.IntSlider(min=1,max=int(min(random.sum(),family.sum())),value=1,
                           description="Row",continuous_update=False))
display(controls)
```

GDB 58065 illustrates the issue. Its nearest training neighbor GDB 88376 has a three-membered nitrogen-containing ring and a hydroxyl group. The query instead has an amine and a nitrile. Their calculated polarizabilities happen to be close at 81.29 and 80.65 bohr³. Ridge predicts about 87.34 bohr³ for the query. A short distance alone neither forces a global regression to copy the closest label nor guarantees that a similar response will recur for other pairs.

A defensible next experiment would vary the representation while freezing these training conditions and reporting paired changes per molecule. To claim improvement after inspecting both panels, we would need genuinely new evaluation data. F07 takes up the dependence between samples, distribution shift and uncertainty. C02 and C03 revisit principal components and clustering when individual observations are frames from correlated dynamics.

[Previous · Molecular representations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.md) · [Next · Validation and uncertainty](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.md)
