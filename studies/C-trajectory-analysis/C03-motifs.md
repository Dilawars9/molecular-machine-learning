# C03 · Do three clusters mean three photochemical pathways?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.md) · [Part C](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/README.md)

Take a single fulvene trajectory, shuffle its frames and cluster the geometries. The same clouds remain, yet the chronology needed to infer a pathway has vanished. We will deliberately separate three questions. Which structures recur? How stable are the assignments under a different geometric metric? In what order does one trajectory visit them?

The [ULaMDyn fulvene example](https://ulamdyn.com/ulamdyn_walking-through.html) fits three clusters to transformed changes in Z-matrix coordinates and examines the electronic gaps afterward. We use the same number as a working hypothesis, derive two clustering algorithms and test their assignments on **whole unseen runs**. No energy, electronic state, trajectory ID or time goes into a geometric distance.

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

## 1 · Design a chemically legible metric

Use the [ADJNAC ensemble](https://doi.org/10.6084/m9.figshare.14446998.v1) at a stride of 1 fs. The carbon ring runs C1–C2–C3–C4–C5–C1. C5 binds the exocyclic C6 bearing H11 and H12. For each structure measure the exocyclic length $r_{56}$ and a local ring bond alternation $b$.

$$
b=\frac{r_{15}+r_{45}-r_{12}-r_{34}}{2}.
$$

When the two bonds flanking C5 get longer while the neighboring bonds shrink, $b$ increases. The central C2–C3 bond does not enter, so this contrast misses some ring motion. To include the methylene orientation, form unit vectors $u,v$ from C1→C4 and H11→H12 after projecting both perpendicular to the C5→C6 axis. Define

$$
w=\Vert u\times v\Vert = |\sin\phi|.
$$

This bounded measure is zero for parallel or antiparallel projected edges and reaches one for perpendicular edges. It identifies twists of opposite sign and tolerates swapping the two terminal hydrogens. It also includes effects of ring and CH₂ distortions. If a handed environment breaks reflection symmetry, this feature would erase potentially important information.

```python
sample = np.flatnonzero(df.step.to_numpy()%10 == 0)
frames = df.iloc[sample].reset_index(drop=True)
X = xyz[sample]
train = frames.split.eq("train").to_numpy()
val = frames.split.eq("validation").to_numpy()
test = frames.split.eq("test").to_numpy()
assert frames.groupby("traj").split.nunique().max() == 1

def descriptors(X):
    def length(i,j):
        return np.linalg.norm(X[:,i-1]-X[:,j-1],axis=1)

    def normalize(a):
        h = np.linalg.norm(a,axis=1,keepdims=True)
        if h.min()<1e-9:
            raise ValueError("Collinear or missing torsion reference")
        return a/h

    r = length(5,6)
    b = (length(1,5)+length(4,5)-length(1,2)-length(3,4))/2
    e = normalize(X[:,5]-X[:,4])
    def projected(a):
        return normalize(a-(a*e).sum(1,keepdims=True)*e)
    u = projected(X[:,3]-X[:,0])
    v = projected(X[:,11]-X[:,10])
    w = np.linalg.norm(np.cross(u,v),axis=1)
    np.testing.assert_allclose(w**2+(u*v).sum(1)**2,1)
    return np.column_stack([r,b,w])

F = descriptors(X)
r,b,w = F.T
print("Training means and standard deviations of length (Å), contrast (Å), twist")
print(F[train].mean(0).round(4),F[train].std(0).round(4))
```

```text
Training means and standard deviations of length (Å), contrast (Å), twist
[1.4345 0.0544 0.1932] [0.1253 0.1689 0.1915]
```

One ångström and one unit of $w$ have no natural exchange rate. Fit training means and standard deviations and use $z_{ij}=(F_{ij}-\mu_j)/s_j$. This defines the squared distance between two frames as a sum of squared differences divided by the respective training variances. It gives a small-amplitude motion a larger weight per unit change and can amplify noisy coordinates. Correlated features can count the same motion twice. We will repeat the fit after omitting the twist.

```python
def standardize(x,mask):
    mean,sd = x[mask].mean(0),x[mask].std(0)
    assert np.all(sd>0)
    return (x-mean)/sd

Z = standardize(F,train)
print("Training correlation matrix")
print(np.corrcoef(Z[train].T).round(3))
```

```text
Training correlation matrix
[[ 1.    -0.639  0.04 ]
 [-0.639  1.    -0.052]
 [ 0.04  -0.052  1.   ]]
```

## 2 · Derive Lloyd's updates

Minimize the within-group sum of squares over labels $a_i$ and centers $c_k$.

$$
J(a,c)=\sum_{i=1}^n\Vert z_i-c_{a_i}\Vert ^2.
$$

With centers fixed, each term is minimized independently by the nearest center. With assignments fixed, differentiating the terms belonging to group $k$ gives $2\sum_{i:a_i=k}(c_k-z_i)=0$. Hence the replacement center is the group's mean. Each half-step can only decrease or preserve $J$. Stop when labels stabilize and verify both the objective and the final means. A cluster with no points has no defined mean. Fail explicitly in that case.

This is [Lloyd's algorithm](https://doi.org/10.1109/TIT.1982.1056489). It can converge to different local minima. Use eight independent initializations from actual training frames. Keep the smallest **training** objective and sort its centers by increasing C5–C6 length to give the labels a readable order.

```python
def square_dist(x,c):
    return ((x[:,None,:]-c[None,:,:])**2).sum(axis=-1)

def lloyd(x,seed,k=3):
    centers = x[np.random.default_rng(seed).choice(len(x),k,replace=False)].copy()
    previous = None
    history = []
    for _ in range(300):
        d2 = square_dist(x,centers)
        labels = d2.argmin(axis=1)
        history.append(d2.min(axis=1).sum())
        if np.array_equal(previous,labels):
            assert np.max(np.diff(history)) < 1e-8
            return centers[centers[:,0].argsort()],history
        if len(np.unique(labels)) < k:
            raise ValueError("Empty cluster. Change the initialization.")
        centers = np.stack([x[labels==j].mean(0) for j in range(k)])
        previous = labels
    raise RuntimeError("No fixed point")

def restarts(z,mask):
    trials = [lloyd(z[mask],seed) for seed in range(8)]
    centers,history = min(trials,key=lambda item:item[1][-1])
    return centers,trials

C,trials = restarts(Z,train)
d2 = square_dist(Z,C)
motif = d2.argmin(1)
for j in range(3):
    np.testing.assert_allclose(C[j],Z[train & (motif==j)].mean(0))
print("Training objective by seed",[round(float(path[-1]),3) for _,path in trials])
print("Iterations including the convergence check",[len(path) for _,path in trials])
```

```text
Training objective by seed [11155.416, 9805.089, 9805.095, 11155.416, 9805.089, 9805.089, 11155.416, 11155.416]
Iterations including the convergence check [40, 18, 17, 30, 19, 22, 25, 48]
```

## 3 · Ask a density question instead

A nearest-center partition always assigns a frame, even if it lies far outside sampled space. [DBSCAN](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf) asks where enough neighbors form connected regions. Let $I$ be the indicator function and count the query point itself when constructing its closed neighborhood. Mark it as a core point when

$$
\sum_{j=1}^n I[\Vert z_i-z_j\Vert \leq\epsilon]\geq m.
$$

Join pairs of core points within the radius. Each connected component is a cluster. A non-core point inside a core neighborhood can join as a border point but cannot bridge two components. We attach ambiguous borders to the nearest core. Everything else receives label −1. Use a spatial tree to find neighbors and a stack to traverse the graph. Hold out complete trajectories during this operation.

There is no standard DBSCAN prediction for a new point. Our extension attaches it to the nearest **frozen training core** within the same radius, else abstains. New points cannot make one another into cores. Thus coverage on future data measures local support under this rule. It can fall even for physically valid structures.

```python
from scipy.spatial import cKDTree

def density(z,mask,m=12,quantile=.5):
    x = z[mask]
    kth = cKDTree(x).query(x,k=[m])[0][:,0]
    eps = np.quantile(kth,quantile)
    core = x[kth<=eps]
    tree = cKDTree(core)
    graph = tree.query_ball_point(core,eps)
    labels = np.full(len(core),-1,dtype=int)
    groups = 0
    for i in range(len(core)):
        if labels[i]>=0:
            continue
        labels[i] = groups
        stack = [i]
        while stack:
            node = stack.pop()
            for j in graph[node]:
                if labels[j]<0:
                    labels[j] = groups
                    stack.append(j)
        groups += 1
    distance,idx = tree.query(z)
    return np.where(distance<=eps,labels[idx],-1),eps,kth<=eps

density_labels,eps,core = density(Z,train)
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
check = DBSCAN(eps=eps,min_samples=12).fit(Z[train])
np.testing.assert_array_equal(check.core_sample_indices_,np.flatnonzero(core))
assert adjusted_rand_score(check.labels_[core],density_labels[train][core])==1
print("Core points, radius",core.sum(),round(eps,4))
```

```text
Core points, radius 3659 0.2065
```

Take the median distance to the twelfth neighbor as a transparent starting radius and vary the quantile. This experiment in sensitivity includes time-correlated points. Twelve near neighbors might all come from one trajectory. A dense region can reflect repeated visits, a slow passage or the saving interval. It does not imply an equilibrium basin.

## 4 · Compare partitions even when label numbers move

Use the [adjusted Rand index](https://doi.org/10.1007/BF01908075) (ARI). For two assignments of the same $n$ structures, let $n_{ij}$ be the number with first label $i$ and second label $j$. There are $P=n(n-1)/2$ unordered pairs. With $g(k)=k(k-1)/2$, count pairs together in both partitions, or together in each one separately.

$$
T=\sum_{i,j}g(n_{ij}),\qquad
A=\sum_i g\big(\sum_j n_{ij}\big),\qquad
B=\sum_j g\big(\sum_i n_{ij}\big).
$$

Under random permutation at fixed group sizes, each of the $A$ pairs has probability $B/P$ of being together in the second partition. Subtract this expectation and scale by the arithmetic-mean pair count minus the expectation.

$$
\mathrm{ARI}=\frac{T-AB/P}{(A+B)/2-AB/P}.
$$

Identical partitions score one after any relabeling. Agreement near zero is possible even for two plausible models. Time dependence makes a random permutation an unrealistic physical null hypothesis. Here ARI is descriptive.

```python
def ari(a,b):
    counts = pd.crosstab(np.asarray(a),np.asarray(b)).to_numpy(dtype=float)
    def pairs(k):
        return np.sum(k*(k-1)/2)
    same = pairs(counts)
    A,B = pairs(counts.sum(1)),pairs(counts.sum(0))
    expected = A*B/pairs(len(a))
    scale = (A+B)/2-expected
    return 1. if scale==0 else (same-expected)/scale

def assign(z,centers):
    return square_dist(z,centers).argmin(1)

alternative,_ = restarts(Z[:,:2],train)
length_only = assign(Z[:,:2],alternative)
assert np.isclose(ari(motif[test],length_only[test]),
                  adjusted_rand_score(motif[test],length_only[test]))
assert ari(motif[test],2-motif[test])==1
```

Compare the reference assignments with three perturbations. Change the initial centers, drop the twist coordinate, then discard one fifth of the training trajectories at a time and re-estimate scales and centers. In each case classify exactly the same held-out structures. Separately count the fraction for which density clustering can give a label. Compute density agreement with k-means **only among covered frames** so two noise points never count as a shared physical group.

```python
records = []
def compare(kind,setting,labels,radius=np.nan):
    for name,subset in [("validation",val),("test",test)]:
        keep = subset & (labels>=0)
        ids,counts = np.unique(labels[keep],return_counts=True)
        records.append([kind,setting,name,radius,len(ids),keep.sum()/subset.sum(),
                        counts.max()/keep.sum(),ari(motif[keep],labels[keep])])

for seed,(centers,_) in enumerate(trials):
    compare("initialization",seed,assign(Z,centers))
compare("remove twist",0,length_only)
folds = np.array_split(np.random.default_rng(46).permutation(frames.traj[train].unique()),5)
for fold,omit in enumerate(folds):
    kept = train & ~frames.traj.isin(omit).to_numpy()
    reduced = standardize(F,kept)
    centers,_ = restarts(reduced,kept)
    compare("omit trajectories",fold,assign(reduced,centers))
for q in (.25,.5,.75):
    labels,radius,_ = density(Z,train,quantile=q)
    compare("DBSCAN",q,labels,radius)

stability = pd.DataFrame(records,columns=["change","setting","split","radius","groups",
                                          "coverage","largest_share","ari"])
stability.to_csv(out/"C03-stability.csv",index=False)
print(stability[stability.split=="test"].round(4).to_string(index=False))
```

```text
           change  setting split  radius  groups  coverage  largest_share    ari
   initialization     0.00  test     NaN       3    1.0000         0.3824 0.2678
   initialization     1.00  test     NaN       3    1.0000         0.4102 1.0000
   initialization     2.00  test     NaN       3    1.0000         0.4102 1.0000
   initialization     3.00  test     NaN       3    1.0000         0.3824 0.2678
   initialization     4.00  test     NaN       3    1.0000         0.4102 1.0000
   initialization     5.00  test     NaN       3    1.0000         0.4102 1.0000
   initialization     6.00  test     NaN       3    1.0000         0.3824 0.2678
   initialization     7.00  test     NaN       3    1.0000         0.3824 0.2678
     remove twist     0.00  test     NaN       3    1.0000         0.4430 0.2232
omit trajectories     0.00  test     NaN       3    1.0000         0.4074 0.9833
omit trajectories     1.00  test     NaN       3    1.0000         0.4066 0.9733
omit trajectories     2.00  test     NaN       3    1.0000         0.4143 0.9892
omit trajectories     3.00  test     NaN       3    1.0000         0.4102 0.9914
omit trajectories     4.00  test     NaN       3    1.0000         0.4066 0.9875
           DBSCAN     0.25  test  0.1638      19    0.3418         0.8070 0.0184
           DBSCAN     0.50  test  0.2065      10    0.5861         0.9643 0.0089
           DBSCAN     0.75  test  0.2726       6    0.7865         0.9792 0.0491
```

## 5 · Recover molecular meaning

Only now do we bring back the electronic gap, time and trajectory. The nearest **observed training structure within each group** to its center represents the motif. A centroid in feature space need not be chemically realizable, and many geometries can map to the same three features. For inspection we keep one closest example per trajectory per motif.

```python
table = frames[["traj","step","time_fs","split","gap_eV"]].assign(
    r56_A=r,contrast_A=b,twist=w,motif=motif,dbscan=density_labels,
    distance=np.sqrt(d2.min(1)))
reps = (table[train].sort_values("distance")
        .drop_duplicates(["motif","traj"]).groupby("motif").head(10))
table["representative"] = table.index.isin(reps.groupby("motif").head(1).index)
table.to_csv(out/"C03-motifs.csv",index=False)
summary = table.groupby(["split","motif"]).agg(
    frames=("traj","size"),trajectories=("traj","nunique"),r56_A=("r56_A","mean"),
    contrast_A=("contrast_A","mean"),twist=("twist","mean"),gap_eV=("gap_eV","mean"),
    time_fs=("time_fs","mean"))
print(summary.round(3).to_string())
print(table[table.representative].round(4).to_string(index=False))
assert table.representative.sum()==3 and (reps.groupby("motif").size()==10).all()
```

```text
                  frames  trajectories  r56_A  contrast_A  twist  gap_eV  time_fs
split      motif
test       0         947            40  1.336       0.181  0.131   4.547   32.592
           1         492            18  1.465       0.004  0.626   1.899   38.268
           2        1001            40  1.528      -0.075  0.150   1.514   23.484
train      0        3182           120  1.336       0.180  0.125   4.553   33.744
           1        1017            46  1.435       0.039  0.577   2.316   37.178
           2        3118           120  1.535      -0.069  0.138   1.579   23.810
validation 0        1161            40  1.333       0.186  0.155   4.578   33.691
           1         286            17  1.446       0.031  0.596   2.181   35.930
           2         989            40  1.530      -0.071  0.146   1.646   23.834
 traj  step  time_fs split  gap_eV  r56_A  contrast_A  twist  motif  dbscan  distance  representative
   65   150     15.0 train  2.0106 1.4267      0.0558 0.5663      1      -1    0.1287            True
   69   530     53.0 train  2.4108 1.5333     -0.0714 0.1490      2       0    0.0631            True
   97   590     59.0 train  4.6274 1.3296      0.1768 0.1324      0       0    0.0662            True
```

Every held-out trajectory visits motifs 0 and 2. Motif 1, with its larger twist, appears in only 18 of 40. The shortest-bond motif has a test mean gap of 4.55 eV. The other means are 1.90 and 1.51 eV. For comparison the [ULaMDyn walkthrough, output 41](https://ulamdyn.com/ulamdyn_walking-through.html) reports one large mean gap near 4.50 eV and two smaller ones near 1.55 and 1.34 eV. The broad separation recurs under a simpler metric. The transformed descriptors, frame selection and fitted centers differ, so label identity across analyses is unestablished.

Plot the **test** projections in two coordinates. Points with different ring contrasts can overlap here. Gray shows frames outside the training core neighborhoods. The right panel compares the entire gap distributions within motifs. Each histogram is normalized separately, so its area hides the number of supporting trajectories.

```python
palette = np.array([teal,orange,ink])
fig,ax = plt.subplots(1,3,figsize=(11.7,3.5),layout="constrained")
ax[0].scatter(r[test],w[test],s=6,c=palette[motif[test]],alpha=.55)
ax[0].set_title("Three fitted motifs")
covered = density_labels>=0
for mask,color,label in [(~covered,"#b8bdc8","Outside"),(covered,teal,"Covered")]:
    use = mask & test
    ax[1].scatter(r[use],w[use],s=6,color=color,alpha=.6,label=label)
ax[1].set_title("DBSCAN support")
ax[1].legend(markerscale=2)
for axis in ax[:2]:
    axis.set(xlabel="C5–C6 (Å)",ylabel="Twist magnitude")
bins = np.linspace(0,frames.gap_eV.max()+.02,36)
for j,c in enumerate(palette):
    ax[2].hist(frames.gap_eV[test & (motif==j)],bins=bins,histtype="step",
               density=True,color=c,lw=2,label=str(j))
ax[2].set(title="Electronic readout",xlabel="Gap (eV)",ylabel="Density (1/eV)")
ax[2].legend(title="Motif")
plt.show()
```

![C03-motifs · result 1](figures/C03-motifs-1.png)

## 6 · Recover chronology without joining unrelated molecules

For each lag $\tau$, count transitions between two assigned structures in the same trajectory $s$.

$$
N_{ij}(\tau)=\sum_{s,t} I[a_s(t)=i] I[a_s(t+\tau)=j].
$$

Both frames must exist. Shifting a flat array would silently connect the final frame of one trajectory to the first of another. Join by trajectory and physical step. These counts compare sampled endpoints. A trajectory can leave and return in the intervening time. A change of motif can also come from crossing an arbitrary boundary during a vibration. Neither event establishes an electronic hop.

```python
observed = table.loc[test,["traj","step","motif"]]
def transitions(lag_fs):
    future = observed.copy()
    future["step"] -= 10*lag_fs
    pairs = observed.merge(future,on=["traj","step"],suffixes=("_now","_later"),
                           validate="one_to_one")
    return pd.crosstab(pairs.motif_now,pairs.motif_later)

for lag in (1,5):
    counts = transitions(lag)
    print(f"{lag} fs apart, {counts.to_numpy().sum()} pairs")
    print(counts.to_string())
```

```text
1 fs apart, 2400 pairs
motif_later    0    1    2
motif_now
0            822    6   91
1             18  461    1
2             67   25  909
5 fs apart, 2240 pairs
motif_later    0    1    2
motif_now
0            415   21  391
1             71  357    5
2            296  114  570
```

At a 1 fs separation, 91 held-out pairs change from motif 0 to 2 and 67 go the other way. At 5 fs the corresponding counts are 391 and 296. These pairs overlap in time and are drawn from a nonequilibrium ensemble after excitation. Neither independent-event statistics nor a stationary kinetic interpretation follows from a transition count alone.

## 7 · Inspect a representative and its history

Select a motif and rank among ten distinct training trajectories. Rank one gives the closest observed example. The molecular panel uses the unmodified coordinates of that frame with C5 and C6 highlighted. The middle panel shows where it lies in feature space. On the right the colored points identify the geometries along that run and the vertical line locates the chosen frame. Compare the same motif across different trajectories and rotate the molecule to inspect the hydrogens.

```python
edges = [(0,1),(1,2),(2,3),(3,4),(4,0),(4,5),(5,10),(5,11)]+[(i,i+6) for i in range(4)]
def inspect_motif(cluster=1,rank=1,azimuth=-65):
    i = reps[reps.motif==cluster].index[rank-1]
    traj = int(table.traj.iloc[i])
    path = np.flatnonzero(table.traj==traj)
    fig = plt.figure(figsize=(11.6,3.5),layout="constrained")
    ax = fig.add_subplot(131,projection="3d")
    for a,d in edges:
        ax.plot(*X[i,[a,d]].T,color=ink,lw=1.8)
    ax.scatter(*X[i].T,s=[45]*6+[22]*6,c=[ink]*4+[orange]*2+["#97a5b8"]*6)
    ax.view_init(25,azimuth)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"TRAJ{traj} · {table.time_fs.iloc[i]:.1f} fs")
    ax = fig.add_subplot(132)
    ax.scatter(r[train],w[train],s=3,c=palette[motif[train]],alpha=.18)
    ax.scatter(r[i],w[i],marker="*",s=145,facecolor="gold",edgecolor="black")
    ax.set(xlabel="C5–C6 (Å)",ylabel="Twist magnitude",title=f"Motif {cluster} · rank {rank}")
    ax = fig.add_subplot(133)
    ax.plot(table.time_fs.iloc[path],table.gap_eV.iloc[path],color="#9ba7b9",lw=1)
    ax.axvline(table.time_fs.iloc[i],color="black",ls="--",lw=1)
    ax.scatter(table.time_fs.iloc[path],table.gap_eV.iloc[path],c=palette[motif[path]],s=15)
    ax.set(xlabel="Time (fs)",ylabel="Gap (eV)",title="Motifs along one run")
    plt.show()

inspect_motif()
```

![C03-motifs · result 2](figures/C03-motifs-2.png)

```python
controls = widgets.interactive(inspect_motif,
    cluster=widgets.Dropdown(options=[0,1,2],value=1,description="Motif"),
    rank=widgets.IntSlider(min=1,max=10,value=1,description="Rank",continuous_update=False),
    azimuth=widgets.IntSlider(min=-180,max=180,value=-65,step=5,description="View (°)",continuous_update=False))
display(controls)
```

## 8 · How strong is the evidence for three pathways?

The assignments are repeatable when we remove 24 training trajectories and refit from several starts. Test agreement with the reference ranges from 0.973 to 0.991 by ARI. However, four of eight single starts reach a higher objective with test ARI around 0.27. Removing twist changes the partition even more, to ARI 0.22. The chemical decision about what counts as similar matters at least as much as the random initialization.

At the median radius, the frozen DBSCAN rule covers only **58.6%** of test frames. Of these, 96.4% belong to one connected component. In fact the closest training representative of motif 1, TRAJ65 at 15 fs, lies outside the core neighborhoods. A well-placed center in a broad, diffuse region can summarize points that fail a strict local density criterion.

The defensible conclusion is that three interpretable **structural motifs** summarize this particular metric. A claim of separate mechanisms would require event timing, persistence, overlap with actual hopping geometries and consistency across independently sampled initial conditions. For further descriptor and algorithm comparisons see the [ULaMDyn article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774233/).

## 9 · Put events back on the native clock

There is a tempting shortcut here. Select 1 fs frames where the state changed, then count their motifs. This discards most event geometries. Instead, keep the original train-only center coordinates and scales fixed, recompute the three features every 0.1 fs on the test paths, and match the recorded cycle of each net downward event.

Let $N_j$ count cycles that start in $S_1$ and have endpoint geometry in motif $j$. Let $D_j$ count those cycles that end in $S_0$. Two useful fractions are

$$
f_j=\frac{D_j}{\sum_k D_k},\qquad
g_j=\frac{D_j}{N_j}.
$$

The first describes the distribution of event structures. The second compares event counts to exposure on the upper state. A common motif can dominate the first quantity just because paths spend more time there. We exclude step zero because there is no preceding nuclear interval. As the motif refers to the endpoint of the same cycle, these are descriptive fractions. The calculation uses future information relative to the start of the cycle and is unsuitable as a forecast.

```python
native_rows = np.flatnonzero(df.split.to_numpy()=="test")
native = df.iloc[native_rows].copy()
features = descriptors(xyz[native_rows])
native["motif"] = assign((features-F[train].mean(0))/F[train].std(0),C)
np.testing.assert_array_equal(native.loc[native.step%10==0,"motif"],motif[test])
risk = native.loc[(native.step>0)&(native.pre==1)]
exposure = risk.groupby("motif").agg(cycles=("step","size"),paths=("traj","nunique"),
                                    down=("hop","sum"))
exposure["event_fraction"] = exposure.down/exposure.down.sum()
exposure["per_cycle"] = exposure.down/exposure.cycles
print(exposure.round(5).to_string())
print("Events located exactly on the 1 fs grid",
      ((risk.step%10==0)&risk.hop).sum(),"of",risk.hop.sum())
exposure.to_csv(out/"C03-exposure.csv")
```

```text
       cycles  paths  down  event_fraction  per_cycle
motif
0        1637     40     0         0.00000    0.00000
1        2230     11    10         0.19608    0.00448
2        4455     40    41         0.80392    0.00920
Events located exactly on the 1 fs grid 5 of 51
```

Only **5 of 51** net downward switches in the 40 test paths fall exactly on the 1 fs grid. Motif 2 contains 41 of the 51 switches. Its 4,455 eligible cycles also give it the most exposure. About 0.92% of those cycles include a net downward change, compared with 0.45% in motif 1. Only 11 paths contribute eligible cycles to motif 1. Treating thousands of correlated cycles as independent Bernoulli trials would overstate the precision. C04 uses full trajectory histories to quantify the uncertainty around electronic events.

[Previous · Coordinates and PCA](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.md) · [Next · Hopping dynamics](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.md)
