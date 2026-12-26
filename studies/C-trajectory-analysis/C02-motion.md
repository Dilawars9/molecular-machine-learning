# C02 · Which motion dominates fulvene after excitation?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.md) · [Part C](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/README.md)

Watch the methylene group. It can move away from the five-membered ring, twist around the exocyclic bond or swing out of the ring plane. All three change the coordinates of the same two hydrogens. Which ones survive if we describe the entire motion by just two numbers?

We will remove rigid motion, construct two competing measurements of structural similarity, derive principal component analysis (PCA) and inspect what a two-component reconstruction *loses* on unseen Newton-X trajectories. At the end, moving the time control changes a point on the map, the actual molecular geometry and its energy gap together.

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

## 1 · Name the atoms before doing statistics

The [fulvene ensemble of Toldo and colleagues](https://doi.org/10.6084/m9.figshare.14446998.v1) preserves atom order throughout each run. Number atoms from one in the chemical description. C1–C5 form the ring, C6 bears H11 and H12, and the bond of interest is C5–C6. Array indices start at zero. A silent permutation of identical atoms would leave a picture of fulvene looking plausible and destroy the meaning of a Cartesian displacement.

Keep frames one femtosecond apart for this structural analysis. Each row has equal weight, so longer records have more influence if lengths differ. Three trajectories terminate before 60 fs. We retain their observed frames and never pad them with the last observed structure. Faster motion can be missed and adjacent rows still share information. We reserve entire trajectories for validation and testing.

For atom pair $i,j$, use the scalar distance $d_{ij}=\Vert x_i-x_j\Vert _2$. A common translation cancels in the difference. An orthogonal transformation preserves its squared length. The [ULaMDyn walkthrough](https://ulamdyn.com/ulamdyn_walking-through.html) calls the table of all such distances `R2`. Reproduce its first three entries at zero time as an independent check of indexing, units and trajectory identity.

```python
rows = np.flatnonzero(df.step.to_numpy() % 10 == 0)
frames = df.iloc[rows].reset_index(drop=True)
X = np.asarray(xyz[rows], dtype=float)
fit = frames.split.eq("train").to_numpy()
assert len(X) == len(frames) and X.shape[1:] == (12,3)
assert frames.groupby("traj").split.nunique().max() == 1

ii,jj = np.tril_indices(12,-1)
def distances(x):
    return np.linalg.norm(x[:,ii]-x[:,jj],axis=-1)

D = distances(X)
i0, = np.flatnonzero((frames.traj==1) & (frames.step==0))
print("TRAJ1, t = 0 fs    r12, r13, r23 (Å)",D[i0,:3].round(6))
np.testing.assert_allclose(D[i0,:3],[1.447360,2.372673,1.529240],atol=1e-6,rtol=0)
print(frames.groupby("split").agg(trajectories=("traj","nunique"), frames=("step","size")))
```

```text
TRAJ1, t = 0 fs    r12, r13, r23 (Å) [1.44736  2.372673 1.52924 ]
            trajectories  frames
split
test                  40    2440
train                120    7317
validation            40    2436
```

## 2 · Remove rigid motion without reflecting a structure

Write $X$ for one $12\times3$ coordinate matrix of row vectors and $Y$ for a fixed reference. Choose the first sampled training structure. Fit only the five ring carbons, then apply the resulting translation and rotation to **all** atoms. Fitting on the moving CH₂ group would distribute some of its apparent motion across the ring.

First minimize the sum of squared residuals with respect to a common translation $t$. Setting the derivative $2\sum_i(x_i R+t-y_i)$ to zero gives $t=\bar y-\bar x R$. Both means use only fitted atoms. Let $A,B$ be the centered ring matrices. The remaining problem is

$$
\min_{R^T R=I,\det R=1}\Vert A R-B\Vert _F^2
=\Vert A\Vert _F^2+\Vert B\Vert _F^2-2\max_R\mathrm{tr}(R^T A^T B).
$$

The proper-rotation constraint matters because a reflection reverses the sense of a twist. Factor $A^T B=U\Sigma V^T$ with singular values in descending order. Cycling the trace gives $\sum_i \sigma_i Q_{ii}$ for $Q=U^T R V$. A diagonal element of an orthogonal matrix cannot exceed one. When $\det(U V^T)=1$ we attain that bound in all directions. With determinant $-1$, $Q$ must have a negative eigenvalue and its trace is at most one in three dimensions. The loss is at least twice the smallest singular value. We attain it by reversing the last direction.

$$
R=U\mathrm{diag}(1,1,\det(U V^T))V^T.
$$

In [Kabsch's solution](https://doi.org/10.1107/S0567739478001680) the last sign keeps the fitted transformation proper even for an almost planar ring. A collinear fitting set would leave an undetermined rotation around its axis. Check the second singular value.

```python
def centered(x):
    return x - x[:,:5].mean(axis=1,keepdims=True)

reference = centered(X[fit][:1])[0]
def align(x):
    a = centered(x)
    cross = a[:,:5].transpose(0,2,1) @ reference[:5]
    u,s,vt = np.linalg.svd(cross)
    assert np.all(s[:,1] > 1e-8*s[:,0])
    u[:,:,-1] *= np.sign(np.linalg.det(u @ vt))[:,None]
    rotation = u @ vt
    np.testing.assert_allclose(np.linalg.det(rotation),1,atol=1e-10,rtol=0)
    return a @ rotation

A = align(X)
G = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
np.testing.assert_allclose(align(X[:80] @ G + [6,-4,2]),A[:80],atol=1e-10)
np.testing.assert_allclose(distances(A),D,atol=1e-10)
print("Largest change in pair distance (Å)",abs(distances(A)-D).max())
```

```text
Largest change in pair distance (Å) 7.993605777301127e-15
```

## 3 · Distinguish elongation from rotation

Measure the signed C1–C5–C6–H11 torsion. Point a unit vector $e$ along C5→C6. Project the two outer bonds onto the plane normal to it using $P=I-ee^T$ in column notation. Normalize the resulting vectors $u,v$. Their dot product is the cosine and the oriented area gives the sine.

$$
\phi=\mathrm{atan2}\big(e\cdot(u\times v),u\cdot v\big).
$$

A scalar angle jumps from $+179$ to $-179$ degrees across the cut. Encoding $(\cos\phi,\sin\phi)$ makes the squared separation $2-2\cos(\Delta\phi)$, small across that cut. The single-H angle includes methylene distortion. Track both H atoms before attributing a change to rigid twisting. For a complement, the signed C6 height relative to the C1–C5–C4 plane detects bending at the ring attachment even when the bond length barely changes.

```python
def unit(a):
    length = np.linalg.norm(a,axis=1,keepdims=True)
    if np.any(length < 1e-9):
        raise ValueError("Degenerate axis or projected bond")
    return a/length

def dot(a,b):
    return (a*b).sum(axis=1)

def torsion(x,h):
    e = unit(x[:,5]-x[:,4])
    def perpendicular(w):
        return unit(w-dot(e,w)[:,None]*e)
    u = perpendicular(x[:,0]-x[:,4])
    v = perpendicular(x[:,h]-x[:,5])
    return np.arctan2(dot(e,np.cross(u,v)),dot(u,v))

phi,psi = torsion(X,10),torsion(X,11)
bond = np.linalg.norm(X[:,5]-X[:,4],axis=1)
normal = unit(np.cross(X[:,0]-X[:,4],X[:,3]-X[:,4]))
height = dot(normal,X[:,5]-X[:,4])
np.testing.assert_allclose(np.sin(torsion(A,10)),np.sin(phi),atol=1e-10)
mirror = X*[1,1,-1]
np.testing.assert_allclose(distances(mirror),D,atol=1e-10)
np.testing.assert_allclose(np.sin(torsion(mirror,10)),-np.sin(phi),atol=1e-10)
print("Range of C5–C6 (Å)",bond.min(),bond.max())
```

```text
Range of C5–C6 (Å) 1.1392970741569768 1.8722770266404152
```

This reflection test exposes a limitation of the 66 distances. They collapse a pair of mirror images, while aligned coordinates can retain handedness. Either can be appropriate, depending on the observable. A distance model for a reflection-invariant scalar energy and an analysis of signed torsional motion have different requirements.

## 4 · Derive the projection

Flatten the aligned coordinates to 36 columns. For $n$ training frames subtract the **training** column mean $\mu$ to obtain $Z$. A unit vector $v$ defines scores $Zv$. Their sample variance is $v^T C v$, where $C=Z^T Z/(n-1)$. The stationarity condition for $v^T C v-\lambda(v^T v-1)$ gives $Cv=\lambda v$. Choosing the largest eigenvalue maximizes variance. Repeating under orthogonality constraints gives successive components.

We can avoid forming a covariance matrix. Substitute the thin singular value decomposition $Z=U S V^T$.

$$
C=V\frac{S^2}{n-1} V^T,\qquad ZV=US,\qquad
f_j=\frac{s_j^2}{\sum_k s_k^2}.
$$

For the first $q$ columns $V_q$, reconstruct a new row from its scores as

$$
t=(x-\mu)V_q,\qquad \hat x=\mu+t V_q^T.
$$

The residual is orthogonal to the retained axes. The training sum of squared residuals equals $\sum_{j=q+1}^{\mathrm{rank}(Z)}s_j^2$. Test this identity and the eigenvalue equation. We orient each axis so its largest absolute loading is positive, solely for repeatable signs. Near equal singular values can make individual axes unstable even when their span is stable.

```python
def pca(features):
    mean = features[fit].mean(axis=0)
    z = features - mean
    train = z[fit]
    _,s,vt = np.linalg.svd(train,full_matrices=False)
    vt *= np.sign(vt[np.arange(len(vt)),abs(vt).argmax(axis=1)])[:,None]
    scores = z @ vt.T
    np.testing.assert_allclose((train.T @ train) @ vt.T,vt.T*s**2,atol=1e-8)
    error = train - scores[fit,:2] @ vt[:2]
    np.testing.assert_allclose(np.sum(error**2),np.sum(s[2:]**2),rtol=1e-10)
    return mean,vt,scores,s**2/(s@s)

flat = A.reshape(len(A),-1)
mu,Vt,T,f = pca(flat)
dmu,DVt,DT,dfraction = pca(D)
print("Cumulative training variance, first six axes")
print("Ring-aligned xyz",f.cumsum()[:6].round(4))
print("Pair distances  ",dfraction.cumsum()[:6].round(4))
```

```text
Cumulative training variance, first six axes
Ring-aligned xyz [0.1597 0.3065 0.4446 0.5262 0.5936 0.6447]
Pair distances   [0.3629 0.5465 0.6225 0.6886 0.7353 0.7793]
```

## 5 · Test what survives on a different trajectory

The two variance fractions have **different denominators**. One Å of displacement can change many distances at once. Compare both reconstructions on the same physical measurement, the C5–C6 length. For Cartesian PCA we first reconstruct the atoms and then measure the length. For distance PCA we read the reconstructed distance directly. An arbitrary reconstructed list of 66 distances need not embed in three-dimensional space.

For Cartesian coordinates we also report the square root of the mean squared displacement per atom. Without another alignment this directly measures truncation in our original reference frame. No electronic states or gaps entered either PCA.

```python
k56, = np.flatnonzero((ii==5)&(jj==4))
def recover(q):
    return (mu + T[:,:q] @ Vt[:q]).reshape(A.shape)

records = []
for q in (1,2,5,10,20):
    pred = recover(q)
    cart_length = np.linalg.norm(pred[:,5]-pred[:,4],axis=1)
    pair_length = dmu[k56] + DT[:,:q] @ DVt[:q,k56]
    for split in ("train","validation","test"):
        m = frames.split.eq(split).to_numpy()
        rms = np.sqrt(np.sum((pred[m]-A[m])**2,axis=-1).mean())
        records.append([split,q,f[:q].sum(),dfraction[:q].sum(),rms,
                        abs(cart_length[m]-bond[m]).mean(),abs(pair_length[m]-bond[m]).mean()])

report = pd.DataFrame(records,columns=["split","q","cart_fraction","pair_fraction",
                                      "rms_atom_A","cart_r56_mae_A","pair_r56_mae_A"])
print(report.round(5).to_string(index=False))
report.to_csv(out/"C02-variance.csv",index=False)
projection = frames[["traj","step","time_fs","split"]].assign(
    pc1_A=T[:,0],pc2_A=T[:,1],pair_pc1_A=DT[:,0],pair_pc2_A=DT[:,1],
    r56_A=bond,h6_A=height,phi11_deg=np.degrees(phi),phi12_deg=np.degrees(psi))
projection.to_csv(out/"C02-projection.csv",index=False)
```

```text
     split  q  cart_fraction  pair_fraction  rms_atom_A  cart_r56_mae_A  pair_r56_mae_A
     train  1        0.15974        0.36293     0.23465         0.10401         0.09333
validation  1        0.15974        0.36293     0.24191         0.10292         0.09489
      test  1        0.15974        0.36293     0.23626         0.10043         0.09023
     train  2        0.30648        0.54649     0.21317         0.09795         0.09201
validation  2        0.30648        0.54649     0.21646         0.09896         0.09293
      test  2        0.30648        0.54649     0.21518         0.09622         0.08727
     train  5        0.59358        0.73533     0.16319         0.09054         0.05437
validation  5        0.59358        0.73533     0.16940         0.09197         0.05718
      test  5        0.59358        0.73533     0.16760         0.08674         0.05334
     train 10        0.79465        0.90301     0.11600         0.08781         0.03681
validation 10        0.79465        0.90301     0.12133         0.08945         0.03854
      test 10        0.79465        0.90301     0.11635         0.08506         0.03394
     train 20        0.96872        0.99070     0.04527         0.04350         0.00402
validation 20        0.96872        0.99070     0.04721         0.04447         0.00348
      test 20        0.96872        0.99070     0.04570         0.03946         0.00374
```

## 6 · Read a motion back from the eigenvector

Reshape the 36 loadings into twelve displacement vectors $v_a$. Since $\sum_a\Vert v_a\Vert ^2=1$, the sum over H11 and H12 is their fraction of the squared loading. This measures amplitude in our unweighted metric. It is sensitive to hydrogen motion. To ask about mass-weighted displacements instead, multiply each atomic block by the square root of its mass before PCA and undo those factors when drawing the mode.

Compare correlations against the physical coordinates and the views below. A low linear correlation can hide a folded or periodic relation. PCA orders **variance**, with no dynamical equations or time ordering. Its vectors are neither vibrational eigenvectors nor necessarily the slowest collective motions.

```python
motion = Vt[:2].reshape(2,12,3)
share = (motion**2).sum(axis=2)
np.testing.assert_allclose(share.sum(axis=1),1)
print("H11 + H12 share",share[:,10:].sum(axis=1).round(3))
probe = np.column_stack((T[:,:2],bond,height,np.cos(phi),np.sin(phi)))
corr = np.corrcoef(probe[fit].T)[:2,2:]
print(pd.DataFrame(corr,index=["PC1","PC2"],columns=["r56","h6","cos φ","sin φ"]).round(3))

fig,ax = plt.subplots(1,3,figsize=(11,3.2),layout="constrained")
for axis,scores,c,title,label in zip(ax[:2],[T,DT],[height,bond],
        ["Ring-aligned Cartesian","Pair distances"],["C6 height (Å)","C5–C6 (Å)"]):
    points = axis.scatter(*scores[fit,:2].T,c=c[fit],s=4,cmap="coolwarm",alpha=.65)
    axis.set(title=title,xlabel="PC1 (Å)",ylabel="PC2 (Å)")
    fig.colorbar(points,ax=axis,label=label,shrink=.86)
ax[2].bar(np.arange(1,13)-.17,share[0],.34,color=teal,label="PC1")
ax[2].bar(np.arange(1,13)+.17,share[1],.34,color=orange,label="PC2")
ax[2].set(title="Atomic contributions",xlabel="Atom number",ylabel="Squared loading",xticks=[1,3,5,7,9,11])
ax[2].legend()
plt.show()
```

```text
H11 + H12 share [0.983 0.122]
```

```text
       r56     h6  cos φ  sin φ
PC1  0.031  0.151 -0.165 -0.708
PC2 -0.320 -0.079 -0.052 -0.083
```

![C02-motion · result 1](figures/C02-motion-1.png)

## 7 · Follow one unseen molecule

The dark blue path is one held-out run. Its orange marker, time trace and structure refer to the same stored frame. Compare the solid bonds with the dashed PCA reconstruction. Increase the number of components while holding time fixed, or rotate the view to inspect the out-of-plane direction. The marker stays in the original two-dimensional projection even as reconstruction improves.

```python
edges = [(0,1),(1,2),(2,3),(3,4),(4,0),(4,5),(5,10),(5,11)]+[(i,i+6) for i in range(4)]
test_ids = sorted(frames.loc[frames.split=="test","traj"].unique().tolist())
def follow(trajectory=test_ids[0],time=30,components=2,azimuth=-65):
    path = np.flatnonzero(frames.traj==trajectory)
    k = path[np.argmin(abs(frames.time_fs.to_numpy()[path]-time))]
    est = (mu + T[k,:components] @ Vt[:components]).reshape(12,3)
    fig = plt.figure(figsize=(11,3.5),layout="constrained")
    ax = fig.add_subplot(131)
    ax.scatter(*T[fit,:2].T,s=2,alpha=.13,color=teal)
    ax.plot(*T[path,:2].T,lw=1,color=ink)
    ax.scatter(*T[k,:2],s=55,color=orange,zorder=4)
    ax.set(xlabel="PC1 (Å)",ylabel="PC2 (Å)",title=f"TRAJ{trajectory} · projection")
    ax = fig.add_subplot(132)
    ax.plot(frames.time_fs.iloc[path],frames.gap_eV.iloc[path],color=ink)
    ax.scatter(frames.time_fs.iloc[k],frames.gap_eV.iloc[k],color=orange,zorder=4)
    ax.set(xlabel="Time (fs)",ylabel="Gap (eV)",title=f"{frames.time_fs.iloc[k]:.1f} fs · C5–C6 {bond[k]:.3f} Å")
    ax = fig.add_subplot(133,projection="3d")
    for x,c,style in [(est,orange,"--"),(A[k],ink,"-")]:
        for i,j in edges:
            ax.plot(*x[[i,j]].T,color=c,ls=style,lw=1.7)
    ax.scatter(*A[k].T,s=[40]*6+[19]*6,c=[ink]*5+[teal]+["#a7b4be"]*6)
    ax.set_aspect("equal")
    ax.view_init(25,azimuth)
    ax.set_axis_off()
    err = np.sqrt(np.sum((est-A[k])**2)/12)
    ax.set_title(f"{components} PCs · RMS {err:.3f} Å")
    plt.show()

follow()
```

![C02-motion · result 2](figures/C02-motion-2.png)

```python
controls = widgets.interactive(follow,
    trajectory=widgets.Dropdown(options=test_ids,description="Trajectory"),
    time=widgets.IntSlider(min=0,max=60,value=30,description="Time (fs)",continuous_update=False),
    components=widgets.Dropdown(options=[1,2,5,10,20,36],value=2,description="PCs"),
    azimuth=widgets.IntSlider(min=-180,max=180,value=-65,step=5,description="View (°)",continuous_update=False))
display(controls)
```

## 8 · What would transfer to another photochemical system?

On the 120 training trajectories **98.3% of the first Cartesian component's squared loading resides on H11 and H12**. Its training correlation with the sine of the H11 torsion is about −0.71 and its correlation with C5–C6 length is only 0.03. That component emphasizes the moving end of the molecule. It cannot tell us by itself whether the bond has stretched.

Two axes retain 30.6% of the Cartesian variance and 54.6% of the distance variance. On 40 held-out trajectories, the corresponding C5–C6 mean absolute errors remain 0.096 and 0.087 Å. Even with ten Cartesian axes the error is 0.085 Å, compared with 0.034 Å from ten distance axes. A simple reason to keep the bond as a separate coordinate is that we can measure it exactly on every recorded structure. PCA optimizes global squared reconstruction error and can afford to sacrifice a chemically important displacement on a small subset of atoms.

These are frame averages on this archive. A claimed improvement across simulation protocols would need a new evaluation, preferably with trajectory-level uncertainty and an independently generated ensemble.

For a new molecule, start by defining the observables the compression must preserve. A proton transfer coordinate requires errors on donor and acceptor distances, while a ring-opening problem calls for a breaking bond and relevant dihedrals. Keep a physically stable alignment group, preserve the fitted mean and axes, and check entire new trajectories. If individual runs have very different durations, decide whether each frame or each trajectory should have equal total weight.

The next study asks how much of a proposed structural grouping depends on these choices. For more on covariance, scaling and PCA see the [2022 methods primer](https://doi.org/10.1038/s43586-022-00184-w). The [ULaMDyn paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774233/) puts geometric descriptors in the wider context of excited-state dynamics.

[Previous · Read Newton-X](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.md) · [Next · Structural motifs](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.md)
