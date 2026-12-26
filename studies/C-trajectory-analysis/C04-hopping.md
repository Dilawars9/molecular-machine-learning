# C04 · What happens at a surface hop?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.md) · [Part C](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/README.md)

Fulvene loses much of its excited population in the first 10 fs. A second look at 20 fs shows more molecules on the excited surface again. Did those molecules stay excited the whole time? What did their structures look like when they switched? Even for this tiny molecule, answering either question requires tracking the same nuclei through time.

We will reconstruct the population change from individual switches, connect the three structural regions in [do Casal et al., Eq. 19 and Fig. 7](https://ore.eu/article/view/49) to the actual trajectories, and measure how much the results change when each molecule contributes only its first downward switch. This is a retrospective analysis of all 200 paths in the [fulvene `adjnac` ensemble](https://doi.org/10.6084/m9.figshare.14446998.v1). No predictor is trained here.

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

## 1 · Establish which state we are counting

At nuclear step $k$ trajectory $i$ has position $R_{ik}$, an active surface and a propagated electronic wavefunction. Write the latter in an orthonormal basis of adiabatic states at that geometry. The expansion determines the expectation value of the projector onto the second state.

$$
|\Psi\rangle = c_0|\phi_0\rangle + c_1|\phi_1\rangle.
$$

$$
q_{ik} = \langle\Psi|\phi_1\rangle\langle\phi_1|\Psi\rangle
= |c_1|^2 = (\mathrm{Re}(c_1))^2 + (\mathrm{Im}(c_1))^2.
$$

The other quantity is binary. Let $a_{ik}$ be one if the active surface **after** processing the current cycle is S₁ and zero if it is S₀. Each classical trajectory feels one active surface at a time. Individual $q_{ik}$ can be fractional even during a switch. [Tully's fewest-switches construction](https://doi.org/10.1063/1.459170) motivates comparing these two ways of tracking the ensemble. Finite sampling, decoherence, unsuccessful transitions and the precise output time convention can influence their agreement. A difference by itself cannot isolate any one of those effects.

Here Newton-X numbers S₀ and S₁ as 1 and 2. The shared loader uses 0 and 1. `pre` is the state in the `dyn.out` step heading. `mult` counts accepted surface changes in `sh.out` at that cycle. With only two surfaces, every accepted change toggles the state. An even number restores the initial state. We can therefore reconstruct the active surface and independently compare it to the next heading whenever one exists.

```python
traj, step, a, pre, mult = (df[k].to_numpy(int) for k in
                             ["traj","step","state","pre","mult"])
q = coeff[:,1].real**2 + coeff[:,1].imag**2
np.testing.assert_allclose(q,df.p1)
np.testing.assert_allclose((abs(coeff)**2).sum(1),1,atol=1e-6,rtol=0)
np.testing.assert_array_equal((pre+mult)%2,a)
same = traj[1:] == traj[:-1]
assert np.all(np.diff(step)[same] == 1)
np.testing.assert_array_equal(pre[1:][same],a[:-1][same])
assert np.all(pre[step==0] == 1) and np.all(mult[step==0] == 0)
np.testing.assert_array_equal(a!=pre,df.hop)
down, up = np.flatnonzero(a<pre), np.flatnonzero(a>pre)
assert mult.max()==2 and mult.sum()==len(down)+len(up)+2*(mult==2).sum()
print("Accepted changes, net down, net up",mult.sum(),len(down),len(up))
print(df.loc[mult==2,["traj","step","time_fs","pre","state","mult","p1"]].to_string(index=False))
```

```text
Accepted changes, net down, net up 359 273 82
 traj  step  time_fs  pre  state  mult       p1
  196    75      7.5    1      1     2 0.198515
  197    67      6.7    1      1     2 0.861113
```

There are **359 accepted changes**. At two cycles the system switches down and back within a single nuclear step. Counting the rows with any accepted event would give 357. Counting changes between the start and end of each step gives **355 net switches**. These are the 273 downward and 82 upward steps that move the active-state population. Both counts match the h-adjusted column of [Table 2](https://ore.eu/article/view/49). Keep the other two rows for a sensitivity check when counting hopping structures. Their two electronic events share one recorded nuclear geometry.

## 2 · Reconstruct the population by two routes

Write $m_{ik}=1$ when path $i$ has a recorded frame at step $k$ and zero otherwise. The number observed is $n_k=\sum_i m_{ik}$. The two means conditional on having a frame are

$$
\widehat P_A(k)=\frac{\sum_i m_{ik}a_{ik}}{n_k},
\qquad
\widehat P_Q(k)=\frac{\sum_i m_{ik}q_{ik}}{n_k}.
$$

An independent count follows from conservation. For each observed path the increment in the binary indicator is $+1$ on an upward switch, $-1$ on a downward switch, and zero otherwise. Sum these increments over paths. Because a path can end, subtract the number $L_k$ that were excited at their final frame at step $k-1$ and then disappear. With $U_k$ upward and $D_k$ downward net switches at step $k$, the excited count satisfies

$$
A_k=A_{k-1}+U_k-D_k-L_k,
\qquad
A_0=N,\qquad A_k=n_k\widehat P_A(k).
$$

This recurrence assumes no gaps or late entries. We checked step continuity above. A recurrence in the **population curve** can occur whenever upward flux outweighs downward flux while the denominator stays fixed. A distribution of first downward times loses the upward flux entirely.

```python
ids, row = np.unique(traj,return_inverse=True)
row = row.ravel()
N, T = len(ids), step.max()+1
assert N==200 and np.array_equal(traj[step==0],ids)
assert len(np.unique(xyz[step==0].reshape(N,-1),axis=0))==N
def grid(values):
    g = np.full((N,T),np.nan)
    g[row,step] = values
    return g

A, Q = grid(a), grid(q)
seen = np.isfinite(A)
assert np.array_equal(seen,np.isfinite(Q))
n = seen.sum(0)
count = np.nansum(A,axis=0)
loss = np.r_[0, ((A[:,:-1]==1) & ~seen[:,1:]).sum(0)]
U = np.bincount(step[up],minlength=T)
D = np.bincount(step[down],minlength=T)
np.testing.assert_array_equal(count,N+np.cumsum(U-D-loss))
pa, pq = count/n, np.nanmean(Q,axis=0)
t = np.arange(T)/10
np.testing.assert_allclose(df.time_fs,t[step])
first = down[np.unique(traj[down],return_index=True)[1]]
ever_down = np.cumsum(np.bincount(step[first],minlength=T))
accepted_by_20 = np.unique(traj[(step<=200)&(pre==1)&(mult>=1)])
assert len(accepted_by_20)==172 and ever_down[200]==171
print("At 20 fs, active S1 / no net down / returned to S1",
      int(count[200]),N-ever_down[200],int(count[200]-N+ever_down[200]))
print("Last observed times (fs), truncated paths",
      dict(zip(ids[~seen[:,-1]].tolist(),((seen.sum(1)[~seen[:,-1]]-1)/10).tolist())))
```

```text
At 20 fs, active S1 / no net down / returned to S1 77 29 48
Last observed times (fs), truncated paths {3: 57.9, 93: 59.7, 178: 57.6}
```

By 20 fs, 171 paths have recorded a **net** downward switch. `ever_down` counts these paths cumulatively. Counting any accepted downward event gives 172 because TRAJ197 also switched down and back within the 6.7 fs cycle. Of the 77 active on S₁ then, **48 have already been on S₀ at a previous saved frame**. This is why fitting an irreversible exponential to every time point would obscure the rapid return to the excited surface.

Only 197 paths reach 60 fs. At that time we can quote the fraction observed on S₁ and ask how large the fraction in the original cohort could have been if we had continued the three missing paths. Assign every missing path to S₀ for the smallest possible value and to S₁ for the largest.

$$
\frac{A_k}{N} \le P_{\mathrm{cohort}}(k) \le \frac{A_k+N-n_k}{N}.
$$

These are extreme completions of a fixed cohort. A sampling interval for repeating the simulation addresses another source of uncertainty.

## 3 · Resample paths and preserve their histories

Our sampling unit is a Wigner initial condition together with its stochastic history. Each trajectory ID here has a distinct initial geometry. We assume independent draws from the same preparation and dynamics protocol. Geometry uniqueness alone cannot establish statistical independence. If several random seeds shared the same initial condition, resample that family together and decide explicitly how much each family weighs.

In the [nonparametric bootstrap](https://doi.org/10.1214/aos/1176344552) each observed path stands in for a possible draw from the unknown distribution. Draw $N$ times with replacement, assigning each path probability $1/N$. Collect the number of times each ID was drawn into $W_{bi}$ for replicate $b$. The counts sum to $N$ and have a multinomial distribution. The ratio in replicate $b$ becomes

$$
\widehat P_A^{(b)}(k)=
\frac{\sum_i W_{bi}m_{ik}a_{ik}}{\sum_i W_{bi}m_{ik}}.
$$

The same count vector multiplies **all times and both observables**. This retains the pairing within each trajectory. For the difference, $\mathrm{Var}(P_A-P_Q)=\mathrm{Var}(P_A)+\mathrm{Var}(P_Q)-2\mathrm{Cov}(P_A,P_Q)$. Bootstrapping the two independently would discard that covariance. In code, zeroing missing values is valid inside the numerator because their weights in the denominator also vanish.

```python
rng = np.random.default_rng(604)
W = rng.multinomial(N,np.full(N,1/N),size=2000).astype(float)
assert np.all(W.sum(1)==N)
denom = W @ seen.astype(float)
assert denom.min()>0
ba = (W @ np.nan_to_num(A))/denom
bq = (W @ np.nan_to_num(Q))/denom
def interval(x):
    return np.quantile(x,[.025,.975],axis=0)

pop = pd.DataFrame(dict(time_fs=t,n=n,active_count=count.astype(int),
                        down=D,up=U,lost_excited=loss,ever_down=ever_down,
                        cohort_min=count/N,cohort_max=(count+N-n)/N))
for name,mean,rep in [("active",pa,ba),("electronic",pq,bq),("delta",pa-pq,ba-bq)]:
    pop[name] = mean
    pop[name+"_low"],pop[name+"_high"] = interval(rep)
pop.to_csv(out/"C04-populations.csv",index=False,float_format="%.10g")
print(pop.loc[[100,200,400,600],["time_fs","n","active","electronic",
      "delta","delta_low","delta_high"]].round(4).to_string(index=False))
```

```text
 time_fs   n  active  electronic  delta  delta_low  delta_high
    10.0 200  0.3100      0.2785 0.0315    -0.0040      0.0719
    20.0 200  0.3850      0.3839 0.0011    -0.0071      0.0093
    40.0 200  0.1100      0.1091 0.0009    -0.0001      0.0027
    60.0 197  0.0457      0.0430 0.0026     0.0000      0.0073
```

```python
fig, axes = plt.subplots(3,1,figsize=(10,6.5),sharex=True,layout="constrained",
                         gridspec_kw={"height_ratios":[3,1.6,1]})
ax, diff, risk = axes
ax.fill_between(t,pop.active_low,pop.active_high,color=teal,alpha=.18)
ax.plot(t,pa,color=teal,lw=2,label="Active S₁ · pointwise 95% interval")
ax.plot(t,pq,color=orange,ls="--",label="Mean electronic S₁ weight")
ax.set(ylabel="Fraction",title="Fulvene  ·  200 initial conditions")
ax.legend(frameon=False)
diff.fill_between(t,pop.delta_low,pop.delta_high,color=ink,alpha=.15)
diff.plot(t,pa-pq,color=ink)
diff.axhline(0,color="0.5",lw=.8)
diff.set_ylabel("Active − electronic")
risk.step(t,n,where="post",color=ink)
risk.set(xlabel="Time after excitation (fs)",ylabel="Observed",yticks=[197,200],xlim=(0,60))
plt.show()
```

![C04-hopping · result 1](figures/C04-hopping-1.png)

At 10 fs, the active fraction is 31.0% and the mean electronic weight is 27.85%. The paired interval for their difference spans approximately −0.4 to +7.2 percentage points. These data do not resolve a systematic discrepancy at that time.

The envelopes use the 2.5th and 97.5th percentiles at each time. A 95% pointwise interval does not guarantee simultaneous coverage of the whole curve. A narrow band in a region with few transitions may also reflect the limited outcomes available to resample.

At 20 fs the active fraction is **38.5%**. At 60 fs it is **9/197 ≈ 4.57%** among observed paths. For the full cohort, the endpoint bounds are 4.5% to 6.0%. [Table 1, h-adjusted column](https://barbatti.org/wp-content/uploads/2021/07/p158_casal_tdba_openreseurope_2021.pdf#page=10) gives 34 ± 6% and 3 ± 3% at those two times. Our estimates fall inside the reported intervals and differ from their centers. Even the smallest final fraction under our convention exceeds the published central value. Truncation alone cannot explain the difference. These are checks on the same data with explicit state and time conventions, so agreement within error bars is a scale check and cannot serve as independent validation.

## 4 · Locate the switching geometries on the crossing seam map

C03 looked for similar structures without knowing the transition times. Now select structures by a dynamical event and describe them with the paper's geometric coordinates. Fulvene's exocyclic carbon C6 carries H11 and H12. C5 connects it to C1 and C4 in the ring. The exocyclic length is $r=\Vert R_6-R_5\Vert $. A single dihedral can be sensitive to local bending, so we will reproduce the four-angle construction of [Eq. 19](https://barbatti.org/wp-content/uploads/2021/07/p158_casal_tdba_openreseurope_2021.pdf#page=12).

Let $e$ be the unit vector along C5 to C6. For a ring neighbor $j$ and hydrogen $h$, form the plane normals $u=e \times (R_j-R_5)$ and $v=e \times (R_h-R_6)$. Their cross product has magnitude $\Vert u\Vert \Vert v\Vert \sin\alpha$ and their dot product is $\Vert u\Vert \Vert v\Vert \cos\alpha$. Feeding both to the two-argument arctangent cancels the common factor and preserves the distinction between a cis and trans pair.

$$
\alpha_{jh}=\frac{180}{\pi}\mathrm{atan2}(\Vert u\times v\Vert ,u\cdot v),
\qquad
\phi=\frac{\alpha_{1,11}+\alpha_{4,12}+
(180-\alpha_{1,12})+(180-\alpha_{4,11})}{4}.
$$

Here the angles are in degrees. Check the initial cis/trans assignments against the actual structures. Keep them fixed as the CH₂ group rotates. Folding every angle separately to the nearest planar value could relabel a hydrogen halfway through a twist.

```python
length = np.linalg.norm(xyz[:,5]-xyz[:,4],axis=1)
e = (xyz[:,5]-xyz[:,4])/length[:,None]
def dihedral(j,h):
    # j and h use one-based atom numbers in the equation
    u = np.cross(e,xyz[:,j-1]-xyz[:,4])
    v = np.cross(e,xyz[:,h-1]-xyz[:,5])
    assert min(np.linalg.norm(x,axis=1).min() for x in [u,v])>1e-8
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),
                                 (u*v).sum(1)))

angles = np.column_stack([dihedral(1,11),dihedral(4,12),
                          dihedral(1,12),dihedral(4,11)])
print("Mean initial angles, two cis then two trans (degrees)",
      angles[step==0].mean(0).round(2))
assert (angles[step==0,:2]<90).all() and (angles[step==0,2:]>90).all()
phi = (angles[:,:2].sum(1)+(180-angles[:,2:]).sum(1))/4
region = np.where(phi<30,"planar",np.where(length>=1.55,"stretched","shrunk"))
all_down = np.sort(np.r_[down,np.flatnonzero(mult==2)])
assert np.all(pre[mult==2]==1)
for label,idx in [("Net downward",down),("First net downward",first),
                  ("Every downward change",all_down)]:
    numbers = [int((region[idx]==name).sum()) for name in ["planar","stretched","shrunk"]]
    print(label,len(idx),numbers,"percent",np.round(np.array(numbers)*100/len(idx),2))
early = down[step[down]<200]
for name,x in [("Mean torsion (deg)",phi),("Length (Å)",length)]:
    print(name,"first 20 fs, mean and sample SD",x[early].mean().round(4),
          x[early].std(ddof=1).round(4))
```

```text
Mean initial angles, two cis then two trans (degrees) [  8.22   8.73 172.35 172.3 ]
Net downward 273 [238, 19, 16] percent [87.18  6.96  5.86]
First net downward 199 [190, 6, 3] percent [95.48  3.02  1.51]
Every downward change 275 [240, 19, 16] percent [87.27  6.91  5.82]
Mean torsion (deg) first 20 fs, mean and sample SD 13.4686 6.8025
Length (Å) first 20 fs, mean and sample SD 1.5658 0.0468
```

We use the boundaries in the **Fig. 7 caption**. An angle below 30° is planar. The remaining geometries are twisted and are separated at 1.55 Å, including equality on the stretched side. The paper uses these regions for reporting. Assigning distinct reaction channels would require further evidence. A hopping geometry can have a nonzero gap. Calling it a conical intersection would require evidence of degeneracy.

The 273 net downward switches include **238 planar, 19 twisted-stretched and 16 twisted-shrunk** structures. Their percentages are about 87, 7 and 6, near the paper's 87, 6 and 7. In the first 20 fs the average twist is 13.47° and the average bond length is 1.566 Å, compared with about 13° and 1.58 Å in the paper. Including the two within-step returns adds two planar downward events and barely shifts the percentages. The printed standard deviations describe the spread of individual structures. They do not give the uncertainty of the mean.

```python
gap = df.gap_eV.to_numpy()
def event_map(axis,indices):
    points = axis.scatter(length[indices],phi[indices],c=t[step[indices]],
                          s=21,cmap="viridis",vmin=0,vmax=60,alpha=.85)
    axis.axhline(30,ls="--",color=ink,lw=.9)
    axis.plot([1.55]*2,[30,95],ls="--",color=ink,lw=.9)
    axis.set(xlabel="C5–C6 distance (Å)",ylabel="Mean twist (degrees)",
             ylim=(-2,max(95,phi[indices].max()+2)))
    return points

fig, axes = plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True,layout="constrained")
for axis,sel,label in zip(axes,[first,down],["First per path","All net downward"]):
    points = event_map(axis,sel)
    axis.set_title(f"{label}  ·  {len(sel)} structures")
fig.colorbar(points,ax=axes,label="Time after excitation (fs)")
plt.show()
```

![C04-hopping · result 2](figures/C04-hopping-2.png)

## 5 · Choose which events should carry more weight

Of the 200 trajectories, 199 contribute at least one net downward event. Among the first downward events, 190 are planar. Subtraction gives $238-190=48$ planar structures among the 74 later downward events. Their fraction falls from roughly **95% to 65%**. The first-versus-later comparison mixes elapsed time with history. Later switches are possible only on paths that return to S₁.

Let $K_i$ be the observed number of downward events on path $i$, and $b_{ij}$ be a property of event $j$, for example the indicator of a planar geometry. Three summaries answer three distinct questions.

* Choose a recorded event uniformly. A path with four events enters four times. The estimate is $\sum_{ij} b_{ij}/\sum_i K_i$.
* Choose a path uniformly among those with an event, then an event uniformly on that path. Average the per-path means $\sum_j b_{ij}/K_i$ over paths with $K_i$ positive.
* Choose the first event on each contributing path. Average $b_{i1}$ over those paths.

If the per-path mean correlates with $K_i$, the first two conventions disagree. Keep all events from a given path together in each bootstrap draw. Even the paths without a downward switch belong in the original population from which we resample.

```python
owner = row[down]
K = np.bincount(owner,minlength=N)
planar = (region[down]=="planar").astype(float)
per_path = np.bincount(owner,weights=planar,minlength=N)
mean_by_path = np.divide(per_path,K,out=np.zeros(N),where=K>0)
print("IDs with 0, 1, … downward events",np.bincount(K))
print("Planar fraction by event / by path / first event",
      np.round([planar.mean(),mean_by_path[K>0].mean(),(region[first]=="planar").mean()],4))
assert np.all(W@K>0)
print("Planar fraction, by event, 95% interval",interval((W@per_path)/(W@K)).round(4))
```

```text
IDs with 0, 1, … downward events [  1 133  59   6   1]
Planar fraction by event / by path / first event [0.8718 0.9028 0.9548]
Planar fraction, by event, 95% interval [0.8293 0.9126]
```

## 6 · Shift the origin from excitation to the downward switch

Two molecules can approach a small gap at different absolute times. Align their clocks by subtracting each event time. If $k_{ij}$ is the frame of a downward event, offset $\ell$ corresponds to $0.1\ell$ fs relative to it. For the event-weighted mean gap, sum the gaps within each trajectory first.

$$
G_i(\ell)=\sum_{j=1}^{K_i} g_{i,k_{ij}+\ell},
\qquad
\widehat g^{(b)}(\ell)
=\frac{\sum_i W_{bi}G_i(\ell)}{\sum_i W_{bi}K_i}.
$$

The same denominator at every lag is justified here by checking full coverage from −4 to +4 fs. Negative NumPy indices would silently wrap to the end of the array. Positive offsets can spill into the next molecule even if the array index is valid. Check both the ID and step before gathering values. For wider windows, use the intersection of complete windows or a lag-specific denominator and publish the changing event count.

```python
offsets = np.arange(-40,41)
lag_fs = offsets/10
idx = down[:,None]+offsets
assert idx.min()>=0 and idx.max()<len(df)
assert np.all(traj[idx]==traj[down,None])
assert np.all(step[idx]==step[down,None]+offsets)
assert np.all(a[idx[:,40]]==0)
pos = np.isin(down,first)
profiles = pd.DataFrame(dict(lag_fs=lag_fs,n_events=len(down),n_paths=(K>0).sum()))
series = [("gap_eV",gap,"S₁ − S₀ (eV)"),("length_A",length,"C5–C6 (Å)"),
          ("phi_deg",phi,"Twist (degrees)")]
for key,x,label in series:
    totals = np.zeros((N,len(offsets)))
    np.add.at(totals,owner,x[idx])
    np.testing.assert_allclose(totals.sum(0)/K.sum(),x[idx].mean(0))
    draws = (W@totals)/(W@K)[:,None]
    profiles[key] = x[idx].mean(0)
    profiles[key+"_first"] = x[idx[pos]].mean(0)
    profiles[key+"_low"],profiles[key+"_high"] = interval(draws)
    if key=="gap_eV":
        contrast = draws[:,40]-draws[:,20]
        print("Gap change (0 minus −2 fs) and 95% interval, eV",
              np.round([profiles[key][40]-profiles[key][20],*interval(contrast)],3))
profiles.to_csv(out/"C04-profiles.csv",index=False,float_format="%.10g")

fig, axes = plt.subplots(1,3,figsize=(11.6,3.8),layout="constrained")
for axis,(key,x,label) in zip(axes,series):
    axis.fill_between(lag_fs,profiles[key+"_low"],profiles[key+"_high"],color=teal,alpha=.2)
    axis.plot(lag_fs,profiles[key],color=teal,label="All net down")
    axis.plot(lag_fs,profiles[key+"_first"],color=orange,ls="--",label="First only")
    axis.axvline(0,color=ink,lw=.8)
    axis.set(xlabel="Lag from switch (fs)",ylabel=label)
axes[0].legend(frameon=False)
plt.show()
```

```text
Gap change (0 minus −2 fs) and 95% interval, eV [-0.618 -0.659 -0.575]
```

![C04-hopping · result 3](figures/C04-hopping-3.png)

Over the 273 windows the mean gap drops from about 0.897 eV at −2 fs to 0.279 eV at the switch, and rises to 0.929 eV by +2 fs. Meanwhile the average C5–C6 distance continues to grow until +1.2 fs. At zero lag the mean twist is about 18.2° including repeats and 14.4° for first events. Each band summarizes the all-event mean. We compute the two-time contrast **inside each bootstrap draw** before taking its percentiles.

These profiles are conditioned on a successful downward switch. The algorithm is more likely to switch in particular coupling and gap regimes, and some windows include other events. A small mean gap at lag zero cannot establish how often a small gap produces a switch. For that probability, start with all eligible S₁ steps, include steps that stay on S₁ and assign the target event to a prespecified future interval.

## 7 · Follow one structure through the event

The static example selects the largest twist among net downward events. This deliberately extreme structure shows what an ensemble mean hides. In Colab, change the event number to select a switch in trajectory and step order. Move **Lag** by ten ticks to follow one femtosecond. The left panel displays the actual coordinates centered on the carbon skeleton. On the map, the open circle stays fixed at the hop while the orange point follows the selected frame. The right panel keeps the time window fixed.

The export stores one row per net downward event. Join on `traj` and `step` to compare any of these structures with a cluster assignment from C03. If the clustering used a coarser stride, project the event geometry with the same fitted transformations before assigning it. Rounding to the nearest sampled time can replace a near-degenerate geometry by one with a much larger gap.

```python
events = df.iloc[down][["traj","step","time_fs","pre","state","gap_eV","p1"]].copy()
events.insert(0,"event",np.arange(1,len(down)+1))
events = events.assign(first_net_down=pos,length_A=length[down],phi_deg=phi[down],
                       region=region[down],path_events=K[owner])
events.to_csv(out/"C04-events.csv",index=False,float_format="%.10g")
extreme = int(phi[down].argmax()+1)
bonds = [(0,1),(1,2),(2,3),(3,4),(4,0),(4,5),
         (0,6),(1,7),(2,8),(3,9),(5,10),(5,11)]
def inspect_event(event=1,lag=0):
    path = idx[event-1]
    center, frame = path[40],path[lag+40]
    coords = xyz[frame]-xyz[frame,:6].mean(0)
    fig = plt.figure(figsize=(12,4.4),layout="constrained")
    mol = fig.add_subplot(131,projection="3d")
    axis = fig.add_subplot(132)
    trace = fig.add_subplot(133)
    for i,j in bonds:
        mol.plot(*coords[[i,j]].T,color=orange if (i,j)==(4,5) else ink,lw=2)
    mol.scatter(*coords[:6].T,s=105,color=ink,depthshade=False)
    mol.scatter(*coords[6:].T,s=55,color="#e2e6ea",edgecolors=ink,depthshade=False)
    mol.view_init(elev=30,azim=-52)
    mol.set_box_aspect([1,1,1],zoom=1.25)
    mol.set(xlim=(-3.7,3.7),ylim=(-3.7,3.7),zlim=(-3.7,3.7))
    mol.set_axis_off()
    mol.set_title(f"Frame {step[frame]}  ·  S{a[frame]} active")
    event_map(axis,down)
    axis.plot(length[path],phi[path],color=ink,lw=1.2)
    axis.scatter(length[center],phi[center],s=140,facecolor="none",edgecolor=ink,lw=2)
    axis.scatter(length[frame],phi[frame],color=orange,s=50,zorder=4)
    axis.set_title(f"{length[frame]:.3f} Å  ·  {phi[frame]:.1f}°")
    trace.plot(lag_fs,gap[path],color=ink,lw=2)
    trace.axvline(0,color="0.5",ls="--")
    trace.scatter(lag/10,gap[frame],color=orange,zorder=3,s=50)
    trace.set(xlabel="Lag from switch (fs)",ylabel="S₁ − S₀ (eV)",
              title=f"Gap at frame  ·  {gap[frame]:.3f} eV")
    fig.suptitle(f"Event {event}  ·  TRAJ{traj[frame]}  ·  switched at "
                 f"{t[step[center]]:.1f} fs  ·  viewing {t[step[frame]]:.1f} fs")
    plt.show()
inspect_event(extreme)
```

![C04-hopping · result 4](figures/C04-hopping-4.png)

```python
controls = widgets.interactive(inspect_event,
    event=widgets.IntSlider(min=1,max=len(down),value=extreme,
                            description="Event",continuous_update=False),
    lag=widgets.IntSlider(min=-40,max=40,value=0,description="Lag (ticks)",
                          continuous_update=False))
display(controls)
```

**Reading the example.** Event 270 on TRAJ197 occurs at 42.6 fs, with a 75.1° twist and a 1.438 Å bond. It lands in the twisted-shrunk region. This trajectory also had one of the two early double changes. A single flag for whether the path ever switched conceals both the immediate return at 6.7 fs and the later strongly twisted structure.

## 8 · What transfers to another simulation

The population, the switching geometry distribution and the conditional profile use the same records with different weights. Here the planar fraction rises from 87.2% per event to 90.3% with equal weight per contributing trajectory, then to 95.5% for first net events. That spread is a consequence of the definition. By comparison, the path bootstrap for the event-weighted fraction gives about 82.9% to 91.3%. There is no universal planar yield independent of how repeated visits enter the count.

Before pooling data from another engine, verify state ordering, accepted changes within a saved interval, the time attached to each coefficient vector and any trajectory branching. With three or more states, parity alone cannot recover which surfaces were visited. Use the ordered event log. If the output has amplitudes in a different basis, transform them into the basis of the projector being measured.

The [ULaMDyn fulvene walkthrough](https://www.ulamdyn.com/ulamdyn_walking-through.html) is a useful complementary analysis of hopping structures and C5–C6 distances. Its 50-trajectory example uses a selected subset, and some of its plots combine both switching directions. Match the IDs, stride, event direction and angles before comparing a histogram. The [ULaMDyn article](https://doi.org/10.1039/D4DD00374H) describes how to extend this workflow to other descriptors and clusters.

C05 changes the task to prediction. The event time, classification at the switch and future minimum gap used to interpret these completed histories would all give the model information unavailable at an earlier prediction time. A forecast must start from a fixed observation window and reserve whole trajectories for evaluation.

[Previous · Structural motifs](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.md) · [Next · Early prediction](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.md)
