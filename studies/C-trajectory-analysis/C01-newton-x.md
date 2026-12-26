# C01 · Reading a Newton-X trajectory without losing a hop

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.md) · [Part C](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/README.md)

At 9.30 fs the fulvene trajectory TRAJ133 has **state 2** in the `dyn.out` header. In `en.dat` its active potential equals the energy of **state 1**. Both records are genuine. A careless parser puts the molecule on the wrong surface at exactly the geometry we want to study.

We will settle this disagreement on the printed lines, build a table with one primary key per nuclear frame, reconstruct electronic weights and kinetic energy, then audit the entire ensemble. The last figure lets you move a cursor through the actual geometry, gap and electronic record together.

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

## 1 · What was propagated?

The system is fulvene, C₆H₆. [do Casal and co-workers](https://ore.eu/article/view/49) compared choices of nonadiabatic coupling and velocity adjustment. We use only the reference arm of their [archived simulations](https://doi.org/10.6084/m9.figshare.14446998.v1). Newton-X 2.2 build 15 ran decoherence-corrected fewest-switches surface hopping with two-state averaged CAS(6,6)/6-31G* energies from COLUMBUS. Velocities were adjusted along the coupling vector. Initial conditions came from harmonic Wigner sampling with an excitation window of 4.00 ± 0.34 eV. The reported sample is conditional on this preparation. Mixing in the other protocols would change the physical question, and could put related starts into different splits.

At each nuclear configuration $R$, take orthonormal adiabatic electronic states $\Phi_j(R)$ of energy $E_j(R)$. Along a classical path write

$$
\Psi(t)=\sum_{j=0}^{1} c_j(t)\Phi_j(R(t)).
$$

Insert this expansion into the time-dependent Schrödinger equation. Differentiation acts on both the coefficient and the moving basis. Project on state $i$ and use orthonormality. With $d_{ij}=\langle\Phi_i\mid\nabla_R\Phi_j\rangle$ the result in atomic units is

$$
\mathrm{i}\dot c_i=E_i c_i-\mathrm{i}\sum_j c_j \dot R\cdot d_{ij}.
$$

The dot product explains why identical geometries traversed at different velocities can have different futures. In a fixed electronic phase convention a change in $|c_i|^2$ contains interference between amplitudes. The eigenvalue contributes a phase which cancels in the instantaneous derivative of the squared modulus. For the unitary part of the propagation,

$$
\frac{d |c_i|^2}{dt} =
2\mathrm{Re}(c_i^\ast\dot c_i)
=-2\mathrm{Re}\left[c_i^\ast\sum_j c_j \dot R\cdot d_{ij}\right].
$$

A decoherence correction can further modify these coefficients. The printed amplitudes let us measure weights. They do not give a continuous history of all electronic substeps. The classical motion instead uses one active surface $a$ at a time, $M_A\ddot R_A=-\nabla_A E_a$. A stochastic switch changes that discrete index. A trajectory therefore has at least three different time series worth retaining, its geometry, the active surface and the complex coefficients.

## 2 · Inspect the bytes before choosing columns

Here are three consecutive steps of one published trajectory. The short excerpts preserve original lines. The [complete extraction program](https://github.com/Dilawars9/molecular-machine-learning/blob/main/tools/fulvene.py) performs the same checks on all 200 directories, also matching reported hopping times against `nx.log`. Begin by looking at one real header, two atoms, two coefficients and the matching energy lines.

```python
import re
dyn = fetch("dyn.txt","764060a3e0eb1e9de99c65c5e3cc1bf12b70ae6747f2ebc1e6e715f498d5a8e5").decode()
en = fetch("en.txt","6c16729c5131f1918f0f2d71d6a3a82975807160e7629ac157e16a7d57497503").decode()
sh = fetch("sh.txt","7c450c0207ce58082ff48eb4b6f5b00ea3b08a99193a1db2c4361f47b196a75e").decode()
blocks = [b for b in re.split(r"(?m)(?=^STEP )",dyn) if b.strip()]
middle = blocks[1].splitlines()
print("\n".join(middle[:6] + [s for s in middle if "Wave function" in s]))
print(en,sh,sep="\n")
```

```text
STEP       93    Molecular dynamics on state  2    TIME =       9.30 fs
Type of dyn. =    2    N. of hoppings =    0    N. of rejec. hoppings =    0

  New geometry:
 C     6.0  -10.66188915    4.18212565    0.10516901   12.00000000
 C     6.0  -10.93464171    1.28047491   -0.11143303   12.00000000
 Wave function state  1:         0.41530974348007        -0.76590909457289
 Wave function state  2:         0.48972273732423        -0.03275234905652
      9.20   -230.581631   -230.577513   -230.577513   -230.486814
      9.30   -230.579251   -230.573935   -230.579251   -230.486789
      9.40   -230.576977   -230.570006   -230.576977   -230.486800

     SURFACE HOPPING! THE SURFACE CHANGES FROM   2 TO   1
     CYCLE COUNT:       93
     POTENTIAL ENERGY VARIATION (eV)       -0.1385031835
```

Read the two indices separately. Newton-X calls the lower electronic state 1 and the upper 2 in these headers. We store $S_0$ as 0 and $S_1$ as 1. The `STEP` index already starts at zero. The `TIME` field here is in femtoseconds. One nuclear step is 0.1 fs. A file line number is a poor time variable, especially with a restart or a different output stride.

A geometry row has an element, a nuclear charge, three coordinates in bohr and a mass. In the unmodified atom ordering C1–C5 form a five-membered ring, C6 is the methylene carbon and H11, H12 are attached to it. For the C5–C6 separation convert the vector difference to Å before taking its norm,

$$
r_{56}=a_0\sqrt{\sum_{\alpha=x,y,z}(R_{5\alpha}-R_{6\alpha})^2},
\qquad a_0=0.529177210903\ \mathring{\mathrm{A}}.
$$

The two columns after the wave function state index are $u_j,v_j$ for $c_j=u_j+\mathrm{i}v_j$. The projection probability follows by multiplying by the complex conjugate, $p_j=u_j^2+v_j^2$. A parser that keeps just the real column can appear correct at the initial condition when the imaginary parts are zero.

```python
def read_block(block):
    match = re.match(r"STEP +(\d+) .*?state +(\d+) +TIME = +([\d.]+)",block)
    step, state_id, fs = match.groups()
    rows = block.split("geometry:",1)[1].strip().splitlines()[:12]
    fields = [line.split() for line in rows]
    assert [f[0] for f in fields] == list("CCCCCCHHHHHH")
    R = np.array([f[2:5] for f in fields], float)
    waves = re.findall(r"Wave function state +(\d+): +(\S+) +(\S+)",block)
    assert [w[0] for w in waves] == ["1","2"]
    c = np.array([complex(float(u),float(v)) for _,u,v in waves])
    return int(step),float(fs),int(state_id)-1,R*bohr_A,c

manual = list(map(read_block,blocks))
energy_lines = np.loadtxt(en.splitlines())
sel = df[(df.traj==133)&df.step.between(92,94)]
for (s,t,a,R,c), energy, frame in zip(manual,energy_lines,sel.itertuples(),strict=True):
    assert (s,t,a)==(frame.step,frame.time_fs,frame.pre)
    np.testing.assert_allclose(energy,[t,frame.E0,frame.E1,frame.active,frame.total],rtol=0,atol=1e-10)
    np.testing.assert_allclose(R,xyz[frame.Index],atol=1e-10,rtol=0)
    np.testing.assert_allclose(c,coeff[frame.Index],atol=1e-12,rtol=0)
    print(f"{s:3d}   {t:.2f} fs   header S{a}   r56 {np.linalg.norm(R[4]-R[5]):.6f} Å"
          f"   p1 {abs(c[1])**2:.6f}   norm² {np.vdot(c,c).real:.9f}")
```

```text
 92   9.20 fs   header S1   r56 1.600947 Å   p1 0.410531   norm² 1.000000000
 93   9.30 fs   header S1   r56 1.601221 Å   p1 0.240901   norm² 1.000000000
 94   9.40 fs   header S0   r56 1.601633 Å   p1 0.146561   norm² 1.000000000
```

## 3 · Reconcile the event with the saved frame

For these two surfaces, the five `en.dat` columns are $t,E_0,E_1,E_a,E_{\mathrm{tot}}$. A direct calculation at 9.30 fs gives

$$
\Delta E = [-230.573935-(-230.579251)]\times 27.211386245988
\simeq 0.144656\ \mathrm{eV}.
$$

The active potential is −230.579251 Hartree. The kinetic energy is $K=E_{\mathrm{tot}}-E_a=0.092462$ Hartree. The active surface is now $S_0$, yet the upper electronic weight is about 0.241. A hop decision is a discrete sample and the coefficient vector need not collapse to a basis vector.

In `sh.out` the direction 2 to 1 occurs on cycle 93. The active surface read from the header is the **incoming** index. The next header at step 94 already reflects the switch. The logged potential variation at the switch and the gap calculated from two printed frame energies have different numerical magnitudes. Keep them separate. The authors integrated 20 electronic substeps of 0.005 fs per 0.1 fs nuclear step with interpolated electronic quantities. Comparing printed endpoint energies with an electronic event need not recover the event value.

For two states an accepted change toggles a bit. If $m_k$ is the number of accepted changes during cycle $k$, then

$$
a_k^{\mathrm{out}}=(a_k^{\mathrm{in}}+m_k)\bmod 2,
\qquad
a_{k+1}^{\mathrm{in}}=a_k^{\mathrm{out}}.
$$

We also expect the next cumulative counter minus the current one to equal $m_k$. The relation uses consecutive records from the **same** trajectory. With three or more states one must replay the ordered source and destination indices. The parity shortcut would be invalid.

```python
old,new,cycle = map(int,re.search(
    r"SURFACE CHANGES FROM +(\d+) TO +(\d+)\s+CYCLE COUNT: +(\d+)",sh).groups())
row = sel[sel.step==cycle].iloc[0]
assert (old-1,new-1)==(row.pre,row.state)
print(sel[["step","time_fs","pre","mult","state","accepted","gap_eV","p1"]].to_string(index=False))
print("Kinetic energy at switch frame (Hartree)",round(row.total-row.active,6))

np.testing.assert_array_equal((df.pre+df.mult)%2,df.state)
np.testing.assert_array_equal(df.state!=df.pre,df.logged)
np.testing.assert_array_equal(np.where(df.state==0,df.E0,df.E1),df.active)
assert np.all(df.total >= df.active) and np.all(df.E1 >= df.E0)
norm2 = np.sum(abs(coeff)**2,axis=1)
assert abs(norm2-1).max()<1e-10
print("Maximum |norm² − 1|",abs(norm2-1).max())
```

```text
 step  time_fs  pre  mult  state  accepted   gap_eV       p1
   92      9.2    1     0      1         0 0.112056 0.410531
   93      9.3    1     1      0         0 0.144656 0.240901
   94      9.4    0     0      0         1 0.189691 0.146561
Kinetic energy at switch frame (Hartree) 0.092462
Maximum |norm² − 1| 1.7763568394002505e-14
```

The potential equality is a cross-check here. If two energies round to the same value, equality cannot select a unique active state. The event record still gives the direction.

### Which kinetic energy can pay for a hop?

This distinction follows from conserving energy at fixed nuclear geometry. Let $M$ be the diagonal nuclear mass matrix in Cartesian coordinates, $p$ the momenta and $h$ a coupling direction. Change the momentum by $\gamma h$. If $\Delta V$ is the *signed* target minus source potential, energy conservation requires

$$
\frac{1}{2}(p+\gamma h)^T M^{-1}(p+\gamma h) - \frac{1}{2}p^TM^{-1}p + \Delta V=0.
$$

Define $A=h^TM^{-1}h$ and $B=h^TM^{-1}p$. The quadratic has two real solutions only when $B^2-2A\Delta V\ge 0$. For nonzero $h$ this requires $\Delta V\le B^2/(2A)$, the kinetic energy projected onto that direction. The right side is bounded by the total kinetic energy by Cauchy–Schwarz. An uphill switch can therefore be frustrated even when total kinetic energy exceeds the gap. A downhill move like the 9.3 fs event releases energy. The archived `sh.out` variation is negative. Here we verify its sign and quantify the difference from the endpoint gap. We have not retained the direction and pre-hop momentum needed to reconstruct the full impulse.

```python
dV = float(re.search(r"VARIATION \(eV\)\s+(\S+)",sh)[1])
assert dV < 0 and row.state==0
print("Signed event change / signed endpoint difference (eV)",dV,round(-row.gap_eV,6))
print("Difference in magnitudes (meV)",round(1000*(row.gap_eV-abs(dV)),3))
launch = df.loc[df.step==0,"gap_eV"]
print("Launch range (eV)",launch.min().round(4),launch.max().round(4))
assert launch.between(3.66,4.34).all()
```

```text
Signed event change / signed endpoint difference (eV) -0.1385031835 -0.144656
Difference in magnitudes (meV) 6.153
Launch range (eV) 3.6632 4.3369
```

## 4 · Establish the time grid and test missing data

The primary key is the pair `(traj, step)`. Repeated keys can mean concatenated restarts. A jump by more than one in this particular archive means an interior gap. A shorter contiguous prefix is a third possibility. Sorting and dropping duplicates first would remove evidence about which continuation is valid. Reject a nonmonotone raw sequence during ingestion, then reconcile restart segments against the original job history. The converter does that rejection before stacking trajectories.

For a nominal run with 600 intervals there are 601 frames including both endpoints. The missing count at the tail is $600-k_{\mathrm{last}}$. We can test the checker by deliberately passing *indices only* with a duplicate and an omission.

```python
def audit_clock(steps):
    d = np.diff(np.asarray(steps, int))
    return int((d<=0).sum()),int(np.maximum(d-1,0).sum())

assert audit_clock([0,1,1,3])==(1,1)
paths = df.groupby("traj",sort=True)
checks = paths.step.apply(audit_clock)
assert set(checks)=={(0,0)} and (paths.step.first()==0).all()
np.testing.assert_allclose(df.step/10,df.time_fs,rtol=0,atol=1e-12)
within = df.step>0
np.testing.assert_array_equal(df.pre[within],paths.state.shift()[within])
np.testing.assert_array_equal(paths.accepted.diff()[within],paths.mult.shift()[within])
assert paths.split.nunique().max()==1 and (paths.pre.first()==1).all()
assert len(np.unique(xyz[df.step==0].reshape(200,-1),axis=0))==200

summary = paths.agg(frames=("step","size"),last_fs=("time_fs","max"),split=("split","first"),
                    changes=("mult","sum"),net_switches=("hop","sum"),rejected=("rejected","max"))
summary["missing_tail"]=601-summary.frames
print(summary[summary.missing_tail>0].to_string())
print("Missing frames",summary.missing_tail.sum(),"out of",200*601)
print("Accepted",df.mult.sum(),"net switches",df.hop.sum(),"recorded rejections",summary.rejected.sum())
print(df.loc[df.mult>1,["traj","step","time_fs","pre","mult","state","logged"]].to_string(index=False))
```

```text
      frames  last_fs       split  changes  net_switches  rejected  missing_tail
traj
3        580     57.9       train        3             3         0            21
93       598     59.7  validation        1             1         0             3
178      577     57.6  validation        1             1         0            24
Missing frames 48 out of 120200
Accepted 359 net switches 355 recorded rejections 0
 traj  step  time_fs  pre  mult  state  logged
  196    75      7.5    1     2      1   False
  197    67      6.7    1     2      1   False
```

The missing 48 frames all occur at the ends of three runs. We cannot infer their future from the last known state. The number at risk at 60 fs is 197. A prediction using a 50 fs endpoint can still include all 200 runs.

Now consider TRAJ196 and TRAJ197. Both start a step on $S_1$, switch down and switch back up within that same step. A frame-to-frame comparison counts zero changes on each such step. This accounts exactly for the four-event difference between the 359 accepted changes in `sh.out` and the 355 cycles in `nx.log` that changed the final surface. Rejections are different. A proposed upward hop can lack sufficient kinetic energy along the adjustment direction. The recorded rejection counters stay zero throughout this ensemble. No rejection statistics can be inferred for other methods from this observation.

## 5 · Measure numerical conservation without subtracting a hop

In a field-free isolated trajectory monitor $E_{\mathrm{tot}}(t)=K(t)+E_{a(t)}(R(t))$. The potential can change abruptly at a switch. Velocity adjustment compensates by changing $K$. Using just the active potential as an energy conservation diagnostic would turn molecular vibration and electronic relaxation into purported integration error.

To compare runs, subtract each trajectory's own initial total and retain the largest absolute deviation. In meV the diagnostic is

$$
D_i=1000\times27.211386245988
\max_k |E_{\mathrm{tot},ik}-E_{\mathrm{tot},i0}|.
$$

A maximum is sensitive to a single excursion. It is neither a signed drift rate nor a measure of electronic-structure accuracy. For a flagged path one would inspect convergence and the steps around the excursion before deciding to exclude it. We keep every observed frame.

```python
delta = (df.total-paths.total.transform("first"))*hartree_eV*1000
summary["max_abs_meV"] = delta.abs().groupby(df.traj).max()
summary.to_csv(out/"C01-audit.csv")
print(summary.max_abs_meV.describe().round(3).to_string())
worst = int(summary.max_abs_meV.idxmax())
print("Largest deviation, TRAJ",worst)
events = df.loc[df.mult>0,["traj","step","time_fs","pre","state","mult","logged","gap_eV"]]
events.to_csv(out/"C01-cycles.csv",index=False)
print("Directions of net changes")
print(df.loc[df.hop].groupby(["pre","state"]).gap_eV.agg(["size","mean","std"]).round(4))

fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.3),layout="constrained")
ax.hist(summary.max_abs_meV,bins=np.linspace(0,36,25),color=teal)
ax.set(title="Peak absolute deviation per path",xlabel="Energy (meV)",ylabel="Trajectories")
for key,color in [(133,ink),(worst,orange)]:
    g = paths.get_group(key)
    bx.plot(g.time_fs,delta.loc[g.index],color=color,label=f"TRAJ{key}")
bx.set(title="Total energy relative to launch",xlabel="Time (fs)",ylabel="Energy change (meV)")
bx.legend(frameon=False)
plt.show()
```

```text
count    200.000
mean       3.260
std        4.943
min        0.517
25%        1.143
50%        1.742
75%        3.000
max       34.531
Largest deviation, TRAJ 195
Directions of net changes
           size    mean     std
pre state
0   1        82  0.5741  0.4172
1   0       273  0.2793  0.2832
```

![C01-newton-x · result 1](figures/C01-newton-x-1.png)

## 6 · Connect the numbers back to the molecule

The ensemble median maximum excursion is about 1.7 meV. TRAJ195 reaches 34.5 meV. Compare that scale with the gap along a selected path, keeping in mind that these quantities describe different errors and cannot be interchanged.

At a chosen time, the upper-left panel follows the gap, the lower-left panel separates the upper-state electronic weight from the active surface, and the right panel shows the corresponding Cartesian coordinates. Fine grey verticals mark accepted event cycles. Orange diamonds mark cycles with two changes. The C5–C6 link is highlighted. Atom numbering matches the archive.

Start with TRAJ133 at 9.3 fs, then inspect TRAJ196 at 7.5 fs. A shorter trajectory is clamped to its last observed frame and the actual time is always displayed. Rotation changes only the camera.

```python
bonds=[(0,1),(1,2),(2,3),(3,4),(4,0),(4,5),(0,6),(1,7),(2,8),(3,9),(5,10),(5,11)]
def view_path(trajectory=133,step=93,azimuth=-65):
    path = paths.get_group(trajectory)
    i = min(step,len(path)-1)
    frame = path.iloc[i]
    R = xyz[frame.name]
    R = R-R[:6].mean(axis=0)
    fig = plt.figure(figsize=(11,5),layout="constrained")
    grid = fig.add_gridspec(2,2,width_ratios=[1.42,1])
    a = fig.add_subplot(grid[0,0])
    b = fig.add_subplot(grid[1,0],sharex=a)
    c = fig.add_subplot(grid[:,1],projection="3d")
    for ax in [a,b]:
        for t in path.loc[path.mult>0,"time_fs"]:
            ax.axvline(t,color="#aebdca",lw=1.4,zorder=0)
        ax.axvline(frame.time_fs,color=orange,ls="--",lw=1.2)
    a.plot(path.time_fs,path.gap_eV,color=teal)
    a.scatter(frame.time_fs,frame.gap_eV,color=orange,zorder=3)
    pair = path[path.mult==2]
    a.scatter(pair.time_fs,pair.gap_eV,marker="D",color=orange,s=50,zorder=4)
    a.set(ylabel="Gap (eV)",title=f"TRAJ{trajectory}  ·  {frame.time_fs:.1f} fs  ·  gap {frame.gap_eV:.3f} eV")
    a.tick_params(labelbottom=False)
    b.plot(path.time_fs,path.p1,color=teal,label="Electronic weight",lw=2)
    b.step(path.time_fs,path.state,color=ink,label="Active index",where="post",lw=1.2)
    b.set(xlabel="Time (fs)",ylabel="Upper state",ylim=(-.1,1.12),xlim=(0,60))
    b.legend(ncol=2,loc="upper center",bbox_to_anchor=(0.5,-.28),frameon=False)
    for j,k in bonds:
        c.plot(*R[[j,k]].T,color=orange if (j,k)==(4,5) else "#718398",lw=2)
    c.scatter(*R[:6].T,color=ink,s=92,depthshade=False)
    c.scatter(*R[6:].T,color="#e5eff2",edgecolors=ink,s=55,depthshade=False)
    for j,r in enumerate(R):
        c.text(*(r+[0,0,.33]),str(j+1),fontsize=9,color=ink)
    c.set(xlim=(-2.7,2.7),ylim=(-2.7,2.7),zlim=(-2.7,2.7))
    c.set_box_aspect((1,1,1),zoom=1.3)
    c.view_init(52,azimuth)
    c.set_axis_off()
    c.set_title(f"S{frame.pre} → S{frame.state}  ·  changes = {frame.mult}\n"
                f"C5–C6  {np.linalg.norm(R[4]-R[5]):.3f} Å")
    plt.show()

view_path()
```

![C01-newton-x · result 2](figures/C01-newton-x-2.png)

```python
controls=widgets.interactive(view_path,
    trajectory=widgets.Dropdown(options=list(range(1,201)),value=133,description="Trajectory"),
    step=widgets.IntSlider(min=0,max=600,value=93,description="Step",continuous_update=False),
    azimuth=widgets.IntSlider(min=-180,max=180,step=5,value=-65,description="View (°)",continuous_update=False))
display(controls)
```

## 7 · Porting the analysis to another calculation

Keep geometry, clock, active surface and coefficient basis as separate pieces of metadata. For a new run, take a short window around an explicit event, reproduce the numbers from original records and only then batch the extraction. A coarser print stride may hide the entire event. With a restart, save a segment ID until both clock and state continuity are established. When you have only saved state indices, describe the observed switches as **net** changes. A coefficient in a diabatic basis needs a basis transformation before it can be interpreted as an adiabatic weight. Relabeling columns alone cannot do that.

The row that should remain independent for model assessment is determined by the scientific question. For these 200 unique starts we assign all frames of the same trajectory together. Branches from a shared parent or paired simulations of the same initial phase-space point require grouping by their common origin. For transfer to a different electronic method, a split within one protocol would only test part of the intended transfer.

[C01-audit.csv](https://github.com/Dilawars9/molecular-machine-learning/blob/main/runs/C01-audit.csv) records how much of each path survived. [C01-cycles.csv](https://github.com/Dilawars9/molecular-machine-learning/blob/main/runs/C01-cycles.csv) contains one row per cycle with an accepted change and the event multiplicity. C02 will ask which of the 36 Cartesian components actually describe deformation.

### Primary sources

- [Tully, Molecular dynamics with electronic transitions (1990)](https://doi.org/10.1063/1.459170) introduces the fewest-switches construction.
- [Barbatti et al., Newton-X Platform](https://doi.org/10.1021/acs.jctc.2c00804) describes the software family. The parsing assumptions above belong specifically to the archived build and output stride.
- [do Casal et al., Fewest switches surface hopping with Baeck-An couplings](https://ore.eu/article/view/49) gives the simulation protocol, three comparison arms, hopping statistics and data license. [Toldo et al., Fulvene DC-FSSH](https://doi.org/10.6084/m9.figshare.14446998.v1) is the original data source.

[Next · Coordinates and PCA](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.md)
