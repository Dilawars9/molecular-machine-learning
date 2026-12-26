# B01 · What counts as a different molecular geometry?

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B01-coordinates.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B01-coordinates.md) · [Part B](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/README.md)

A molecule rotates by 90° in the laboratory. Another stretches its C–O bond by 0.015 Å. A third exchanges the labels on two equivalent hydrogens. A raw Cartesian array can change much more in the first and third cases than in the second, even though only the stretch need change the energy.

In [Part A](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties), one molecule supplied one row. Here we have **441 configurations of formaldehyde and 72 of ethanol**. The connectivity in each scan is constant. A graph-only predictor would give every configuration of the same molecule the same answer. Our first task is to build a useful measure of geometric change.

We will construct actual structures, recover their coordinates from Cartesian positions, reproduce two energies with PySCF and expose a failure at the seam of a torsional scan.

## Start a clean calculation

Choose a CPU runtime in Colab and run the cells in order. All studies work independently. The [calculation records](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) describe both rigid scans. The loader checks the two small files against their SHA-256 hashes. In a local checkout, results go to `runs/`. In Colab they go to the current runtime directory. See [local setup](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md) for the reference versions.

```python
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from urllib.request import urlopen
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable,"-m","pip","install","-q","ipywidgets>=8","pyscf==2.12.1"])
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

## 1 · From nuclear positions to a training label

Arrange atoms as rows of an $N\times3$ matrix $R$. Fixing those positions defines an electronic Hamiltonian. In the Born–Oppenheimer picture, adding the repulsion between the nuclei to the electronic energy gives a scalar potential

$$
V(R)=E_{\mathrm{elec}}(R)+\sum_{A\lt B}\frac{Z_A Z_B}{\lVert R_A-R_B\rVert}.
$$

Use atomic units in this equation. PySCF converts the input Å internally and its molecular SCF kernel already includes nuclear repulsion. Adding that term again would change both the minimum and the slope. We approximate the electronic state with a restricted closed-shell Hartree–Fock determinant in spherical 6-31G*. This modest level of theory keeps the reference calculation easy to repeat. It is inadequate for general bond breaking.

A nonlinear molecule has $3N-6$ internal degrees of freedom after removing three translations and three rotations near a regular configuration. Formaldehyde has six. We will vary only two. Ethanol has 21 and we vary one. A **rigid scan** evaluates prescribed structures. A **constrained relaxation** minimizes over the remaining degrees of freedom at each scan value. An **unconstrained optimization** releases the scan coordinate as well. These procedures can produce different barriers even using the same Hamiltonian.

Choose the same reference structure for every label of a given molecule. With $c=627.509474$ kcal/mol per hartree, our stored label is

$$
E_i=c [V(R_i)-V(R_{\mathrm{ref}})].
$$

The shift cancels when comparing structures of one species. The two zeros belong to different molecules, so comparing their shifted energies to estimate a reaction energy makes no sense. Check the conversion using the published absolute energies. The tiny tolerance allows for rounding in the CSVs.

```python
kcal=627.509474
anchor=df.index[(df.r==1.20)&(df.h==0)].item()
for name,table,zero in [("H2CO",df,anchor),("ethanol",eth,0)]:
    absolute=table.E_hartree.to_numpy()
    np.testing.assert_allclose((absolute-absolute[zero])*kcal,table.E,atol=1e-8,rtol=0)
    print(name,"anchor ID",table.id.iloc[zero],"hartree",absolute[zero])
    print(table.loc[[table.E.idxmin(),table.E.idxmax()]].to_string(index=False))
```

```text
H2CO anchor ID 178 hartree -113.86509843219778
 id     r     h   E_hartree         E  cycles  converged
157 1.185  0.00 -113.865586 -0.305964      11       True
420 1.380 -0.35 -113.812081 33.268826      13       True
ethanol anchor ID 0 hartree -154.0732844804022
 id  phi   E_hartree       E  cycles  converged
  0 -180 -154.073284 0.00000      11       True
 36    0 -154.069845 2.15807      11       True
```

The formaldehyde energy zero is the planar 1.200 Å geometry. The grid contains a lower planar point at 1.185 Å. A negative relative energy is therefore expected. For ethanol the zero is the −180° point. Neither choice requires discovering the global minimum first.

## 2 · Build formaldehyde without coupling the two scan coordinates

Place carbon at the origin. Put the two H atoms at $(-a,b,0)$ and $(-a,-b,0)$ where $a=1.10\cos(58^\circ)$ and $b=1.10\sin(58^\circ)$ in Å. They subtend a 116° angle at C. The oxygen lies at positive x, zero y and signed height $h$. For a prescribed length $r$ the Pythagorean theorem fixes its first coordinate.

$$
R_{\mathrm{O}}=(\sqrt{r^2-h^2},0,h).
$$

Putting the oxygen at $(r,0,h)$ instead would stretch the bond as the oxygen leaves the plane. At $r=1.20$ and $h=0.35$ Å that mistake adds 0.05 Å. A regression could then assign bond stretching energy to a bending displacement.

The inverse map starts from vectors. A bond length is the norm of a difference. For angle ABC let $u=A-B$ and $v=C-B$. Their dot and cross products give the cosine and nonnegative sine components multiplied by the same scale. Thus

$$
\theta=\mathrm{atan2}(\lVert u\times v\rVert,u\cdot v).
$$

To recover signed height in an arbitrary lab frame take the right-handed normal from H1 followed by H2. Dot the displacement from C to O with that unit normal. A collinear CH₂ group would not define a plane.

```python
def formaldehyde(r, h):
    """Return C, O, H, H positions. The oriented hydrogen plane is z=0."""
    if r <= abs(h):
        raise ValueError("Choose a positive C–O length larger than |h|")
    a = np.deg2rad(58.)
    x, y = -1.10*np.cos(a), 1.10*np.sin(a)
    return np.array([[0., 0., 0.], [np.sqrt(r*r-h*h), 0., h],
                     [x, y, 0.], [x, -y, 0.]])

def angle(a,b,c):
    u,v=a-b,c-b
    if min(np.linalg.norm(u),np.linalg.norm(v))<1e-12:
        raise ValueError("Zero bond length")
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v)),u@v))

def recover(R):
    c,o,p,q=R
    normal=np.cross(p-c,q-c)
    length=np.linalg.norm(normal)
    if length<1e-12:
        raise ValueError("No CH2 plane")
    return np.array([np.linalg.norm(o-c),(o-c)@(normal/length)])

geometries=np.stack([formaldehyde(r,h) for r,h in X])
np.testing.assert_allclose([recover(R) for R in geometries],X,atol=1e-12)
R=formaldehyde(1.20,.35)
print("C, O, H1, H2 in Å\n",np.round(R,5))
print("H–C–H angle",angle(R[2],R[0],R[3]))
print("Original and swapped H labels",recover(R),recover(R[[0,1,3,2]]))
```

```text
C, O, H1, H2 in Å
 [[ 0.       0.       0.     ]
 [ 1.14782  0.       0.35   ]
 [-0.58291  0.93285  0.     ]
 [-0.58291 -0.93285  0.     ]]
H–C–H angle 116.00000000000001
Original and swapped H labels [1.2  0.35] [ 1.2  -0.35]
```

Interchanging the H labels reverses the oriented normal. The sign is a convention. For this isolated molecule, reflection through the CH₂ plane at fixed bond length also sends $h$ to $-h$ and leaves the energy unchanged. A directed displacement can still be useful for motion. Keep the sign for a trajectory, and enforce the relevant symmetry for the particular scalar energy.

## 3 · Take out translations and proper rotations

With atoms as rows, a rigid motion has the form $R'=RQ+\mathbf{1}t^\mathsf{T}$ where $Q$ is orthogonal and $\det Q=+1$. Subtracting column means removes translation. Let $A$ be a centered moving geometry and $B$ the centered reference with the same ordered atoms. Minimize the squared residual

$$
\lVert AQ-B\rVert_F^2
=\lVert A\rVert_F^2+\lVert B\rVert_F^2
-2 \mathrm{Tr}(Q^\mathsf{T} A^\mathsf{T} B).
$$

The first two terms do not depend on rotation. Write $A^\mathsf{T}B=U\Sigma V^\mathsf{T}$. By cyclically shifting factors inside the trace, the term we maximize becomes the sum of singular values weighted by the diagonal of $U^\mathsf{T}QV$. Each weight is at most one. If $UV^\mathsf{T}$ is an improper rotation, change the sign associated with the smallest singular value, losing the least possible trace. This gives the [Kabsch alignment](https://doi.org/10.1107/S0567739476001873) for equal atom weights,

$$
Q=U \mathrm{diag}(1,1,\det(UV^\mathsf{T}))V^\mathsf{T}.
$$

RMSD divides the sum of squared Cartesian residuals by the number of **atoms** before taking a square root. A component-wise mean would differ by a factor of $\sqrt{3}$. Use a nonplanar point in this test so reflections and proper rotations are distinguishable.

```python
def rmsd(A,B):
    return np.sqrt(np.mean(np.sum((A-B)**2,axis=1)))

def align(moving,ref):
    a=moving-moving.mean(axis=0)
    b=ref-ref.mean(axis=0)
    U,sv,Vt=np.linalg.svd(a.T@b)
    sign=np.sign(np.linalg.det(U@Vt))
    rot=U@np.diag([1.,1.,sign])@Vt
    assert np.isclose(np.linalg.det(rot),1.)
    return a@rot+ref.mean(axis=0)

turn=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
moved=R@turn+np.array([3.,-2.,1.])
reflected=formaldehyde(1.20,-.35)
print("Raw vs aligned displacement (Å)",rmsd(moved,R),rmsd(align(moved,R),R))
print("Mirror, fixed order (Å)",rmsd(align(reflected,R),R))
swapped=reflected[[0,1,3,2]]
print("Mirror, H exchange allowed (Å)",rmsd(align(swapped,R),R))
np.testing.assert_allclose(align(moved,R),R,atol=1e-12)
np.testing.assert_allclose(align(swapped,R),R,atol=1e-12)
np.testing.assert_allclose(recover(moved),[1.2,.35],atol=1e-12)
```

```text
Raw vs aligned displacement (Å) 3.989203665203166 2.403103717535285e-16
Mirror, fixed order (Å) 0.10005607794699727
Mirror, H exchange allowed (Å) 1.6110277675115694e-16
```

A proper rotation alone leaves a finite mismatch for the mirror with fixed labels. A 180° rotation about x after exchanging the two hydrogens overlays it exactly. For this scalar model we can group those pairs. In time-resolved dynamics, arbitrarily reassigning nuclei at each frame can destroy atom histories or create apparent velocity jumps.

## 4 · Define a signed dihedral and expose its seam

For ethanol take A, B, C, D to be methyl carbon, methylene carbon, oxygen and hydroxyl hydrogen. Let $u$ be the unit vector from B to C. Project A−B and D−C onto the plane perpendicular to $u$.

$$
v=(I-uu^\mathsf{T})(A-B),\qquad
w=(I-uu^\mathsf{T})(D-C).
$$

Now $v\cdot w$ measures the cosine term and $(u\times v)\cdot w$ supplies the signed sine term. Compute the angle with a two-argument arctangent. Looking along B to C, the sign tracks the oriented rotation from the first projected vector to the second. Compare the [IUPAC definition](https://goldbook.iupac.org/terms/view/T06406). The central bond and both projections must have nonzero length.

We fix the C–C axis relative to the C–O bond using the tetrahedral angle $\arccos(-1/3)$. Around a bond with unit axis $u$, choose a perpendicular unit vector $v$. A substituent of length $l$, angle $\theta$ and azimuth $\phi$ from center $P$ sits at

$$
P+l\left[\cos\theta u+\sin\theta\left(\cos\phi v+\sin\phi (u\times v)\right)\right].
$$

This constructs the carbon-bound hydrogens. For the moving O–H bond the polar axis points from O toward C2, with angle 108.5°. The azimuth sign below follows the **C2 to O** axis used to measure torsion. All angles entering NumPy trigonometric functions must be in radians.

```python
def ethanol(phi):
    """C1, C2, O, H(O), two H(C2), three H(C1). C1–C2–O–H in degrees."""
    t = np.arccos(-1/3)
    c1 = 1.52*np.array([np.cos(t), np.sin(t), 0.])
    c2, o = np.zeros(3), np.array([1.43, 0., 0.])
    theta, p = np.deg2rad([108.5, phi])
    oh = o + .96*np.array([-np.cos(theta), np.sin(theta)*np.cos(p),
                           np.sin(theta)*np.sin(p)])
    # Three tetrahedral directions around the outgoing bond axis.
    def hydrogen(center, axis, transverse, angle):
        a = np.deg2rad(angle)
        v = transverse*np.cos(a) + np.cross(axis, transverse)*np.sin(a)
        return center + 1.09*(np.cos(t)*axis + np.sin(t)*v)
    ch2 = [hydrogen(c2, o/1.43, np.array([0., 1., 0.]), a) for a in (120,240)]
    axis = -c1/1.52
    normal = o - (o @ axis)*axis
    normal /= np.linalg.norm(normal)
    ch3 = [hydrogen(c1, axis, normal, a) for a in (60,180,300)]
    return np.array([c1,c2,o,oh,*ch2,*ch3])


def torsion(points):
    """Return the signed dihedral in degrees using the central bond as axis."""
    a,b,c,d = np.asarray(points, float)
    axis = c-b
    if np.linalg.norm(axis) < 1e-12:
        raise ValueError("Zero-length central bond")
    axis /= np.linalg.norm(axis)
    v = (a-b) - ((a-b) @ axis)*axis
    w = (d-c) - ((d-c) @ axis)*axis
    if min(np.linalg.norm(v),np.linalg.norm(w)) < 1e-12:
        raise ValueError("Undefined dihedral for a collinear triple")
    return np.degrees(np.arctan2(np.cross(axis,v) @ w, v @ w))

angles=eth.phi.to_numpy()
measured=np.array([torsion(ethanol(p)[:4]) for p in angles])
def wrap(delta):
    return (np.asarray(delta)+180.)%360.-180.

np.testing.assert_allclose(wrap(measured-angles),0.,atol=1e-10)
np.testing.assert_allclose(ethanol(180),ethanol(-180),atol=1e-12)
print("Requested and measured angles\n",np.c_[angles,measured][::12])
```

```text
Requested and measured angles
 [[-180. -180.]
 [-120. -120.]
 [ -60.  -60.]
 [   0.    0.]
 [  60.   60.]
 [ 120.  120.]]
```

The energy is periodic. A regression operating on raw degrees thinks −179° and 179° differ by 358°. Wrap their difference or encode each angle as a point on the unit circle, $z(\phi)=(\cos\phi,\sin\phi)$. Expand the squared Euclidean distance and apply the cosine subtraction identity.

$$
\lVert z(\phi)-z(\psi)\rVert^2=2-2\cos(\phi-\psi)
=4\sin^2((\phi-\psi)/2).
$$

For small differences the chord length approaches the angular difference in radians. At 180° it saturates at two. Using only cosine would identify opposite signs everywhere. Sine and cosine together preserve direction around the circle.

```python
def unit_circle(degrees):
    a=np.deg2rad(degrees)
    return np.stack([np.cos(a),np.sin(a)],axis=-1)

delta=179-(-179)
print("Raw separation (degrees)",delta)
print("Shortest separation (degrees)",abs(wrap(delta)))
print("Chord",np.linalg.norm(unit_circle(179)-unit_circle(-179)))
mirror=df.pivot(index="r",columns="h",values="E").to_numpy()
assert np.max(abs(mirror-mirror[:,::-1])) < 1e-6
print("Formaldehyde rows before and after folding",len(df),len(df[df.h>=0]))
```

```text
Raw separation (degrees) 358
Shortest separation (degrees) 2.0
Chord 0.03490481287456688
Formaldehyde rows before and after folding 441 231
```

## 5 · Reproduce two labels from their geometries

Read the [SCF guide](https://pyscf.org/user/scf) alongside the [exact driver](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/scans.py). PySCF iterates the occupied orbitals and density to self-consistency. An unconverged row is unusable here even if its energy looks plausible. A converged solution can also need a separate stability check. We compare absolute energies to catch unit and nuclear-repulsion mistakes hidden by subtraction.

```python
from pyscf import gto,scf,lib
if lib.num_threads()>1:
    lib.num_threads(1)

def check_point(symbols,R,record):
    mol=gto.M(atom=list(zip(symbols,R)),basis="6-31g*",unit="Angstrom",
              spin=0,charge=0,cart=False,verbose=0)
    mf=scf.RHF(mol)
    mf.conv_tol=1e-11
    mf.max_cycle=100
    total=mf.kernel()
    assert mf.converged
    assert abs(total-record.E_hartree)<1e-8
    print("ID",int(record.id),"total (hartree)",round(total,10),
          "relative (kcal/mol)",round(record.E,6))

row=df.loc[(df.r==1.20)&(df.h==.35)].iloc[0]
check_point("COHH",formaldehyde(row.r,row.h),row)
row=eth.loc[eth.phi==60].iloc[0]
check_point("CCOHHHHHH",ethanol(row.phi),row)
```

```text
ID 188 total (hartree) -113.8601333131 relative (kcal/mol) 3.115659
```

```text
ID 48 total (hartree) -154.0719953345 relative (kcal/mol) 0.808951
```

## 6 · Move a nucleus and follow its energy

The left panel projects the structure onto a rotated viewing plane. Change the view angle to separate overlapping atoms. The dotted orbit marks the possible hydroxyl hydrogen positions for ethanol. The light lines show connections without bond orders. Each marker is labeled by element. Only the row slider changes the nuclear configuration. On the right the orange marker moves through the **actual single points**. The last ethanol point is followed by a repeat of the first for visual continuity only.

```python
def inspect_scan(molecule="formaldehyde",point=185,view=25):
    angle=np.deg2rad(view)
    # Two orthogonal unit vectors in the viewing plane
    u=np.array([np.cos(angle),np.sin(angle),0.])
    tilt=np.deg2rad(32)
    v=np.array([-np.sin(angle)*np.sin(tilt),np.cos(angle)*np.sin(tilt),np.cos(tilt)])
    projection=np.c_[u,v]
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    if molecule=="formaldehyde":
        row=df.iloc[point]
        positions=formaldehyde(row.r,row.h)@projection
        bonds=[(0,1),(0,2),(0,3)]
        symbols="COHH"
        a.set(xlim=(-1.75,1.75),ylim=(-1.4,1.4))
        a.text(0.,.94,f"C–O {row.r:.3f} Å   ·   h {row.h:+.3f} Å",transform=a.transAxes,color=ink)
        grid=b.contourf(np.unique(df.r),np.unique(df.h),mirror.T,24,cmap="viridis")
        fig.colorbar(grid,ax=b,label="Relative energy (kcal/mol)")
        b.scatter(row.r,row.h,c=orange,edgecolor="white",s=80)
        b.set(xlabel="C–O (Å)",ylabel="O height (Å)",title=f"Rigid cut · {row.E:.3f} kcal/mol")
    else:
        row=eth.iloc[point%len(eth)]
        center=ethanol(0)[:3].mean(axis=0)
        positions=(ethanol(row.phi)-center)@projection
        orbit=np.stack([ethanol(p)[3] for p in range(-180,181,5)])
        a.plot(*((orbit-center)@projection).T,":",color=teal)
        bonds=[(0,1),(1,2),(2,3),(1,4),(1,5),(0,6),(0,7),(0,8)]
        symbols="CCOHHHHHH"
        a.set(xlim=(-2.8,2.8),ylim=(-2.4,2.4))
        b.plot(np.r_[angles,180],np.r_[eth.E,eth.E.iloc[0]],".-",color=teal)
        b.scatter(row.phi,row.E,c=orange,s=80,zorder=4)
        b.set(xlabel="C–C–O–H (degrees)",ylabel="Relative energy (kcal/mol)",
              title=f"Rigid scan · {int(row.phi)}° · {row.E:.3f} kcal/mol")
    for i,j in bonds:
        a.plot(*positions[[i,j]].T,color="#a8b2b9",lw=4,zorder=0)
    for symbol,pos in zip(symbols,positions):
        a.scatter(*pos,s=750 if symbol!="H" else 340,zorder=3,
                  color={"O":orange,"C":ink,"H":"#e2eaf0"}[symbol],edgecolors="white")
        a.text(*pos,symbol,color=ink if symbol=="H" else "white",ha="center",va="center",
               fontsize=10,fontweight="bold",zorder=4)
    a.set_axis_off()
    a.set_aspect("equal")
    a.set_title(f"{molecule.capitalize()} · ID {int(row.id)}")
    plt.show()

inspect_scan()
inspect_scan("ethanol",48)
```

![B01-coordinates · result 1](figures/B01-coordinates-1.png)

![B01-coordinates · result 2](figures/B01-coordinates-2.png)

```python
species=widgets.Dropdown(options=["formaldehyde","ethanol"],description="Molecule")
slider=widgets.IntSlider(value=185,min=0,max=440,continuous_update=False,description="Row ID")
def update_limits(change):
    slider.max=(len(eth) if change["new"]=="ethanol" else len(df))-1
species.observe(update_limits,names="value")
panel=widgets.interactive(inspect_scan,molecule=species,point=slider,
                          view=widgets.IntSlider(min=-180,max=180,value=25,continuous_update=False))
display(panel)
```

The ethanol profile spans about 2.16 kcal/mol. That is the spread of this rigid cut, not a free-energy barrier or a transition-state calculation. At fixed $r$ the two signs of formaldehyde height give the same energy. There are 231 distinct nonnegative grid points. We will use this symmetry to avoid giving a model an identical geometry on both sides of a split.

**Applying this to another molecule.** Start with a transformation that should preserve the label. Perform it on a real input, rebuild the representation and compare. Next find a physical distortion that should change the label. If the features are unchanged, a more elaborate model on those same features will still make identical predictions. For a chiral environment, external field or vector observable, revisit the symmetry before folding coordinates.

[Next · Kernel ridge regression](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.md)
