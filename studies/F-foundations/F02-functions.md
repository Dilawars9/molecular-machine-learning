# F02 · From a physical equation to a learned function

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

Rotate the hydroxyl hydrogen in ethanol through a full turn and the nuclei return to their starting positions. A fitted polynomial can assign the two ends of that turn energies several kcal/mol apart. No extra electronic-structure theory is needed to detect the error. We can rule it out before the first fit.

We will turn twelve PySCF energies into a continuous potential, deliberately build a second potential that matches the first fit at all twelve training angles and follow both to an angle that has never been calculated in the scan. A fresh electronic calculation at 37° will check the energy and the torque separately.

## Start a clean calculation

Use a CPU runtime and run the cells in order. This notebook is independent of the other chapters. Its loader checks each SHA-256 digest before reading the data. A checkout uses local files. Colab uses a pinned public revision and writes results to the session directory. In a checkout, results go to `runs/`. See the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md).

The [rigid scans](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) are PySCF RHF/6-31G* single points.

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

eth = pd.read_csv(BytesIO(fetch("ethanol.csv","be6b07c0461a78b9dd61b67147b1b42264e49a85014b27d51e73b8667c77b10d")))
assert eth.converged.all() and np.isfinite(eth.E).all()
print("NumPy",np.__version__,"pandas",pd.__version__,"scikit-learn",sklearn.__version__)
```

```text
NumPy 2.4.3 pandas 2.3.3 scikit-learn 1.7.2
```

## 1 · Restrict the physical problem before approximating it

The clamped-nuclei ground-state electronic energy plus nuclear repulsion defines a potential $U(R)$. Even ethanol, with nine atoms, has $3(9)-6=21$ internal degrees of freedom near a nonlinear equilibrium structure. A one-dimensional fit is meaningful because we prescribe a path $R(\phi)$ through that space.

In our path the first carbon, second carbon and oxygen define the reference plane. The C2→O axis points along $x$. The hydroxyl hydrogen is a distance $l=0.96$ Å from oxygen at a C2–O–H angle $\beta=108.5^\circ$. The torsion $\phi$ is the signed C1–C2–O–H dihedral. In radians the hydrogen coordinates are

$$
R_H(\phi)=R_O+
l(-\cos\beta,\sin\beta\cos\phi,\sin\beta\sin\phi).
$$

Every other nucleus stays fixed. We fit the relative energy in kcal/mol,

$$
y(\phi)=627.509474\left[U_{\mathrm{RHF}}(R(\phi))-
U_{\mathrm{RHF}}(R(-\pi))\right],
$$

with energies in Hartree inside the brackets. The [calculation record](https://github.com/Dilawars9/molecular-machine-learning/tree/main/calculations) specifies a spherical 6-31G* basis and the SCF convergence threshold. This is a rigid cut through a ground-state surface. Allowing the other coordinates to relax at every angle defines a different function. Thermally averaging over the remaining coordinates would define a different thermodynamic problem again.

The data contain one row every 5°. The endpoints −180° and +180° describe the same geometry and appear only once. Use multiples of 30° as the fit set. For every other position compute the angular distance to the closest fit point. Positions 10° away form the validation set. The remaining 5° and 15° offsets form a test set. Reflection partners always receive the same role. This design tests interpolation on a prescribed scan.

```python
deg=eth.phi.to_numpy()
phi=np.deg2rad(deg)
y=eth.E.to_numpy()
kcal=627.509474
anchor=eth.loc[eth.phi==-180,"E_hartree"].item()
np.testing.assert_allclose((eth.E_hartree-anchor)*kcal,y,atol=1e-8)
np.testing.assert_array_equal(deg,np.arange(-180,180,5))
offset=np.abs((deg+15)%30-15)
fit,valid=(offset==0),(offset==10)
test=~(fit|valid)
role=np.select([fit,valid],["train","validation"],default="test")
np.testing.assert_array_equal(role[1:],role[:0:-1])
print("Rows by role",pd.Series(role).value_counts().to_dict())
print(eth.loc[fit,["phi","E_hartree","E"]].round(7).to_string(index=False))
print("Largest reflection mismatch in the fit (kcal/mol)",
      abs(y[fit][1:]-y[fit][:0:-1]).max())
```

```text
Rows by role {'test': 36, 'validation': 24, 'train': 12}
 phi   E_hartree        E
-180 -154.073284 0.000000
-150 -154.072289 0.624935
-120 -154.071093 1.375174
 -90 -154.071567 1.077675
 -60 -154.071995 0.808951
 -30 -154.070819 1.546908
   0 -154.069845 2.158070
  30 -154.070819 1.546908
  60 -154.071995 0.808951
  90 -154.071567 1.077675
 120 -154.071093 1.375174
 150 -154.072289 0.624935
Largest reflection mismatch in the fit (kcal/mol) 5.000000413701855e-10
```

## 2 · The coordinate chart leaves a seam

A descriptor is a numerical coordinate system for the input. Using the real number $q=\phi/\pi$ makes a 10° separation from −175° to +175° look almost as large as the full range. On the unit circle use $x=(\cos\phi,\sin\phi)$. Expanding a squared Euclidean distance gives

$$
\Vert x(\phi)-x(\psi)\Vert^2
=2-2(\cos\phi\cos\psi+\sin\phi\sin\psi)
=4\sin^2((\phi-\psi)/2).
$$

The chord distance goes smoothly to zero across the seam. As a check, fit a degree-six polynomial in the unwrapped coordinate $q$. The coefficients minimize squared error on the twelve training angles. NumPy solves this small linear problem, and we will derive our own solver for the periodic case below.

```python
q=phi/np.pi
powers=np.arange(7)
P=q[:,None]**powers
poly=np.linalg.lstsq(P[fit],y[fit],rcond=None)[0]
ends=np.array([-1.,1.])[:,None]**powers @ poly
print("Polynomial limits at −180° and +180°",ends.round(5),"kcal/mol")
print("Seam jump",round(abs(np.diff(ends).item()),5),"kcal/mol")

grid=np.linspace(-np.pi,np.pi,721)
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.6,3.6),layout="constrained")
ax.plot(np.cos(grid),np.sin(grid),color=teal)
ax.scatter(np.cos(phi[fit]),np.sin(phi[fit]),color=ink,s=30)
for d,align in [(175,"bottom"),(-175,"top")]:
    pt=np.deg2rad(d)
    ax.scatter(np.cos(pt),np.sin(pt),color=orange,zorder=3)
    ax.text(-.90,np.sin(pt),f"{d}°",va=align,color=orange)
ax.set(aspect="equal",xlabel="cos φ",ylabel="sin φ",title="One point at the seam")
bx.plot(np.rad2deg(grid),(grid[:,None]/np.pi)**powers@poly,color=orange,label="Degree six")
bx.scatter(deg[fit],y[fit],color=ink,s=23,zorder=4,label="12 training energies")
bx.scatter([-180,180],ends,marker="x",color=teal,s=65,zorder=5)
bx.set(xlabel="Torsion (degrees)",ylabel="Relative energy (kcal/mol)",title="Two polynomial predictions")
bx.legend(frameon=False,loc="lower left")
plt.show()
```

```text
Polynomial limits at −180° and +180° [-0.08814 -3.54178] kcal/mol
Seam jump 3.45363 kcal/mol
```

![F02-functions · result 1](figures/F02-functions-1.png)

The two predictions differ by about 3.45 kcal/mol, more than the entire energy range of the reference scan. The polynomial has no requirement to match across this boundary. Periodic input features solve the seam problem for every choice of parameters.

## 3 · Design the hypothesis space

A **hypothesis space** is the set of functions the fit can choose from. A real trigonometric polynomial of order $K$ contains a constant plus paired sine and cosine terms. Periodicity follows for integer frequencies. In this particular geometry, reflection in the reference plane maps $\phi$ to $-\phi$, exchanging equivalent hydrogens of the fixed framework. In the absence of symmetry-breaking fields the electronic energy is invariant under that reflection. Sines change sign and cosines do not. Enforce the symmetry with

$$
f_K(\phi)=c_0+\sum_{k=1}^{K}c_k\cos(k\phi).
$$

The frequencies here are chosen as **features**. The amplitudes $c_k$ are learned **parameters**. The cutoff $K$ is a **hyperparameter**, chosen by a comparison on validation data. The curve is nonlinear in the torsion but linear in its coefficients. The familiar [Fourier torsions in molecular mechanics](https://doi.org/10.1021/ja9621760) give a useful physical analogy. Here we fit the entire change in electronic energy along a rigid path. Assigning each coefficient to a pure torsional interaction would neglect every other interaction that also varies.

For a chiral substituent or asymmetric environment, positive and negative torsions can give different energies. Keep both sine and cosine terms in that case. A full turn is still periodic.

### Derive the fit using the sampling grid

Let $\phi_j=-\pi+2\pi j/N$ with $N=12$ and $j=0,\ldots,11$. For a nonzero integer $m$ that is not a multiple of 12, define $z=\exp(2\pi\mathrm{i}m/N)$. Multiplication by $1-z$ cancels consecutive terms of the geometric series.

$$
\sum_{j=0}^{N-1}\exp(\mathrm{i}m\phi_j)
=\exp(-\mathrm{i}m\pi)\frac{1-z^N}{1-z}=0.
$$

Take the real part and use $2\cos u\cos v=\cos(u-v)+\cos(u+v)$. This makes the seven columns $X_{jk}=\cos(k\phi_j)$, $k=0,\ldots,6$, mutually orthogonal. Their squared lengths are $N/2$ for $k=1,\ldots,5$. At zero the column is all ones. At frequency six it alternates between +1 and −1. Both exceptions have squared length $N$.

The matrix $X$ has one row per angle and one column per frequency. The code uses `X.T@X` to compute all column dot products at once. To minimize the sum of squared residuals expand the square, using orthogonality to cancel all terms with two distinct frequencies.

$$
\sum_j \left(y_j-\sum_k X_{jk} c_k\right)^2
=\sum_j y_j^2+\sum_k \left[c_k^2\sum_j X_{jk}^2-2c_k\sum_j X_{jk}y_j\right].
$$

Each bracket is a separate quadratic. Its minimum occurs at

$$
c_k=\frac{\sum_j X_{jk}y_j}{\sum_j X_{jk}^2}.
$$

The fitted constant is the mean. For a nonconstant cosine, a positive coefficient means positive sample covariance with that wave. A label close to a crest or trough carries more weight in the numerator than a label near a zero crossing. In an irregular scan the cross terms can survive. F03 explains the general projection that replaces this shortcut.

```python
def design(x,order):
    return np.cos(np.asarray(x)[...,None]*np.arange(order+1))

X=design(phi[fit],6)
gram=X.T@X
np.testing.assert_allclose(gram,np.diag([12,6,6,6,6,6,12]),atol=1e-12)
coef=(X.T@y[fit])/np.diag(gram)
np.testing.assert_allclose(coef,np.linalg.lstsq(X,y[fit],rcond=None)[0],atol=1e-12)
print(pd.DataFrame({"frequency":range(7),"norm2":np.diag(gram),
                    "coefficient_kcal_mol":coef}).round(7).to_string(index=False))
```

```text
 frequency  norm2  coefficient_kcal_mol
         0   12.0              1.085446
         1    6.0              0.531459
         2    6.0             -0.001594
         3    6.0              0.548419
         4    6.0             -0.007091
         5    6.0             -0.000843
         6   12.0              0.002274
```

The first and third harmonics have amplitudes around 0.53 and 0.55 kcal/mol. The second is nearly absent. The third harmonic repeats three times in a full turn. The first distinguishes regions separated by 120°. Calling this a pure threefold barrier would miss the inequivalent minima.

## 4 · Separate fitting from selection

Fit all nested orders with the same twelve energies. Orthogonality means adding a column leaves the earlier coefficients unchanged here. Choose the order minimizing validation root mean square error, then evaluate that fixed curve on test angles.

```python
def rmse(error):
    return np.sqrt(np.mean(error**2))

candidates=[]
for order in range(7):
    yhat=design(phi,order)@coef[:order+1]
    candidates.append((order,rmse((yhat-y)[fit]),rmse((yhat-y)[valid])))
search=pd.DataFrame(candidates,columns=["order","train_rmse","validation_rmse"])
chosen=int(search.loc[search.validation_rmse.idxmin(),"order"])
c=coef[:chosen+1].copy()

def energy(x,c):
    return design(x,len(c)-1)@c

prediction=energy(phi,c)
print(search.round(7).to_string(index=False))
print("Selected order",chosen,"test RMSE (kcal/mol)",rmse((prediction-y)[test]))
print("Reference range (kcal/mol)",np.ptp(y))
search.to_csv(out/"F02-orders.csv",index=False)
eth[["id","phi","E"]].assign(split=role,prediction=prediction,
    polynomial=P@poly).to_csv(out/"F02-curve.csv",index=False)
```

```text
 order  train_rmse  validation_rmse
     0    0.540035         0.540024
     1    0.387832         0.387817
     2    0.387831         0.387815
     3    0.005538         0.005152
     4    0.002351         0.001294
     5    0.002274         0.001138
     6    0.000000         0.000041
Selected order 6 test RMSE (kcal/mol) 3.380203280882901e-05
Reference range (kcal/mol) 2.1580698483
```

The validation error drops from roughly 0.388 to 0.0052 kcal/mol when frequency three enters. The selected order is six and test RMSE is about 0.000034 kcal/mol. Twelve training rows give only seven distinct absolute angles after reflection. An almost perfect fit at seven coefficients is therefore unsurprising. The small error between those angles is more informative. It measures interpolation of **this** smooth rigid RHF scan. It says nothing about the discrepancy between RHF and a correlated electronic method.

## 5 · An invisible error in energy and torque

A continuous function is not uniquely determined by twelve samples. Add a ripple of amplitude parameter $a$ in kcal/mol,

$$
g(\phi)=f_K(\phi)+a[1-\cos(12\phi)].
$$

At every training position the bracket is zero. The derivative of the bracket also vanishes there. Thus even exact energy and torque observations at those positions would fail to distinguish the two functions. This is a special example of aliasing. [Trigonometric interpolation](https://www.d.umn.edu/~mhampton/NA/DFT/) restricts the frequencies to resolve this ambiguity.

The generalized force along the path is the negative derivative with respect to the angle in **radians**. A positive value favors increasing $\phi$. Differentiation amplifies high frequencies.

$$
\tau_g=-\frac{\mathrm{d}g}{\mathrm{d}\phi}
=\sum_{k=1}^K k c_k\sin(k\phi)-12a\sin(12\phi).
$$

For $a=0.12$ kcal/mol the largest change in energy is 0.24 kcal/mol and the largest change in torque is 1.44 kcal/mol per radian. Plot the energy and its derivative side by side. The orange curve moves between fixed training points. In Colab change the order, the amplitude and the angular cursor. After the test is revealed, this is an exploration of model behavior. We keep the originally selected model fixed for the reported comparison.

```python
def torque(x,c):
    k=np.arange(len(c))
    return np.sin(np.asarray(x)[...,None]*k)@(k*c)

def landscape(order=6,ripple=.12,cursor=37):
    coeff=coef[:order+1]
    base=energy(grid,coeff)
    trial=base+ripple*(1-np.cos(12*grid))
    force=torque(grid,coeff)
    alt=force-12*ripple*np.sin(12*grid)
    np.testing.assert_allclose(ripple*(1-np.cos(12*phi[fit])),0,atol=1e-12)
    np.testing.assert_allclose(12*ripple*np.sin(12*phi[fit]),0,atol=1e-12)
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,3.8),layout="constrained")
    a.scatter(deg[fit],y[fit],color=ink,s=24,zorder=4,label="Training")
    a.scatter(deg[~fit],y[~fit],color="#95a6b5",s=10,label="Other RHF")
    for ax,original,perturbed,unit in [(a,base,trial,"Energy (kcal/mol)"),
                                       (b,force,alt,"Torque (kcal/mol/rad)")]:
        ax.plot(np.rad2deg(grid),original,color=teal,lw=2,label="Periodic fit")
        ax.plot(np.rad2deg(grid),perturbed,color=orange,lw=1.4,label="Added ripple")
        ax.axvline(cursor,color=ink,ls=":",lw=1)
        ax.set(xlabel="Angle (degrees)",ylabel=unit,xlim=(-180,180))
    a.set_title(f"Same training values   ·   K = {order}")
    b.set_title(f"Torque difference at {cursor}°   {(-12*ripple*np.sin(12*np.deg2rad(cursor))):+.3f}")
    a.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.20),fontsize=9)
    plt.show()

landscape()
```

![F02-functions · result 2](figures/F02-functions-2.png)

```python
surface_view=widgets.interactive(landscape,
    order=widgets.IntSlider(min=0,max=6,value=6,description="Order",continuous_update=False),
    ripple=widgets.FloatSlider(min=-.25,max=.25,step=.01,value=.12,description="Ripple",continuous_update=False),
    cursor=widgets.IntSlider(min=-180,max=180,value=37,description="Angle (°)",continuous_update=False))
display(surface_view)
```

## 6 · Check an unseen point with the electronic gradient

At 37° we have neither a training value nor a nearby table row at precisely the requested coordinate. Build the geometry using the same function as [the reference generator](https://github.com/Dilawars9/molecular-machine-learning/blob/main/src/molml/surfaces.py). The two methylene hydrogens are generated by turning a perpendicular direction through 120° and 240° around the C2→O axis. Three analogous turns about C1→C2 place the methyl hydrogens. Only atom index 3 moves with the scanned angle.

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

from pyscf import gto,scf,lib
if "google.colab" in sys.modules:
    lib.num_threads(1)

def single_point(angle):
    R=ethanol(angle)
    mol=gto.M(atom=list(zip("CCOHHHHHH",R)),unit="Angstrom",
              basis="6-31g*",cart=False,charge=0,spin=0,verbose=0)
    mf=scf.RHF(mol)
    mf.conv_tol=1e-11
    mf.max_cycle=100
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("RHF did not converge")
    return mf

angle=37.
assert angle not in deg
mf=single_point(angle)
gradient=mf.nuc_grad_method().kernel()
reference=(mf.e_tot-anchor)*kcal
print("Electronic calculation including nuclear repulsion (Hartree)",mf.e_tot)
print("Hydroxyl H gradient (Hartree/bohr)",gradient[3])
```

```text
Electronic calculation including nuclear repulsion (Hartree) -154.07118399919966
Hydroxyl H gradient (Hartree/bohr) [0.0047162  0.01203955 0.00695107]
```

The total energy derivative along this path contracts the Cartesian gradient with the tangent to the path. All fixed nuclei have zero tangents, even though their forces may be substantial. For the moving atom,

$$
\frac{\mathrm{d}R_H}{\mathrm{d}\phi}=
l\sin\beta(0,-\sin\phi,\cos\phi)
=\hat e_x\times (R_H-R_O).
$$

[PySCF's gradient implementation](https://pyscf.org/pyscf_api_docs/pyscf.grad.html) returns a derivative with respect to nuclear positions in atomic units. The tangent from our geometry builder is in Å per radian. Divide by the length of one bohr in Å, then contract. The reference energy shift is constant so its derivative vanishes.

$$
\tau_{\mathrm{RHF}}=-\frac{627.509474}{a_0}
\nabla_H U\cdot\frac{\mathrm{d}R_H}{\mathrm{d}\phi}.
$$

We also evaluate two nearby energies. The central difference uses displacements in radians converted to degrees for the input function. Its leading truncation error is proportional to the square of the step because even Taylor terms cancel in the subtraction. At very small displacements SCF and floating-point errors are amplified by division by the step.

```python
R=ethanol(angle)
tangent=np.cross([1.,0.,0.],R[3]-R[2])
ref_tau=-kcal*(gradient[3]@tangent)/lib.param.BOHR
step=1e-4
plus=single_point(angle+np.rad2deg(step)).e_tot
minus=single_point(angle-np.rad2deg(step)).e_tot
fd=-kcal*(plus-minus)/(2*step)
print("Gradient / finite difference (kcal/mol/rad)",ref_tau,fd)
np.testing.assert_allclose(ref_tau,fd,atol=3e-4,rtol=0)
x=np.deg2rad(angle)
check=pd.DataFrame([
    ["RHF",reference,ref_tau],["periodic",energy(x,c),torque(x,c)],
    ["ripple",energy(x,c)+.12*(1-np.cos(12*x)),torque(x,c)-1.44*np.sin(12*x)]],
    columns=["model","energy_kcal_mol","torque_kcal_mol_rad"])
check.insert(1,"angle_deg",angle)
print(check.round(6).to_string(index=False))
check.to_csv(out/"F02-offgrid.csv",index=False)
```

```text
Gradient / finite difference (kcal/mol/rad) 1.8289998104366922 1.829006869634741
   model  angle_deg  energy_kcal_mol  torque_kcal_mol_rad
     RHF       37.0         1.318072             1.829000
periodic       37.0         1.318077             1.828964
  ripple       37.0         1.425533             0.396852
```

The fresh RHF calculation gives about 1.318072 kcal/mol above the anchor and a positive torque of 1.8290 kcal/mol per radian. For the selected curve the predictions are about 1.318077 and 1.82896. The extra ripple changes the torque by about −1.43 at this angle, while preserving both energy and slope at all twelve training angles.

The practical lesson for dynamics is to evaluate a derivative directly against reference derivatives at **new configurations**. Differentiating a smooth scalar predictor gives an internally conservative force wherever that scalar is differentiable. That consistency alone does not bound the error relative to an electronic calculation. [Chmiela et al.](https://doi.org/10.1126/sciadv.1603015) develop a molecular force-learning approach that explicitly exploits energy conservation. Here we have checked a single projection of the gradient at one new point. We have not determined the full force field or tested a trajectory.

The next chapter releases the convenience of orthogonal columns. A two-coordinate formaldehyde scan exposes what happens when a statistically weak direction carries essential chemical information.

[Previous · ML in computational chemistry](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.md) · [Next · Mathematics of learning](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.md)
