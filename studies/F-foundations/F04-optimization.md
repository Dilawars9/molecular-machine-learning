# F04 · Following a model through training

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

Start a molecular energy model with all its coefficients set to zero. After a thousand gradient updates it still misses the formaldehyde energies by about 1.39 kcal/mol on its own training set. Change the scale of the columns and keep exactly the same five functions of geometry. The error falls to 0.17 kcal/mol in the same number of steps.

We can account for this difference with the curvature of a five-dimensional surface. Then we will change the objective itself, follow the effect on individual C–O stretches, and see how an apparent improvement on validation can reverse on new structures.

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

form = pd.read_csv(BytesIO(fetch("formaldehyde.csv","e734cc98cc5a0c7b9f1aed7cfe69b7a6959f382a5fbd84507380bb54803aa2de")))
assert form.converged.all() and np.isfinite(form.E).all()
print("NumPy",np.__version__,"pandas",pd.__version__,"scikit-learn",sklearn.__version__)
```

```text
NumPy 2.4.3 pandas 2.3.3 scikit-learn 1.7.2
```

## 1 · A fixed physical target and a fixed split

Each [PySCF single point](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/README.md) on the rigid RHF/6-31G* scan supplies an energy. The model takes two numbers, C–O distance $r$ and the height $h$ of O above the CH₂ plane, measured in Å. The energy is expressed in kcal/mol relative to the planar calculation at $r=1.20$ Å. For the numerical displacement $x=r-1.20$ use

$$
f_w(r,h)=w_1x+w_2x^2+w_3h^2+w_4x^3+w_5xh^2.
$$

This is a cubic polynomial with an even dependence on height. Reflection of the oxygen coordinate must leave the energy unchanged. Every term vanishes at the reference geometry, which fixes the intercept. Generating the design matrix converts each geometry into a row of five numbers. Computing all predictions then takes a matrix–vector product.

Rebuild the split from F03. Keep one member of each reflection pair. Withhold entire lengths so that no target at a validation or test length can influence the fitted coefficients. The anchor is part of training. We choose the regularization strength using only validation lengths and score the selected fit once on the test lengths.

```python
grid = form.loc[form.h>=0].copy().reset_index(drop=True)
r,h,y = grid[["r","h","E"]].to_numpy().T
x = r-1.20
P = np.column_stack([x,x**2,h**2,x**3,x*h**2])
band = np.searchsorted(np.unique(r),r)
valid = band%5==2
test = band%5==4
train = ~(valid|test)
grid["split"] = np.select([valid,test],["validation","test"],default="train")
anchor = (x==0)&(h==0)
assert anchor.sum()==1 and train[anchor].all() and not P[anchor].any()
np.testing.assert_allclose(y[anchor],0,atol=1e-9)
X,b = P[train],y[train]
n,p = X.shape
for name,mask in [("Training",train),("Validation",valid),("Test",test)]:
    print(name,mask.sum(),"geometries with C–O lengths",np.unique(r[mask]))

def rmse(error):
    return np.sqrt(np.mean(error**2))

w_ref = np.linalg.lstsq(X,b,rcond=None)[0]
print("Initial / least-squares RMSE",np.round([rmse(b),rmse(X@w_ref-b)],6))
```

```text
Training 143 geometries with C–O lengths [1.08  1.095 1.125 1.155 1.17  1.2   1.23  1.245 1.275 1.305 1.32  1.35
 1.38 ]
Validation 44 geometries with C–O lengths [1.11  1.185 1.26  1.335]
Test 44 geometries with C–O lengths [1.14  1.215 1.29  1.365]
Initial / least-squares RMSE [14.707746  0.168222]
```

The direct least-squares fit gives us a reference point. For this small linear problem the direct solve is convenient. Iteration becomes essential when we move to richer functions for which a single linear solve cannot recover the optimum. Using both methods here lets us measure exactly how far each step remains from a known answer.

## 2 · A training update seen from a single coefficient

Let $A$ denote a generic training matrix. At first $A=X$. The target vector $b$ contains the 143 training energies. With residual $e_i=\sum_j A_{ij}w_j-b_i$, minimize

$$
J(w)=\frac{1}{2n}\sum_i e_i^2.
$$

When weight $w_j$ increases by a small amount, prediction $i$ changes at rate $A_{ij}$. The derivative of the square contributes $2e_i$. Multiplying the two rates and summing gives one component of the gradient,

$$
g_j=\frac{\partial J}{\partial w_j}
=\frac{1}{n}\sum_i A_{ij}e_i,
\qquad
g=\frac{1}{n}A^T(Aw-b).
$$

A feature that tends to be positive where the model overpredicts contributes a positive gradient there. Decreasing its coefficient brings those predictions down. At the origin the residual is $-b$. The first step therefore depends on how strongly each column aligns with the reference energies.

For a unit direction $d$, the first-order change at distance $\epsilon$ is $\epsilon g^T d$. The Cauchy–Schwarz inequality bounds $g^T d$ below by $-\Vert g\Vert$. Equality occurs at $d=-g/\Vert g\Vert$ when the gradient is nonzero. Choosing a travel distance $\eta\Vert g\Vert$ yields the update

$$
w_{t+1}=w_t-\eta g_t.
$$

The positive scalar $\eta$ is the learning rate. We use every training row to calculate each gradient. That is full-batch gradient descent. A stochastic version would estimate this average from a sample of rows, adding sampling variability even if the quantum calculations were deterministic.

```python
def gradient(A,b,w):
    return A.T@(A@w-b)/len(b)

start = np.zeros(p)
per_row = -X*b[:,None]
g0 = gradient(X,b,start)
np.testing.assert_allclose(per_row.mean(0),g0)
print(pd.DataFrame({"feature":["x","x²","h²","x³","x h²"],
                    "initial gradient":g0,
                    "first weight at rate 1":-g0}).round(6).to_string(index=False))
```

```text
feature  initial gradient  first weight at rate 1
      x         -0.768895                0.768895
     x²         -0.193009                0.193009
     h²         -0.522953                0.522953
     x³         -0.021005                0.021005
   x h²         -0.032853                0.032853
```

## 3 · Curvature determines a safe step

Taking the derivative again gives the Hessian, a matrix of second derivatives. Each element measures how a change to one coefficient alters another coefficient's gradient.

$$
H_{jk}=\frac{1}{n}\sum_i A_{ij}A_{ik},\qquad H=\frac{A^TA}{n}.
$$

For every direction $d$, $d^T H d=\Vert Ad\Vert^2/n\ge 0$. Here the columns are independent, so this quadratic is strictly convex and the minimizing weight vector $w_\star$ is unique. At the minimum $g(w_\star)=0$. Subtracting this equation from the gradient at the current point gives $g(w)=H(w-w_\star)$. Substitute this into the update and subtract the optimum,

$$
w_{t+1}-w_\star=(I-\eta H)(w_t-w_\star).
$$

An eigenvector $v_j$ is a direction that $H$ stretches by a scalar $\ell_j$ without rotating it. The Hessian is symmetric, so its unit eigenvectors can be chosen mutually perpendicular. Write $a_{j,t}=v_j^T(w_t-w_\star)$ for the error component along each one. Multiplying the previous equation by $v_j^T$ turns five coupled weights into five independent recurrences.

$$
a_{j,t+1}=(1-\eta\ell_j)a_{j,t},
\qquad a_{j,t}=(1-\eta\ell_j)^t a_{j,0}.
$$

A component decays if its multiplier has magnitude below one. A negative multiplier flips its sign each step. The largest eigenvalue $L$ gives the most restrictive upper bound. To contract *all* directions choose $0\lt\eta\lt 2/L$. At exactly $2/L$ the steepest component changes sign forever if present initially. At $1/L$ that component disappears after one update. [Boyd and Vandenberghe, chapter 9](https://web.stanford.edu/~boyd/cvxbook/) place this calculation in the broader theory of unconstrained optimization.

For any step size the objective excess also has a closed form. Expand the squared residual about the minimizing weights. The cross term vanishes by $A^T(Aw_\star-b)=0$, leaving

$$
J(w_t)-J(w_\star)=\frac{\Vert A(w_t-w_\star)\Vert^2}{2n}
=\frac{1}{2}\sum_j\ell_j a_{j,t}^2.
$$

This identity avoids the roundoff that occurs when subtracting two almost equal losses. We can check the actual optimizer against it and against the recurrence.

```python
def spectrum(A):
    return np.linalg.eigh(A.T@A/len(A))

def descend(A,b,rate,steps):
    history = np.zeros((steps+1,A.shape[1]))
    for t in range(steps):
        history[t+1] = history[t]-rate*gradient(A,b,history[t])
    return history

values,V = spectrum(X)
L = values[-1]
raw_path = descend(X,b,1/L,1000)
coords = (raw_path-w_ref)@V
from_modes = coords[0]*(1-values/L)**np.arange(1001)[:,None]
np.testing.assert_allclose(coords,from_modes,atol=1e-8)
direct_gap = np.mean(((raw_path-w_ref)@X.T)**2,axis=1)/2
np.testing.assert_allclose(direct_gap,(coords**2)@values/2,atol=1e-10)
print("Curvatures",values)
print("Strict upper limit on rate",round(2/L,5))
print("Slowest direction remaining after 1000 steps",round((1-values[0]/L)**1000,6))
```

```text
Curvatures [4.55608881e-07 1.45425227e-05 9.08074933e-05 3.28832263e-03
 9.72457458e-03]
Strict upper limit on rate 205.66452
Slowest direction remaining after 1000 steps 0.954228
```

The slowest component retains about **95.4%** of its initial amplitude after 1,000 updates. The model can be very far from its optimum even when the steep directions have already settled. A scalar loss history hides which combination of weights remains unresolved.

## 4 · Changing coordinates without changing the model

A 0.10 Å stretch contributes 0.10 in the linear column and only 0.001 in the cubic column. Equal numerical increments of those two weights therefore alter the energy very differently. Scale each column by its training root mean square,

$$
d_j=\sqrt{\frac{1}{n}\sum_i X_{ij}^2},\qquad
D=\mathrm{diag}(d_1,\ldots,d_p),\qquad Z=XD^{-1}.
$$

Divide each original feature by its positive scale and multiply its coefficient by that same scale. For $\theta=Dw$, the identity $Z\theta=Xw$ holds for every geometry if we retain the same scales. We avoid subtracting column means because the zero feature vector must stay zero at the anchor in this intercept-free model.

A gradient step in the new coordinates also has an interpretation in the old ones. Since $w=D^{-1}\theta$, the chain rule gives $\nabla_\theta J=D^{-1}\nabla_w J$. Mapping the updated coefficients back produces

$$
w_{t+1}=w_t-\eta D^{-2}\nabla_w J.
$$

Each original weight now gets an effective learning rate proportional to $1/d_j^2$. This is diagonal preconditioning. It equalizes the diagonal of $Z^TZ/n$. Correlations between columns remain. The improvement depends on the data, so we measure the entire spectrum.

```python
scale = np.sqrt((X**2).mean(0))
assert np.all(scale>0)
Zall = P/scale
Z = Zall[train]
theta_ref = np.linalg.lstsq(Z,b,rcond=None)[0]
np.testing.assert_allclose(Zall@theta_ref,P@w_ref,atol=1e-10)
ell,Q = spectrum(Z)
Lz = ell[-1]
scaled_path = descend(Z,b,1/Lz,1000)
np.testing.assert_allclose(scaled_path[1]/scale,-g0/(Lz*scale**2))
print("RMS",scale.round(6))
print("Hessian condition, raw / scaled",np.round([L/values[0],Lz/ell[0]],2))
for t in [0,1,20,100,300,1000]:
    print(f"{t:4d} updates   raw {rmse(X@raw_path[t]-b):.6f}   "
          f"scaled {rmse(Z@scaled_path[t]-b):.6f} kcal/mol")

fig,(ax,bx) = plt.subplots(1,2,figsize=(10.6,3.6),layout="constrained")
for A,history,opt,color,name in [(X,raw_path,w_ref,orange,"Original"),
                                  (Z,scaled_path,theta_ref,teal,"RMS scaled")]:
    gap = np.mean(((history-opt)@A.T)**2,axis=1)/2
    ax.semilogy(gap,color=color,label=name)
ax.set(xlabel="Update",ylabel="Excess loss (kcal/mol)²",title="A rate of 1/L in each basis")
ax.legend(frameon=False)
for factor,color in [(1.0,teal),(1.8,ink),(2.1,orange)]:
    path = descend(Z,b,factor/Lz,20)
    steep = (path-theta_ref)@Q[:,-1]
    bx.plot(steep/steep[0],"o-",ms=3,color=color,label=f"ηL = {factor:.1f}")
bx.axhline(0,color="#9aa8b3",lw=.7)
bx.set(xlabel="Update",ylabel="Error / initial error",xticks=np.arange(0,21,2),
       title="The steepest scaled direction")
bx.legend(frameon=False,loc="upper left")
plt.show()
```

```text
RMS [0.097211 0.013263 0.058787 0.002046 0.005715]
Hessian condition, raw / scaled [21344.13    48.9 ]
   0 updates   raw 14.707746   scaled 14.707746 kcal/mol
   1 updates   raw 10.597924   scaled 6.946141 kcal/mol
  20 updates   raw 8.076219   scaled 1.844192 kcal/mol
 100 updates   raw 4.021235   scaled 0.366427 kcal/mol
 300 updates   raw 1.545506   scaled 0.168303 kcal/mol
1000 updates   raw 1.385655   scaled 0.168222 kcal/mol
```

![F04-optimization · result 1](figures/F04-optimization-1.png)

The ratio of largest to smallest curvature falls from about 21,344 to 48.9. Both fits use a rate of one divided by their own largest eigenvalue. The scaled version reaches 0.1683 kcal/mol RMSE by step 300 while the original version remains at 1.5455. These fits have identical least-squares predictions at convergence. Their finite-time predictions differ.

The right panel isolates one component. A factor $\eta L=1.8$ multiplies its error by −0.8 each time, so alternating signs can accompany convergence. At 2.1 the multiplier is −1.1. The amplitude grows by a factor of about 6.73 after 20 steps. This instability can occur with perfect input data and a unique minimum.

## 5 · Watch the polynomial take shape

Select a training height, choose a parameterization and move the update slider. The view at the right evaluates the current model on the same nuclear geometries at each update. Raising the rate above the stability boundary can send the curve outside the energy range in just a few steps. The example limits the unstable runs to 100 updates to keep the arithmetic finite. The left ordinate is logarithmic.

```python
def inspect_training(mode="Scaled",factor=1.,step=20,height_index=5):
    A = Z if mode=="Scaled" else X
    top = spectrum(A)[0][-1]
    history = descend(A,b,factor/top,100)
    curves = history@A.T
    errors = np.sqrt(((curves-b)**2).mean(axis=1))
    mask = h[train]==np.unique(h[train])[height_index]
    stretch = r[train][mask]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.6,3.6),layout="constrained")
    ax.semilogy(errors,color=teal)
    ax.scatter(step,errors[step],color=orange,zorder=3)
    ax.axhline(rmse(X@w_ref-b),ls="--",lw=1.2,color=ink)
    ax.set(xlabel="Update",ylabel="Training RMSE (kcal/mol)",
           title=f"{mode}   ·   ηL = {factor:.2f}")
    bx.scatter(stretch,b[mask],label="RHF",s=22,color=ink,zorder=4)
    bx.plot(stretch,curves[step,mask],color=orange,label=f"Step {step}")
    bx.plot(stretch,(X@w_ref)[mask],"--",color=teal,label="Converged")
    bx.set(xlabel="C–O distance (Å)",ylabel="Energy (kcal/mol)",
           title=f"Height {np.unique(h[train])[height_index]:.3f} Å   ·   RMSE {errors[step]:.3g}")
    bx.legend(frameon=False)
    plt.show()

inspect_training()
```

![F04-optimization · result 2](figures/F04-optimization-2.png)

```python
controls = widgets.interactive(inspect_training,
    mode=widgets.Dropdown(options=["Scaled","Original"],description="Features"),
    factor=widgets.FloatSlider(min=.1,max=2.1,step=.1,value=1.,description="ηL",continuous_update=False),
    step=widgets.IntSlider(min=0,max=100,value=20,description="Update",continuous_update=False),
    height_index=widgets.IntSlider(min=0,max=10,value=5,description="Height ID",continuous_update=False))
display(controls)
```

The horizontal dashed line on the left is the error at convergence. The title on the right gives the RMSE across all training heights while the curve shows one height. A single slice can look convincing while missing systematic errors elsewhere.

## 6 · Regularization changes the answer

Scaling changed the speed of optimization. We now deliberately modify the cost of the coefficients themselves. In the scaled coordinates, penalize their squared Euclidean length with strength $\lambda\ge 0$,

$$
J_\lambda(\theta)=\frac{1}{2n}\Vert Z\theta-b\Vert^2+
\frac{\lambda}{2}\Vert\theta\Vert^2.
$$

Each component of the penalty gradient is $\lambda\theta_j$. Setting the full gradient to zero and multiplying by $n$ gives

$$
(Z^TZ+n\lambda I)\theta=Z^T b.
$$

The new Hessian is $Z^TZ/n+\lambda I$, so every eigenvalue increases by the same amount. A positive penalty supplies a unique solution even for linearly dependent columns. This also changes the largest allowed step for gradient descent. The new upper boundary is $2/(L_z+\lambda)$, where $L_z$ is the previous largest scaled curvature.

The [ridge estimator of Hoerl and Kennard](https://doi.org/10.1080/00401706.1970.10488634) trades bias for stability. To see which coefficients bear the largest relative change, write the thin singular value decomposition $Z=USV^T$. Multiply the normal equations on the left by $V^T$. Each direction decouples and the result is

$$
\theta_\lambda=\sum_j\frac{s_j}{s_j^2+n\lambda}(u_j^T b)v_j.
$$

Substituting into the predictions gives

$$
Z\theta_\lambda=\sum_j
\frac{s_j^2}{s_j^2+n\lambda}(u_j^T b)u_j.
$$

A factor $s_j^2/(s_j^2+n\lambda)$ close to one preserves the corresponding component. Small singular values suffer stronger shrinkage. If a component is mostly genuine signal, the penalty can damage prediction. If it mainly reflects fluctuations in the training sample, shrinkage can make the result less sensitive to those fluctuations.

The scale convention now affects the optimum. In original coordinates the penalty is $\lambda\sum_j d_j^2 w_j^2/2$. Applying the same numerical penalty directly to unscaled weights would express a different preference about energy changes.

### A connection to early stopping

Starting from zero in a scaled Hessian eigenvector, the initial coefficient error is the negative of the optimal coefficient. The recurrence from section 3 says that after $t$ steps, the fraction of the unpenalized coefficient learned in that direction is

$$
1-(1-\eta\ell_j)^t.
$$

For $0\lt\eta\le 1/L_z$, strongly curved directions are learned first. Stopping early suppresses the weak directions. Ridge shrinks the same eigenvectors by $\ell_j/(\ell_j+\lambda)$ because $\ell_j=s_j^2/n$. These filters differ as functions of curvature. There is generally no single penalty that exactly reproduces a finite number of gradient steps across all modes. If the stopping time is chosen using prediction error, it too becomes a model selection parameter and requires validation data.

### An independent implementation check

The gradient and the SVD formula are two ways to implement the same estimator. We will use the second for the sweep and check the selected solution against a penalized gradient iteration and a library. The [scikit-learn Ridge objective](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) uses the sum of squared residuals plus `alpha` times the coefficient sum of squares. Multiply our entire objective by $2n$ to see why `alpha=n*lam` is required here. Disable the fitted intercept to preserve the energy reference.

```python
U,s,Vt = np.linalg.svd(Z,full_matrices=False)
def shrink(lam):
    if lam<0:
        raise ValueError("Penalty must be nonnegative")
    factor = s*s/(s*s+n*lam)
    theta = Vt.T@((factor/s)*(U.T@b))
    np.testing.assert_allclose(gradient(Z,b,theta)+lam*theta,0,atol=1e-10)
    return theta,factor

np.testing.assert_allclose(shrink(0.)[0],theta_ref,atol=1e-10)
print("Smallest and largest singular values",s[-1].round(5),s[0].round(5))
```

```text
Smallest and largest singular values 3.04301 21.28039
```

## 7 · Freeze the penalty on validation lengths

Specify the grid before comparing errors. For each candidate fit only the training rows. Track training and validation RMSE, coefficient norm and the sum of shrinkage factors. This last quantity is the effective degrees of freedom for the linear smoother. Indeed, writing $\hat b=S_\lambda b$, the diagonal element of $S_\lambda$ is the response of a fitted value to its own label. The trace sums these sensitivities. Each $u_j u_j^T$ has trace $u_j^T u_j=1$, so the trace equals the sum of the factors in the prediction equation.

```python
rows = []
for lam in [0.,1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.]:
    theta,factor = shrink(lam)
    rows.append(dict(penalty=lam,train_rmse=rmse(Z@theta-b),
                     validation_rmse=rmse(Zall[valid]@theta-y[valid]),
                     weight_norm=np.linalg.norm(theta),effective_df=factor.sum()))
search = pd.DataFrame(rows)
winner = search.validation_rmse.idxmin()
search["selected"] = search.index==winner
lam = search.loc[winner,"penalty"]
chosen,_ = shrink(lam)
search.to_csv(out/"F04-penalties.csv",index=False)
print(search.round(6).to_string(index=False))

from sklearn.linear_model import Ridge
model = Ridge(alpha=n*lam,fit_intercept=False,solver="svd").fit(Z,b)
np.testing.assert_allclose(model.coef_,chosen,atol=1e-9)
theta = np.zeros(p)
for _ in range(1500):
    theta -= (gradient(Z,b,theta)+lam*theta)/(Lz+lam)
np.testing.assert_allclose(theta,chosen,atol=1e-9,rtol=0)
```

```text
 penalty  train_rmse  validation_rmse  weight_norm  effective_df  selected
0.000000    0.168222         0.155947    16.306085      5.000000     False
0.000001    0.168222         0.155934    16.305970      4.999977     False
0.000010    0.168222         0.155808    16.304933      4.999768     False
0.000100    0.168277         0.154588    16.294584      4.997685     False
0.001000    0.173573         0.145541    16.192771      4.977084      True
0.010000    0.418330         0.278399    15.317752      4.791347     False
0.100000    2.070786         1.545785    11.748565      3.802413     False
1.000000    6.253427         4.863714     6.491419      1.853876     False
```

The validation minimum is at $\lambda=0.001$. The RMSE falls from 0.15595 to 0.14554 kcal/mol on those four lengths. The fitted model still has an effective dimension of about 4.98 out of five, so the adjustment is small. We keep the training fit fixed, including the scale factors, and now expose the other four lengths. The unpenalized fit is the comparison specified at the beginning.

```python
least_squares = P@w_ref
ridge = Zall@chosen
np.testing.assert_array_equal(ridge[anchor],0)
results = grid[["id","r","h","E","split"]].copy()
results["least_squares"] = least_squares
results["ridge"] = ridge
results.to_csv(out/"F04-predictions.csv",index=False)
by_length = []
for length in np.unique(r[test]):
    mask = test & (r==length)
    by_length.append([length,rmse(least_squares[mask]-y[mask]),rmse(ridge[mask]-y[mask])])
comparison = pd.DataFrame(by_length,columns=["r_A","least_squares","ridge"])
print(comparison.round(6).to_string(index=False))
for name,prediction in [("Unpenalized",least_squares),("Selected",ridge)]:
    error = prediction[test]-y[test]
    print(name,"RMSE / largest absolute error",np.round([rmse(error),abs(error).max()],6))

fig,(ax,bx) = plt.subplots(1,2,figsize=(10.8,3.8),layout="constrained")
q = np.arange(len(search))
ax.semilogy(q,search.train_rmse,"o-",color=ink,label="Training")
ax.semilogy(q,search.validation_rmse,"o-",color=teal,label="Validation")
ax.scatter(winner,search.validation_rmse.iloc[winner],color=orange,s=50,zorder=4)
ax.set(xticks=q,xlabel="Penalty λ",ylabel="RMSE (kcal/mol)",title="Choices made before testing")
ax.set_xticklabels([f"{v:g}" for v in search.penalty],rotation=35,ha="right")
ax.legend(frameon=False)
idx = np.arange(len(comparison))
bx.bar(idx-.18,comparison.least_squares,width=.36,color=ink,label="Unpenalized")
bx.bar(idx+.18,comparison.ridge,width=.36,color=orange,label="Selected ridge")
bx.set(xticks=idx,xlabel="Test C–O distance (Å)",ylabel="RMSE (kcal/mol)",title="Eleven heights at each length")
bx.set_xticklabels([f"{v:.3f}" for v in comparison.r_A])
bx.legend(frameon=False)
plt.show()
```

```text
  r_A  least_squares    ridge
1.140       0.281417 0.304109
1.215       0.043298 0.041649
1.290       0.065976 0.012271
1.365       0.085780 0.070739
Unpenalized RMSE / largest absolute error [0.1523   0.316599]
Selected RMSE / largest absolute error [0.157616 0.326025]
```

![F04-optimization · result 3](figures/F04-optimization-3.png)

## 8 · Reading the reversal

The selected penalty improves the error at **three of four** test lengths. Yet the overall test RMSE rises from **0.15230 to 0.15762 kcal/mol**. At 1.140 Å the model already had its largest error, and shrinkage increases the RMSE there from 0.2814 to 0.3041. Because each length has eleven heights, pooled mean squared error is the mean of the four *squared* group RMSEs. One poorly reconstructed region can outweigh gains at the other three.

The validation lengths are close neighbors of the test lengths, and heights within a length share the same physical constraints. This is a small, deterministic interpolation comparison. Treating the 44 test rows as independent evidence for the superiority of one regularizer would overstate what the calculation establishes. The test reversal is evidence to examine the representation in a new experiment, while the penalty chosen here remains fixed.

Three separate choices now have visible consequences. A better optimizer reaches the solution of a fixed training objective faster. A penalty defines a different solution. The held-out geometries determine how much of the original error that new solution actually repairs. The next step is to reconsider what information the features retain when the molecule can translate, rotate or exchange identical atoms.

For a broader treatment of model selection and shrinkage, see [James et al., *An Introduction to Statistical Learning*, chapters 5 and 6](https://doi.org/10.1007/978-1-0716-1418-1). The [reference scan protocol](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/README.md) documents the electronic calculations and the physical limits of this comparison.

[Previous · Mathematics of learning](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.md) · [Next · Molecular representations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.md)
