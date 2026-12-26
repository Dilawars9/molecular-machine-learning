# F03 · The mathematics of molecular learning

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

Move oxygen above the CH₂ plane of formaldehyde while keeping the C–O distance at 1.20 Å. The electronic calculation sees a new nuclear geometry. A model supplied only the bond length receives exactly the same number as before. We can calculate the price of discarding that information **before choosing an algorithm**.

Starting from this small experiment, we will build a probability distribution from actual calculations, turn a molecular surface into a vector, derive least squares as a projection and isolate the coefficient combinations that the data barely constrain. The two derivatives at the end have very different jobs. One changes the fit and the other describes molecular motion.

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

## 1 · The geometry behind a row

The [calculation record](https://github.com/Dilawars9/molecular-machine-learning/blob/main/calculations/README.md) describes 441 restricted Hartree–Fock calculations using spherical 6-31G* in [PySCF](https://doi.org/10.1063/5.0006074). Each is a single point on a rigid scan. Carbon sits at the origin. Both C–H distances are 1.10 Å and the H–C–H angle is 116°. In this Cartesian frame the oxygen position is

$$
R_{\mathrm{O}}(r,h)=\left(\sqrt{r^2-h^2},0,h\right).
$$

The square of its distance from carbon is $r^2-h^2+h^2=r^2$. A change of $h$ at fixed $r$ bends the molecule without stretching that bond. Reflection through the hydrogen plane changes $h$ to $-h$ while preserving the energy in this field-free calculation. Retain one representative of each pair and check the equality on the original data first.

The target $y$ is the total electronic calculation including nuclear repulsion, expressed relative to the planar geometry at 1.20 Å. Multiplying the energy difference in Hartree by 627.509474 gives kcal/mol. The anchor defines the zero. A lower energy elsewhere is perfectly admissible.

```python
signed = form.pivot(index="r",columns="h",values="E").to_numpy()
np.testing.assert_allclose(signed,signed[:,::-1],atol=1e-8,rtol=0)
grid = form.loc[form.h>=0].copy().reset_index(drop=True)
anchor = (grid.r==1.20) & (grid.h==0)
E0 = grid.loc[anchor,"E_hartree"].item()
np.testing.assert_allclose(grid.E,627.509474*(grid.E_hartree-E0),atol=1e-7,rtol=0)

band = np.searchsorted(np.unique(grid.r),grid.r)
grid["split"] = np.select([band%5==2,band%5==4],["validation","test"],default="train")
assert grid.groupby("r").split.nunique().max()==1 and grid.loc[anchor,"split"].item()=="train"
print(grid.groupby("split").agg(lengths=("r","nunique"),rows=("id","size")).to_string())
data = grid.loc[grid.split=="train"].copy()
r,h,y = data[["r","h","E"]].to_numpy().T
n = len(y)
print(data.loc[data.r==1.20,["id","r","h","E"]].round(4).to_string(index=False))
```

```text
            lengths  rows
split
test              4    44
train            13   143
validation        4    44
 id   r     h      E
178 1.2 0.000 0.0000
179 1.2 0.035 0.0303
180 1.2 0.070 0.1212
181 1.2 0.105 0.2731
182 1.2 0.140 0.4865
183 1.2 0.175 0.7622
184 1.2 0.210 1.1009
185 1.2 0.245 1.5041
186 1.2 0.280 1.9730
187 1.2 0.315 2.5095
188 1.2 0.350 3.1157
```

Removing a duplicate changes the weight of a geometry. The original grid counted every nonzero height magnitude twice and every planar geometry once. In this chapter each distinct pair of length and height magnitude gets equal weight. These are different choices of a distribution, even though they use the same electronic calculations.

Every fifth bond length starting at index 2 goes to validation, and every fifth starting at index 4 goes to test. The indices start at zero after sorting lengths. This keeps all heights at a given length together. F04 will use those held-out lengths for a genuine interpolation calculation. The mathematical analysis here uses only the 143 training geometries.

## 2 · Probability as a rule for weighting structures

Imagine drawing one row uniformly from this finite training table. The quantities $R,H,Y$ are now random variables, functions that return the chosen row's length, height and relative energy. Each pair has probability $1/143$. The probability of any particular length is $11/143$ because eleven rows have that length. Restrict the draw to one length $r_i$. For any of its heights $h_j$ the conditional probability is

$$
P(H=h_j\mid R=r_i)=\frac{P(H=h_j,R=r_i)}{P(R=r_i)}
=\frac{1/143}{11/143}=\frac{1}{11}.
$$

For an observable $g$ the expectation under weights $p_k$ is $\mathbb{E}[g]=\sum_k p_k g_k$. Its variance is the expectation of the squared deviation from its mean. Expanding the square and using $\sum_k p_k=1$ gives

$$
\mathrm{Var}(Y)=\sum_k p_k(y_k-\mu)^2=\sum_k p_k y_k^2-\mu^2,
\qquad \mu=\sum_k p_k y_k.
$$

Here we know every row in the chosen population. Use a divisor of $n$ for the uniform case. The familiar $n-1$ belongs to a different problem, estimating a population variance from an independent sample using its sample mean. To see the origin of that correction, decompose the deviations about a fixed population mean $\mu_0$ as

$$
\sum_i(Y_i-\mu_0)^2=\sum_i(Y_i-\bar Y)^2+n(\bar Y-\mu_0)^2.
$$

The cross term vanishes because deviations from the sample mean sum to zero. For independent identically distributed draws with variance $\sigma^2$, the left side has expectation $n\sigma^2$ and the final term has expectation $\sigma^2$ since $\mathrm{Var}(\bar Y)=\sigma^2/n$. That leaves $(n-1)\sigma^2$ for the residual sum. A deterministic grid does not automatically satisfy this sampling model.

```python
Y = data.pivot(index="r",columns="h",values="E")
lengths = Y.index.to_numpy()
heights = Y.columns.to_numpy()
M = Y.to_numpy()
assert M.shape==(13,11)
np.testing.assert_array_equal(M.ravel(),y)
prob = np.full(n,1/n)
mu = prob@y
var = prob@((y-mu)**2)
np.testing.assert_allclose(var,prob@(y*y)-mu**2)
both_signs = np.where(h==0,1.,2.)
print("Mean, one row per magnitude / original signed grid",
      np.round([mu,np.average(y,weights=both_signs)],5),"kcal/mol")
print("Variance",round(var,5),"(kcal/mol)²")
```

```text
Mean, one row per magnitude / original signed grid [11.27041 11.32017] kcal/mol
Variance 89.29574 (kcal/mol)²
```

The two means are 11.2704 and 11.3202 kcal/mol. Neither is a thermal average. The distribution came from grid construction. An equilibrium calculation would require a physically justified ensemble with its appropriate measure and statistical weights.

## 3 · The best possible model after hiding a coordinate

Suppose the predictor sees only the length $R$. At fixed $R=r_i$ it must assign one number $a$ to all eleven energies. Add and subtract their conditional mean $m_i=\mathbb{E}[Y\mid R=r_i]$ before squaring. The cross term contains the conditional average of $Y-m_i$, which is zero. Thus

$$
\mathbb{E}[(Y-a)^2\mid R=r_i]
=\mathrm{Var}(Y\mid R=r_i)+(m_i-a)^2.
$$

The smallest loss occurs at $a=m_i$. Even a predictor that can memorize arbitrary functions of bond length cannot beat the first term on this table. Taking $a=\mu$ and averaging over lengths gives the [law of total variance](https://www.probabilitycourse.com/chapter5/5_1_5_conditional_expectation.php),

$$
\mathrm{Var}(Y)=\mathbb{E}[\mathrm{Var}(Y\mid R)]
+\mathrm{Var}(\mathbb{E}[Y\mid R]).
$$

The same derivation with $a=f(r_i)$ separates error from missing information and error from how we fit the information that remains. This result concerns squared loss. Absolute loss gives the conditional median as an optimum.

```python
mean_r = M.mean(axis=1)
spread2 = ((M-mean_r[:,None])**2).mean(axis=1)
within = spread2.mean()
between = ((mean_r-mu)**2).mean()
np.testing.assert_allclose(within+between,var)
print("Within / between",np.round([within,between],6))
print("RMSE floor with length alone",round(np.sqrt(within),6),"kcal/mol")
conditional = pd.DataFrame(dict(r_A=lengths,mean_E=mean_r,var_E=spread2,
                                planar=M[:,0],upper_height=M[:,-1]))
conditional.to_csv(out/"F03-conditional.csv",index=False)

fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.6),layout="constrained")
for j,z in enumerate(heights):
    ax.scatter(lengths,M[:,j],c=[plt.cm.viridis(z/.35)],s=17)
ax.plot(lengths,mean_r,color=ink,lw=1.5,label="Conditional mean")
ax.set(xlabel="C–O distance (Å)",ylabel="Relative energy (kcal/mol)",title="Eleven energies per length")
ax.legend(frameon=False)
for i,color in zip([0,5,12],[teal,orange,ink]):
    bx.plot(heights,M[i]-mean_r[i],marker="o",ms=3,color=color,label=f"{lengths[i]:.3f} Å")
bx.axhline(0,color="#98a6ae",lw=.8)
bx.set(xlabel="O height (Å)",ylabel="Energy minus conditional mean (kcal/mol)",
       title="Variation hidden by bond length")
bx.legend(frameon=False)
plt.show()
```

```text
Within / between [ 1.066397 88.229343]
RMSE floor with length alone 1.032665 kcal/mol
```

![F03-mathematics · result 1](figures/F03-mathematics-1.png)

In the left panel color runs from purple at zero height to yellow at 0.350 Å. The vertical stacks tighten on stretching the C–O bond. Subtracting a separate mean at each length in the right panel reveals this effect more clearly. The penalty for moving oxygen out of the plane changes with the bond length. A term that couples stretch to bending could capture this effect.

The omitted height accounts for only about 1.2% of the energy variance. Yet the minimum root mean squared error (RMSE) is **1.033 kcal/mol**. At 1.20 Å a model that always returns the conditional mean would give 1.080 kcal/mol at the planar anchor, whose true relative energy is exactly zero. An additional requirement to reproduce that anchor can only increase the length-only minimum. The floor applies to this distribution of structures and this limited input. It says nothing about random noise in Hartree–Fock calculations.

## 4 · Two vector spaces inside a molecular fit

A vector is an ordered collection of numbers with rules for addition and scalar multiplication. In physical chemistry it often represents a point in three-dimensional space. Here a useful vector instead contains one number for each of the 143 geometries.

Measure both lengths in Å and use the numerical values $x=r-1.20$ and $z=h$. A value $x=0.10$ means a stretch of 0.10 Å relative to the anchor. Consider a polynomial through degree three, omitting odd powers of the height to enforce reflection symmetry. There is no constant because the anchor must have zero energy. Collect the monomials in a **feature vector**,

$$
\phi(x,z)=(x,x^2,z^2,x^3,xz^2)^T.
$$

Each geometry gives a point in a five-dimensional feature space. A weight vector $w$ in that space assigns energy through the dot product $\phi^T w=\sum_j\phi_j w_j$. This model can curve with geometry while remaining linear in its weights.

Stack the transposed feature vectors into a matrix $X$ with 143 rows and five columns. A column $X_j$ gives the values of one basis function over all observed geometries. In the space of 143 predicted energies, every possible prediction is a linear combination of those columns,

$$
\hat y=Xw=\sum_{j=1}^{5}w_jX_j.
$$

The superscript $T$ means transpose, exchanging rows and columns. In code, `X @ w` sums over the five features and returns 143 fitted energies. The reverse operation `X.T @ e` sums over 143 geometries and returns five correlations without centering or normalization, one dot product per column. Their signs show how a residual vector $e$ lines up with each available direction.

The column space is the set of vectors obtainable this way. Its dimension is the rank, the number of independent directions. The Euclidean length of a residual $e=\hat y-y$ is $\Vert e\Vert_2=\sqrt{\sum_i e_i^2}$. Dividing by $\sqrt n$ gives RMSE. The uniform average thus translates directly into geometry in this second vector space.

```python
def basis(r,h):
    x,z = r-1.20,h
    return np.column_stack([x,x**2,z**2,x**3,x*z**2])

X = basis(r,h)
np.testing.assert_array_equal(X,basis(r,-h))
assert not X[(r==1.20)&(h==0)].any()
print("A geometry",r[0],h[0],"→",X[0].round(6))
print("Matrix shape",X.shape,"rank",np.linalg.matrix_rank(X))
print("Ranks on the plane and on the anchor length",
      np.linalg.matrix_rank(X[h==0]),np.linalg.matrix_rank(X[r==1.20]))
```

```text
A geometry 1.08 0.0 → [-0.12      0.0144    0.       -0.001728 -0.      ]
Matrix shape (143, 5) rank 5
Ranks on the plane and on the anchor length 3 1
```

The full design has rank five. On the plane only $x,x^2,x^3$ remain, so no number of additional planar calculations could identify a coefficient for $z^2$. At the anchor length only $z^2$ survives. This is one reason to inspect the geometries as carefully as the number of electronic calculations.

## 5 · Least squares as a projection

Choose the reachable vector $Xw$ nearest to the observations. If a residual has a component along a column, moving a little along that column can remove it. To see the algebra, change all weights along any vector $d$ by an amount $\epsilon$. For a loss equal to half the mean squared error,

$$
J(w+\epsilon d)=\frac{\Vert e\Vert^2}{2n}
+\frac{\epsilon}{n}d^TX^Te
+\frac{\epsilon^2}{2n}\Vert Xd\Vert^2.
$$

At the minimum, the linear term must vanish for every $d$, otherwise either a small positive or negative step reduces the loss. Thus $X^T e=0$ and $X^T Xw=X^T y$. An orthogonal projection removes all residual components along the fitted columns. [Boyd and Vandenberghe, chapters 10–13](https://stanford.edu/~boyd/vmls/) develop this geometry from vectors through model fitting.

A [singular value decomposition](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/) (SVD) makes the projection explicit. Keeping the $p$ nonzero directions,

$$
X=U S V^T,\qquad U^TU=V^TV=I_p,\qquad S=\mathrm{diag}(s_1,\ldots,s_p).
$$

Each right singular vector $v_j$ in coefficient space produces an energy vector $Xv_j=s_j u_j$. The columns of $U$ are perpendicular unit vectors in observation space. To reconstruct the closest energy vector, project $y$ onto each $u_j$ by a dot product. Recovering the weight along $v_j$ requires dividing by $s_j$.

$$
\hat y=U U^T y,\qquad
w=V S^{-1} U^T y.
$$

The first expression is a projection because applying $UU^T$ twice returns $U(U^TU)U^T=UU^T$. With dependent columns the retained-direction formula chooses the solution of smallest Euclidean norm. Adding a component in the null space changes weights without changing predictions.

```python
U,s,Vt = np.linalg.svd(X,full_matrices=False)
assert s[-1]>np.finfo(float).eps*max(X.shape)*s[0]
def project(k):
    return Vt[:k].T@((U[:,:k].T@y)/s[:k])

w = project(5)
fit = X@w
np.testing.assert_allclose(fit,U@(U.T@y),atol=1e-10)
np.testing.assert_allclose(X.T@(fit-y),0,atol=1e-10)
np.testing.assert_allclose(w,np.linalg.lstsq(X,y,rcond=None)[0],atol=1e-9)
print("Weights",w.round(4))
print("Singular values",s.round(6))
pred = data[["id","r","h","E"]].copy()
for k in range(1,6):
    pred[f"rank_{k}"] = X@project(k)
    print(k,"directions, RMSE",round(np.sqrt(np.mean((X@project(k)-y)**2)),6))
pred.to_csv(out/"F03-projections.csv",index=False)
```

```text
Weights [   33.3949  1156.22      25.2693 -2060.8877   -75.3078]
Singular values [1.179243 0.685733 0.113954 0.045602 0.008072]
1 directions, RMSE 11.821818
2 directions, RMSE 9.693533
3 directions, RMSE 1.460755
4 directions, RMSE 1.450603
5 directions, RMSE 0.168222
```

## 6 · A direction can be weak and still be essential

The singular values here span a factor of about 146. For a perturbation of the observations by $\delta y=\epsilon u_j$, the new least-squares solution changes by

$$
\delta w=\frac{\epsilon}{s_j}v_j.
$$

This is a sensitivity experiment on existing labels. We have no evidence for independent measurement noise of this size. Choose an RMS perturbation of 0.01 kcal/mol and contrast the extreme directions. The ratio $\kappa_2(X)=s_1/s_p$ is the full-column-rank condition number in these coordinates. Because $X^T X=V S^2 V^T$, constructing the normal matrix squares that ratio.

```python
eps = .01*np.sqrt(n)
for j in [0,len(s)-1]:
    perturbed = np.linalg.lstsq(X,y+eps*U[:,j],rcond=None)[0]
    change = np.linalg.norm(perturbed-w)
    np.testing.assert_allclose(change,eps/s[j],rtol=1e-9)
    print("Direction",j+1,"weight change",round(change,5))
print("Condition of X and normal matrix",np.round([s[0]/s[-1],(s[0]/s[-1])**2],2))
print("Last direction, absolute loadings",abs(Vt[-1]).round(4))

def inspect_rank(k=4,height_index=5):
    sl = h==heights[height_index]
    approx = X@project(k)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.6),layout="constrained")
    idx = np.arange(1,6)
    ax.bar(idx,s,color=np.where(idx<=k,teal,"#c9d6da"))
    ax.set(yscale="log",xticks=idx,xlabel="Singular direction",ylabel="Singular value",
           title=f"Retaining {k} of 5 directions")
    bx.axhline(0,color="#9aa8b3",lw=.8)
    bx.plot(r[sl],(approx-y)[sl],"o-",ms=4,color=orange,label=f"Rank {k}")
    bx.plot(r[sl],(fit-y)[sl],"--",lw=1.6,color=ink,label="Full fit")
    bx.set(xlabel="C–O distance (Å)",ylabel="Fitted − reference (kcal/mol)",
           title=f"O height {heights[height_index]:.3f} Å")
    bx.legend(frameon=False)
    plt.show()

inspect_rank()
```

```text
Direction 1 weight change 0.10141
Direction 5 weight change 14.81508
Condition of X and normal matrix [  146.1  21344.13]
Last direction, absolute loadings [0.0134 0.0686 0.0038 0.9975 0.0104]
```

![F03-mathematics · result 2](figures/F03-mathematics-2.png)

```python
controls = widgets.interactive(inspect_rank,
    k=widgets.IntSlider(min=1,max=5,value=4,description="Rank",continuous_update=False),
    height_index=widgets.IntSlider(min=0,max=10,value=5,description="Height ID",continuous_update=False))
display(controls)
```

The rank slider retains singular directions in order of decreasing singular value. It does not add individual monomials in the order they appear in the feature vector. Each increment adds a specific linear combination of all five. The height index selects a slice at multiples of 0.035 Å while leaving the fit unchanged.

Increasing the rank from four to five drops the training RMSE from 1.451 to **0.168 kcal/mol**. The weak direction is dominated by the cubic stretch term. Discarding it loses a real asymmetry of the electronic energy curve. A small singular value diagnoses sensitivity to label perturbations. By itself it gives no verdict on the importance of the corresponding signal. The large numerical coefficients also reflect small changes in bond length expressed in Å. A change of units can dramatically change the condition number.

## 7 · Differentiating in two different spaces

A derivative measures the linear change of a quantity per unit displacement. In the expansion of $J(w+\epsilon d)$ above, subtract $J(w)$, divide by $\epsilon$ and take the limit at zero. The coefficient of the first power gives $d^T\nabla_w J$. Differentiate once more to obtain the curvature $d^T H_w d$, where $H_w$ collects second derivatives.

$$
\nabla_w J=\frac{X^T(Xw-y)}{n},
\qquad H_w=\frac{X^TX}{n}.
$$

This Hessian acts on five weights. Its eigenvalues are $s_j^2/n$. They determine how fast an optimizer can move in F04. By contrast, differentiating the fitted energy with respect to geometry at fixed weights gives the slope of a molecular energy surface. At fixed height and with $r$ expressed numerically in Å,

$$
\frac{\partial\hat E}{\partial r}
=w_1+2w_2 x+3w_4 x^2+w_5 z^2.
$$

The slope is in kcal/mol per Å. Its negative is the generalized force along this specific constrained coordinate. Since the oxygen position contains $\sqrt{r^2-h^2}$, changing $r$ at fixed nonzero height moves oxygen along the Cartesian first axis by a factor $r/\sqrt{r^2-h^2}$ times the bond-length change. The generalized force includes this Jacobian.

For a numerical check, expand a smooth scalar function about equal positive and negative displacements. Their difference cancels even powers. Dividing by twice the displacement leaves the first derivative with a leading error quadratic in step size. For the quadratic training loss this cancellation is exact in real arithmetic.

```python
def loss(v):
    return .5*np.mean((X@v-y)**2)
def gradient(v):
    return X.T@(X@v-y)/n

trial = .7*w
d = np.array([1.,-2.,3.,1.,2.])
d /= np.linalg.norm(d)
dt = 1e-4
slope = (loss(trial+dt*d)-loss(trial-dt*d))/(2*dt)
np.testing.assert_allclose(slope,d@gradient(trial),atol=1e-9)
H = X.T@X/n
np.testing.assert_allclose((gradient(trial+dt*d)-gradient(trial-dt*d))/(2*dt),H@d,atol=1e-10)
np.testing.assert_allclose(np.linalg.eigvalsh(H),s[::-1]**2/n)
dr = 1e-5
numeric = ((basis(r+dr,h)-basis(r-dr,h))@w)/(2*dr)
x = r-1.20
analytic = w[0]+2*w[1]*x+3*w[3]*x**2+w[4]*h**2
print("Weight-space directional derivative",round(slope,6))
print("Largest geometry derivative discrepancy",abs(numeric-analytic).max())
np.testing.assert_allclose(numeric,analytic,atol=5e-7,rtol=0)
```

```text
Weight-space directional derivative -0.140296
Largest geometry derivative discrepancy 2.083554591081338e-07
```

This check establishes that the code differentiates its own polynomial correctly. Testing the physical force would require comparison to independent reference gradients or suitably converged finite differences of the electronic calculation.

The training distribution, the reachable energy vectors and the numerical stability of the fit led to three different limitations. More optimizer iterations cannot recover a hidden height. More planar calculations cannot identify the height coefficient. A better choice of coordinates can help the optimizer even when the underlying polynomial stays fixed. F04 follows that last effect one update at a time.

[Previous · Physical models and learned functions](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.md) · [Next · Optimization and regularization](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.md)
