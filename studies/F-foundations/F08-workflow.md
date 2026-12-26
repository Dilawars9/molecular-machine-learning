# F08 · A molecular screening model from reference labels to a saved predictor

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F08-workflow.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F08-workflow.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

A collaborator sends a list of candidate structures as SMILES strings. Before allocating electronic-structure calculations, they want a rough estimate of the **isotropic electronic polarizability** of each candidate. There are no optimized geometries for the new molecules. A successful calculation should return a value in a stated unit, explain how that value arose and identify cases that deserve a direct calculation.

Follow that request through an entire project. Learn a small model from archived QM9 calculations, examine one failed transfer, write a reusable model to disk and predict again from the saved representation. The final comparison includes structures where a reasonable-looking number would be misleading.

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

## 1 · Work backward from the physical quantity

A field can distort the electron density while the nuclei remain fixed. In atomic units, the energy in a weak static electric field $F$ has a Taylor expansion around zero,

$$
E(F)=E(0)-\sum_i\mu_i(0)F_i
-\frac{1}{2}\sum_{ij}\alpha_{ij}F_i F_j+O(\Vert F\Vert^3).
$$

The field derivative with a minus sign gives the dipole component. Differentiating again yields the response of component $i$ to field component $j$,

$$
\mu_i=-\frac{\partial E}{\partial F_i},\qquad
\alpha_{ij}=\frac{\partial\mu_i}{\partial F_j}
=-\frac{\partial^2 E}{\partial F_i\partial F_j}.
$$

The molecular orientations in a list of SMILES are arbitrary. For a field along a unit direction $u$, the induced response along the field is $u^T\alpha u$. In a uniform orientational average the mixed products of distinct components of $u$ vanish by symmetry. Each squared component has the same average, and their sum is one. Consequently

$$
\mathbb E_u[u^T\alpha u]=\frac{\alpha_{xx}+\alpha_{yy}+\alpha_{zz}}{3}
=\frac{\mathrm{Tr}(\alpha)}{3}.
$$

This is the scalar we will predict. It is convenient for screening but cannot recover the tensor anisotropy. The response of a clamped electronic structure also differs from a thermal average including molecular reorientation.

For a new labeling campaign, applying opposite fields along each axis cancels the odd terms. The second central difference then gives

$$
\alpha_{kk}=-\frac{E(h e_k)-2E(0)+E(-h e_k)}{h^2}+O(h^2).
$$

Six field calculations and one shared zero-field calculation suffice for this estimate. Halving $h$ reduces the leading truncation term by four and amplifies fixed energy errors by four. A small pilot with several field strengths and tight self-consistent convergence can reveal a useful plateau. The [finite-field derivation](https://manual.q-chem.com/5.2/Ch11.S14.html) and [A06 PySCF calculation](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.md) give details.

Here the numerical labels come directly from [QM9](https://doi.org/10.1038/sdata.2014.22), at B3LYP/6-31G(2df,p) on the archived structures, with polarizability in cubic bohr. The finite-field argument explains the target. It does not assert that the archive used a particular finite-difference implementation.

## 2 · Make the join testable

A geometry archive stores a long list of atoms and an offset for each molecule. A misaligned join can produce plausible-looking features and labels for entirely different molecules. First compare all record IDs in order. Then count each element independently from the coordinates and from the molecular graph. The graph contains implicit hydrogens, so make them explicit before counting. Matching element counts detects composition mismatches, though it cannot distinguish isomers.

The [extraction code](https://github.com/Dilawars9/molecular-machine-learning/blob/main/tools/geometry.py) also checks the raw SMILES and dipole before collecting the response. We will use the optimized geometries for this audit only. The predictor will use the incoming graph alone.

```python
import json
import rdkit
from rdkit import Chem
from rdkit.Chem import Draw

assert qm.id.is_unique and qm.identity.is_unique
np.testing.assert_array_equal(qm.id,geo["ids"])
target = geo["alpha"].astype(float)
assert target.shape==(len(qm),) and np.isfinite(target).all() and (target>0).all()
tr,va,random_test,family_test = [(qm.split==name).to_numpy()
    for name in ["train","validation","random","family"]]
assert np.all(np.sum([tr,va,random_test,family_test],axis=0)==1)
print("Train / validation / random / family",
      [int(mask.sum()) for mask in [tr,va,random_test,family_test]])
print("Training response quartiles in bohr³",np.quantile(target[tr],[.25,.5,.75]))
```

```text
Train / validation / random / family [3050, 653, 654, 643]
Training response quartiles in bohr³ [70.5625 76.095  80.98  ]
```

## 3 · Express a molecular hypothesis as counts

A first approximation is that each atom contributes an increment. A carbon atom in a triple bond and one in a saturated ring can experience rather different electronic environments. Add corrections for selected bond patterns, strained rings and other environments. This idea has a chemical precedent in [models based on bond increments](https://doi.org/10.1021/jp011135%2B). We fit our own scalar regression without borrowing published atomic parameters.

For counts $n_s$ of element $s$ and counts $m_p$ of graph pattern $p$, write

$$
\widehat\alpha=b+\sum_s n_s w_s+\sum_p m_p v_p.
$$

A SMARTS query consisting of one atom counts matching atoms. Thus `[r3]` counts atoms with smallest perceived ring size three. Counting occurrences of a multi-atom pattern requires specifying whether reversed matches are duplicates. We request unique atom sets. A nitrile is explicitly part of the vocabulary to make a missing chemical environment observable. Defining a column alone gives the model no examples from which to infer its effect.

We will reject disconnected, nonneutral, radical, isotopically labeled or unsupported elemental inputs. These restrictions define the scope of this example. Formal charge separation *inside a neutral molecule* is allowed and counted. Aromaticity and ring perception depend on graph processing rules, so the saved artifact records the [RDKit](https://rdkit.org/docs/RDKit_Book.html) version.

```python
atoms = ["C","H","N","O","F"]
rules = {"CC_pi":"[C]=[C]","CO_pi":"[C]=[O]","CN_pi":"[C]=[N]",
         "alkyne":"[#6]#[#6]","nitrile":"[#6]-[C]#[N]",
         "aromatic":"[a]","ring3":"[r3]","ring4":"[r4]",
         "hydroxyl":"[O;H1]","charged":"[!+0]"}
names = atoms+list(rules)

def build_encoder(elements,patterns,max_heavy):
    queries = [Chem.MolFromSmarts(pattern) for pattern in patterns]
    if any(q is None for q in queries):
        raise ValueError("Invalid model vocabulary")
    def encode(smiles):
        if not smiles or any(c.isspace() for c in smiles):
            raise ValueError("Supply one SMILES without a record name")
        m = Chem.MolFromSmiles(smiles)
        if m is None or len(Chem.GetMolFrags(m))!=1 or Chem.GetFormalCharge(m)!=0:
            raise ValueError("A single neutral graph is required")
        if any(a.GetNumRadicalElectrons() or a.GetIsotope() for a in m.GetAtoms()):
            raise ValueError("Radicals and isotope labels are outside this model")
        symbols = [a.GetSymbol() for a in Chem.AddHs(m).GetAtoms()]
        if set(symbols)-set(elements) or not 1<=m.GetNumHeavyAtoms()<=max_heavy:
            raise ValueError("Unsupported elements or size")
        features = [symbols.count(s) for s in elements]
        features.extend(len(m.GetSubstructMatches(q,uniquify=True)) for q in queries)
        return np.asarray(features,float)
    return encode

encode = build_encoder(atoms,list(rules.values()),9)
X = np.stack([encode(s) for s in qm.smiles])
offset = geo["start"][:-1]
counts = np.column_stack([np.add.reduceat(geo["Z"]==z,offset) for z in [6,1,7,8,9]])
np.testing.assert_array_equal(X[:,:5],counts)
np.testing.assert_array_equal(X[:,names.index("nitrile")]>0,qm.nitrile)
print("Training count ranges")
print(pd.DataFrame({"minimum":X[tr].min(0),"maximum":X[tr].max(0)},index=names).T.to_string())
```

```text
Training count ranges
           C     H    N    O    F  CC_pi  CO_pi  CN_pi  alkyne  nitrile  aromatic  ring3  ring4  hydroxyl  charged
minimum  1.0   0.0  0.0  0.0  0.0    0.0    0.0    0.0     0.0      0.0       0.0    0.0    0.0       0.0      0.0
maximum  9.0  18.0  7.0  4.0  3.0    3.0    3.0    3.0     3.0      0.0       9.0    9.0    9.0       4.0      2.0
```

## 4 · Fit increments and undo the scaling

Keep the repository's split by molecular identity. Train on 3,050 molecules, select the penalty using 653 validation molecules, and reserve the random and nitrile-family partitions for reporting. The comparison uses both a constant and a composition-only baseline.

For absolute loss, moving a constant slightly upward increases the loss of observations below it and decreases the loss of those above it. A median balances these contributions. Its error reveals how much of the prediction problem is solved by knowing the typical molecular response alone.

For the learned models, fit squared loss with a quadratic penalty. Standardize each column using the training mean $c$ and standard deviation $s$. For a constant column set the divisor to one. Centering then makes that column exactly zero during fitting. Let $Z$ denote the standardized design matrix. The intercept in standardized coordinates is the target mean because the columns sum to zero. The remaining stationarity condition is

$$
(Z^T Z+\lambda I)\theta=Z^T(y-\bar y\mathbf 1).
$$

We want to save coefficients that multiply raw molecular counts, so expand the fitted prediction,

$$
\bar y+\sum_j\frac{x_j-c_j}{s_j}\theta_j
=\left(\bar y-\sum_j c_j\frac{\theta_j}{s_j}\right)+\sum_j x_j\frac{\theta_j}{s_j}.
$$

The raw slope is $w_j=\theta_j/s_j$, with intercept $b=\bar y-c^Tw$. These parameters explain the model algebraically. They are coupled by valence constraints and correlated counts, so interpreting each as an independently observable atomic polarizability would go too far.

```python
def fit(A,y,penalty):
    center,scale = A.mean(0),A.std(0)
    scale[scale==0] = 1
    Z = (A-center)/scale
    G = Z.T@Z+penalty*np.eye(A.shape[1])
    theta = np.linalg.solve(G,Z.T@(y-y.mean()))
    slope = theta/scale
    intercept = float(y.mean()-center@slope)
    np.testing.assert_allclose(intercept+A@slope,y.mean()+Z@theta)
    return slope,intercept,center,scale,G

trials = []
predictions = {"median":np.full(len(qm),np.median(target[tr]))}
fits = {}
for label,A in [("atoms",X[:,:5]),("environments",X)]:
    for lam in [.01,.1,1.,10.,100.,1000.]:
        w,b,*_ = fit(A[tr],target[tr],lam)
        trials.append(dict(model=label,penalty=lam,
                           validation_mae=abs(A[va]@w+b-target[va]).mean()))
    winner = min([r for r in trials if r["model"]==label],key=lambda r:r["validation_mae"])
    fits[label] = fit(A[tr],target[tr],winner["penalty"])
    predictions[label] = A@fits[label][0]+fits[label][1]
    winner["chosen"] = True
    print(label,"selected on validation",winner)

selection = pd.DataFrame(trials)
selection["chosen"] = selection.chosen.eq(True)
selection.to_csv(out/"F08-selection.csv",index=False)
w,b,center,scale,G = fits["environments"]
penalty = next(r["penalty"] for r in trials if r["model"]=="environments" and r.get("chosen"))
assert w[names.index("nitrile")]==0
print(pd.Series(w,index=names).round(3).to_string())
```

```text
atoms selected on validation {'model': 'atoms', 'penalty': 10.0, 'validation_mae': np.float64(2.0107783479294903), 'chosen': True}
environments selected on validation {'model': 'environments', 'penalty': 0.01, 'validation_mae': np.float64(1.2981964638419832), 'chosen': True}
C           6.848
H           2.206
N           5.608
O           3.949
F           3.207
CC_pi       3.860
CO_pi       2.393
CN_pi       3.932
alkyne      6.679
nitrile     0.000
aromatic    1.585
ring3       0.369
ring4       0.274
hydroxyl    0.160
charged     3.305
```

The enriched model reaches its lowest validation MAE at the smallest tested penalty. The differences among the three smallest penalties are below 0.001 bohr³. This grid supports using a small penalty. It gives little evidence for a uniquely preferred value. The atom model selects 10. We keep both training fits fixed.

The nitrile column is zero for all training molecules. Its component in the stationarity equation reduces to $\lambda\theta_j=0$, so a positive penalty assigns exactly zero. The learned correction for a nitrile is zero even if the true physical correction is substantial.

## 5 · Define an abstention rule before opening the test labels

A graph can pass the input checks and still be outside the region where a prediction is supported. Start with coordinate-wise training minima and maxima. Any observed nitrile exceeds a maximum of zero. A molecule can also combine individually familiar counts in an unusual way, so introduce a second diagnostic.

For a new standardized row $z$, consider how much the linear fit responds to training labels. With $G=Z^TZ+\lambda I$, the fitted value is a weighted sum of those labels,

$$
\widehat y(z)=\bar y+z^T G^{-1}Z^T y.
$$

The centering term disappears because $Z^T\mathbf 1=0$. At a training row the coefficient of its own label is the corresponding diagonal entry of the ridge smoothing matrix. Extend that formula to a new row to obtain a regularized leverage diagnostic,

$$
h(z)=\frac{1}{n}+z^T G^{-1}z
=\frac{1}{n}+\sum_j\frac{(z^Tv_j)^2}{d_j+\lambda},
$$

where $v_j$ and $d_j$ are orthonormal eigenvectors and eigenvalues of $Z^TZ$. Directions with small training variation are penalized more strongly in this distance. The leverage does not give a pointwise confidence level. The model can also fail inside this region if relevant chemistry is invisible to the features.

Set the cutoff at the 95th percentile of training leverage. This is a screening policy to illustrate a trade-off. A real threshold should reflect the cost of rejecting a candidate and the consequences of a bad estimate.

```python
Z = (X-center)/scale
inverse = np.linalg.solve(G,np.eye(G.shape[0]))
def leverage(z,matrix,n):
    return 1/n+np.sum((z@matrix)*z,axis=-1)

h = leverage(Z,inverse,int(tr.sum()))
cut = float(np.quantile(h[tr],.95))
lower,upper = X[tr].min(0),X[tr].max(0)
in_range = ((X>=lower)&(X<=upper)).all(axis=1)
supported = in_range & (h<=cut)
print("Training leverage cutoff",round(cut,6))
print(pd.crosstab(qm.split,supported,colnames=["issue estimate"]).to_string())
```

```text
Training leverage cutoff 0.008442
issue estimate  False  True
split
family            643      0
random             36    618
train             152   2898
validation         35    618
```

## 6 · Audit both the numerical model and the screening decision

Keep raw predictions for every record to diagnose extrapolation. In the screening interface a failed check will suppress that raw value. For a fixed test population, let $a_i$ equal one when the rule issues an estimate. Report the fraction served and the error among served cases together,

$$
c=\frac{1}{N}\sum_i a_i,\qquad
R_{\mathrm{served}}=\frac{\sum_i a_i|y_i-\widehat y_i|}{\sum_i a_i}.
$$

When all requests are declined, the second number is undefined. An apparent improvement in accuracy on served cases may come from screening away harder examples.

```python
audit = qm[["id","split","smiles"]].copy()
audit["alpha_bohr3"] = target
for key,p in predictions.items():
    audit[key] = p
audit["in_range"],audit["leverage"],audit["served"] = in_range,h,supported
audit.to_csv(out/"F08-predictions.csv",index=False)

for mask in [random_test,family_test]:
    print("Test population",qm.split[mask].iloc[0])
    for key,p in predictions.items():
        e = p[mask]-target[mask]
        print(key,"MAE and signed bias (bohr³)",np.round([abs(e).mean(),e.mean()],3))
    for status in [True,False]:
        use = mask & (supported==status)
        score = abs(predictions["environments"][use]-target[use]).mean() if use.any() else None
        print("Served",status,"n",int(use.sum()),"MAE",round(score,3) if score is not None else "undefined")

fig,axes = plt.subplots(1,2,figsize=(10,3.9),sharey=True,layout="constrained")
for ax,mask,name in zip(axes,[random_test,family_test],["Random test","Nitrile family"]):
    for key,color in [("atoms",ink),("environments",teal)]:
        ax.scatter(target[mask],predictions[key][mask]-target[mask],
                   color=color,s=10,alpha=.48,label=key)
    ax.axhline(0,color="0.45",lw=1)
    ax.set(xlabel="Reference (bohr³)",ylabel="Prediction − reference (bohr³)",
           title=name)
axes[0].legend(frameon=False,markerscale=2)
plt.show()
```

```text
Test population random
median MAE and signed bias (bohr³) [6.504 0.763]
atoms MAE and signed bias (bohr³) [2.236 0.02 ]
environments MAE and signed bias (bohr³) [1.43  0.016]
Served True n 618 MAE 1.389
Served False n 36 MAE 2.139
Test population family
median MAE and signed bias (bohr³) [5.617 2.172]
atoms MAE and signed bias (bohr³) [2.778 1.715]
environments MAE and signed bias (bohr³) [ 3.423 -3.356]
Served True n 0 MAE undefined
Served False n 643 MAE 3.423
```

![F08-workflow · result 1](figures/F08-workflow-1.png)

On random test molecules the median, atom and enriched models give MAEs of 6.504, 2.236 and 1.430 bohr³. In the nitrile family, adding the graph patterns **worsens** MAE from 2.778 to 3.423 bohr³. The enriched model has a mean signed error of −3.356 bohr³ there. In a family that was never present in training the extra patterns change the contributions of all correlated terms.

The service would accept 618 of 654 random test structures, with MAE 1.389 bohr³. The remaining 36 have MAE 2.139 bohr³. All 643 nitriles are withheld. To support that family, collect representative calculations, define a fresh held-out panel and recheck the fit. Repeatedly editing the representation until the current family error looks small would turn those molecules into development data.

## 7 · Serialize the complete decision

A vector of slopes can silently produce incorrect answers if a loader changes atom order, implicit hydrogen handling or the order of SMARTS patterns. Save all of these conventions alongside the intercept, unit, training ranges and leverage transform. Use plain JSON for numbers and strings, with the encoding procedure defined in section 3. The file requires that encoder and the inference function below. It contains no executable Python.

```python
artifact = dict(schema="qm9-response-1",unit="bohr^3",method="B3LYP/6-31G(2df,p)",
    rdkit=rdkit.__version__,max_heavy=9,atoms=atoms,
    patterns=[[name,pattern] for name,pattern in rules.items()],names=names,
    slope=w.tolist(),intercept=b,penalty=penalty,train_size=int(tr.sum()),
    center=center.tolist(),scale=scale.tolist(),inverse=inverse.tolist(),
    minimum=lower.tolist(),maximum=upper.tolist(),cutoff=cut,
    reference_revision=rev)
model_file = out/"F08-model.json"
model_file.write_text(json.dumps(artifact,allow_nan=False,indent=2)+"\n")
print("Saved",model_file.name,model_file.stat().st_size,"bytes")

def restore(path):
    model = json.loads(path.read_text())
    if model["schema"]!="qm9-response-1" or model["unit"]!="bohr^3":
        raise ValueError("Unexpected schema or units")
    if rdkit.__version__!=model["rdkit"]:
        raise ValueError("Use the recorded RDKit version or revalidate the encoder")
    expected = model["atoms"]+[pair[0] for pair in model["patterns"]]
    if model["names"]!=expected or len(model["slope"])!=len(expected):
        raise ValueError("Feature schema mismatch")
    featurize = build_encoder(model["atoms"],[q for _,q in model["patterns"]],model["max_heavy"])
    def screen(smiles):
        x = featurize(smiles)
        z = (x-model["center"])/model["scale"]
        value = float(leverage(z,np.asarray(model["inverse"]),model["train_size"]))
        outside = (x<model["minimum"]) | (x>model["maximum"])
        if outside.any():
            reason = "Outside range of "+", ".join(np.asarray(expected)[outside])
        elif value>model["cutoff"]:
            reason = "High leverage"
        else:
            return {"alpha_bohr3":float(model["intercept"]+x@model["slope"]),"status":"Issued"}
        return {"alpha_bohr3":None,"status":reason}
    return screen

screen = restore(model_file)
for s in ["COC1CC1(O)C(C)O","CC1COC(=N)C(=N)O1","NC1C2(N)COC12C#N"]:
    print(s,screen(s))
for i in np.flatnonzero(random_test|family_test):
    result = screen(qm.smiles.iloc[i])
    assert (result["alpha_bohr3"] is not None)==supported[i]
    if supported[i]:
        np.testing.assert_allclose(result["alpha_bohr3"],audit.environments.iloc[i],atol=1e-9)
for s in ["[NH4+]","C.C","CS","[CH3]","[13CH4]"]:
    try:
        screen(s)
    except ValueError:
        continue
    raise AssertionError("Unsupported input accepted")
```

```text
Saved F08-model.json 8734 bytes
COC1CC1(O)C(C)O {'alpha_bohr3': 75.10941775955291, 'status': 'Issued'}
CC1COC(=N)C(=N)O1 {'alpha_bohr3': None, 'status': 'High leverage'}
NC1C2(N)COC12C#N {'alpha_bohr3': None, 'status': 'Outside range of nitrile'}
```

The [reusable Python module](https://github.com/Dilawars9/molecular-machine-learning/blob/main/src/molml/screening.py) contains the same three functions. In a checkout with the package installed, `from molml.screening import restore` and `screen = restore(Path("runs/F08-model.json"))` recover the saved predictor. The checked-in artifact expects the RDKit version in the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/requirements.txt). A fresh notebook writes a new artifact using its own version.

The first structure is QM9 113204. Its prediction of 75.109 bohr³ compares with 75.19 in the archive. The next two molecules illustrate different reasons to request electronic calculations. Screening one entry is now as simple as `screen(smiles)` after loading the saved model and definitions. An unsupported graph raises an error, whereas a valid graph beyond the training domain returns a reason for withholding the estimate.

## 8 · Examine a failure that passes the gate

A support rule can only inspect the features it sees. Start with QM9 97481, a diyne. Its graph passes both checks, but the reference is 109.57 bohr³ and the model gives 92.43. The count of triple bonds does not encode their separation or the full coupled electronic response of the conjugated system. That suggests a testable feature extension. One failure alone cannot prove the source of error.

Select a molecule and vary the number of displayed contributions. The bar chart shows individual products $x_jw_j$ ranked by magnitude. The intercept and any omitted terms still enter the estimate. On declined structures the displayed sum is a diagnostic of the raw extrapolation, available here only for the audit.

```python
examples = [97481,113204,55495,93188,77643,58065]
def inspect_model(record=97481,terms=7):
    i = np.flatnonzero(qm.id.to_numpy()==record).item()
    status = screen(qm.smiles.iloc[i])["status"]
    contribution = X[i]*w
    order = np.argsort(-abs(contribution),kind="stable")[:terms]
    raw = float(b+contribution.sum())
    np.testing.assert_allclose(raw,audit.environments.iloc[i])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(qm.smiles.iloc[i]),size=(500,280)))
    ax.axis("off")
    ax.set_title(f"QM9 {record}   ·   {status}\nReference {target[i]:.2f} bohr³",fontsize=11)
    bx.barh(np.arange(terms),contribution[order],color=np.where(order<5,teal,orange))
    bx.set_yticks(np.arange(terms),np.asarray(names)[order])
    bx.invert_yaxis()
    bx.set(xlabel="Term in the raw sum (bohr³)",title=f"Raw model {raw:.2f}   ·   intercept {b:.2f}")
    plt.show()

inspect_model()
```

![F08-workflow · result 2](figures/F08-workflow-2.png)

```python
model_view = widgets.interactive(inspect_model,
    record=widgets.Dropdown(options=examples,description="QM9 ID"),
    terms=widgets.IntSlider(min=3,max=12,value=7,description="Terms",continuous_update=False))
display(model_view)
```

## 9 · Carry the workflow into a research calculation

The [model card framework](https://arxiv.org/abs/1810.03993) recommends documenting intended use, performance by relevant groups and limitations. For this model a compact record would state that the input is a single small neutral molecular graph, the output is an isotropic electronic response in cubic bohr, and the intended use is triage against one computational protocol. The same record should retain the declined fraction and the failed nitrile transfer. Assessing a model only on accepted molecules conceals how many candidates it cannot serve.

A later project on vertical excitations could use this same process while replacing nearly every chemical detail. A geometry and a state definition would enter the input. State ordering, electronic character and the reference method would enter the label record. All geometries derived from a common parent would remain together when the intended transfer is to a new parent. A structural novelty check could still miss state mixing near a crossing. Testing on whole trajectories would expose a different failure mode than an error averaged over randomly mixed frames.

The foundation chapters now lead into three longer investigations. [Part A](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties) follows electronic labels and molecular features into property models. [Part B](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/B-potential-surfaces) treats geometries as inputs to energy surfaces. [Part C](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/C-trajectory-analysis) makes the time available to a prediction part of its definition.

[Previous · Validation and uncertainty](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.md) · [Continue to Part A](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties)
