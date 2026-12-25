# A01 · What does one molecular training example contain?

[Open in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.md)

**Predict a permanent dipole magnitude from connectivity.** Start with the atoms of a molecule whose electronic density we can compute. End with a row of integers from which that density has disappeared. What information survives that transformation?

A row has three distinct roles. Its identifier lets us recover a calculation. Its **features** are the inputs available when we make a prediction. Its **target** is a quantity we will know only for reference calculations. Our target is the magnitude in debye at the QM9 reference geometry. A solution-phase measurement or a thermal average would define a different problem.

[Read the study](https://github.com/Dilawars9/molecular-machine-learning/tree/main/studies/A-molecular-properties) · [Data provenance](https://github.com/Dilawars9/molecular-machine-learning/tree/main/data)

## Start a clean calculation

In Colab choose a CPU runtime and run in order. Locally use the [reference environment](https://github.com/Dilawars9/molecular-machine-learning/blob/main/REPRODUCING.md). The first cell installs the chemistry tools in Colab. The numerical libraries already supplied there may differ from the reference versions. The checks below compare calculations directly.

```python
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "rdkit==2025.9.3", "ipywidgets>=8", "pyscf==2.12.1"])
    from google.colab import output
    output.enable_custom_widget_manager()

from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from rdkit import Chem, rdBase
from rdkit.Chem import Draw, rdMolDescriptors
import sklearn

print("NumPy", np.__version__, "RDKit", rdBase.rdkitVersion, "sklearn", sklearn.__version__)
plt.rcParams.update({"figure.dpi":110, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "axes.labelcolor":"#20364b", "font.size":10})
teal, ink, orange = "#007970", "#243b61", "#cb531c"

def read_bytes(name, expected):
    base = "https://raw.githubusercontent.com/Dilawars9/molecular-machine-learning/"
    revision = "a454797d21a80b0d0047495ae52cdfb4d81bf1ee"
    for root in (Path.cwd(), *Path.cwd().parents):
        path = root / "data" / name
        if path.is_file() and (root/"tools/subset.py").is_file():
            payload = path.read_bytes()
            break
    else:
        with urlopen(base + revision + "/data/" + name, timeout=45) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Data changed: {name}")
    return payload

df = pd.read_csv(BytesIO(read_bytes("qm9.csv",
    "4476c52865859a67ced562da90583b4f48d0a97f697651c511041508162ebe22")))
assert len(df) == df.id.nunique() == df.identity.nunique() == 5000
assert df.mu_D.ge(0).all() and np.isfinite(df.mu_D).all()
print(df.split.value_counts().to_string())
train = df.split.eq("train").to_numpy()
valid = df.split.eq("validation").to_numpy()
y = df.mu_D.to_numpy(float)
```

```text
NumPy 2.4.3 RDKit 2025.09.3 sklearn 1.7.2
split
train         3050
random         654
validation     653
family         643
```

## 1 · Recover a label from a wave function

For fixed nuclei, choose a common origin $\mathbf O$. Work in atomic units until the final conversion. The charge density has positive nuclear point charges and a negative electronic contribution. Integrating position against this signed density gives

$$
\boldsymbol{\mu}(\mathbf O)=\sum_A Z_A(\mathbf R_A-\mathbf O)
-\int(\mathbf r-\mathbf O)\rho(\mathbf r)\,d^3r.
$$

Here $\rho$ counts electrons and integrates to $N_e$. Shifting the origin by $\mathbf a$ changes the answer by $-(\sum_A Z_A-N_e)\mathbf a$. A neutral molecule therefore gives a useful cancellation test. A charged molecule requires a specified origin. Under a rotation $Q$, a vector becomes $Q\boldsymbol\mu$ while the magnitude is unchanged because $Q^\mathsf T Q=I$.

For a real restricted determinant, write $\psi_i=\sum_p\chi_p C_{pi}$. Expanding $\rho=\sum_i f_i\psi_i^2$ gives

$$
D_{pq}=\sum_i C_{pi} f_i C_{qi},\qquad
\rho(\mathbf r)=\sum_{pq}D_{pq}\chi_p(\mathbf r)\chi_q(\mathbf r).
$$

The occupied spatial orbitals already carry $f_i=2$. Multiplying by two again doubles the electronic term. In a nonorthogonal basis the electron count is $\sum_{pq}D_{pq}S_{qp}$, where $S_{qp}=\langle\chi_q|\chi_p\rangle$. Insert the same expansion in the first moment and collect one matrix per Cartesian direction.

$$
r^k_{qp}=\langle\chi_q|r_k-O_k|\chi_p\rangle,\qquad
\mu_k=\sum_A Z_A(R_{Ak}-O_k)-\sum_{pq}D_{pq}r^k_{qp}.
$$

The repeated indices `p,q` disappear in the contraction. The free `k` leaves three numbers. In NumPy, `C * occ` broadcasts occupations along columns. Multiplication by `C.T` performs the orbital sum. PySCF accepts input geometries in Å and `atom_coords()` returns bohr by default. Mixing the two length units spoils the nuclear–electronic cancellation.

Use deliberately inexpensive RHF/6-31G calculations to test this operator. These three geometries are independent diagnostics and never enter the fitted dataset. See the [PySCF dipole implementation](https://github.com/pyscf/pyscf/blob/v2.12.1/pyscf/scf/hf.py) and [integral interface](https://pyscf.org/pyscf_api_docs/pyscf.gto.html).

```python
from pyscf import gto, scf, lib
from pyscf.data import nist
if lib.num_threads() > 1:
    lib.num_threads(1)
systems = {
 "CO2": ("O C O", [[0,0,-1.16],[0,0,0],[0,0,1.16]]),
 "H2O": ("O H H", [[0,0,0],[0,.757,.586],[0,-.757,.586]]),
 "H2CO": ("C O H H", [[0,0,0],[0,0,1.21],[0,.94,-.59],[0,-.94,-.59]])
}

def moment(symbols, xyz, origin=(0,0,0), detail=False):
    mol = gto.M(atom=list(zip(symbols.split(), xyz)), basis="6-31g",
                unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    assert mf.converged
    C, occ = mf.mo_coeff, mf.mo_occ
    D = (C * occ) @ C.T
    S = mol.intor("int1e_ovlp")
    assert np.allclose(D, mf.make_rdm1())
    assert abs(np.trace(D @ S) - mol.nelectron) < 1e-8
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    nuclear = mol.atom_charges() @ (mol.atom_coords() - np.array(origin))
    electronic = -np.einsum("pq,kqp->k", D, r)
    mu = (nuclear + electronic) * nist.AU2DEBYE
    reference = mf.dip_moment(unit="Debye", verbose=0)
    np.testing.assert_allclose(mu, reference, atol=2e-7)
    if detail:
        print("C, D, r shapes", C.shape, D.shape, r.shape)
        print("Tr(D), Tr(DS)", np.trace(D).round(5), np.trace(D@S).round(5))
        print("Nuclear and electronic terms in a.u.", nuclear.round(5), electronic.round(5))
    return mu

moments = {s: moment(*g, detail=s=="H2O") for s,g in systems.items()}
for s, v in moments.items():
    print(s, v.round(6), "magnitude", round(np.linalg.norm(v),6), "D")
assert np.linalg.norm(moments["CO2"]) < 1e-6
```

```text
C, D, r shapes (13, 13) (13, 13) (3, 13, 13)
Tr(D), Tr(DS) 6.7287 10.0
Nuclear and electronic terms in a.u. [0.      0.      2.21476] [ 0.       0.      -1.17993]
CO2 [-0.  0.  0.] magnitude 0.0 D
H2O [0.       0.       2.630272] magnitude 2.630272 D
H2CO [ 0.        0.       -3.026122] magnitude 3.026122 D
```

A centrosymmetric structure offers a stringent sign and symmetry check. Water offers a finite vector. Now move the origin in bohr, then physically rotate all water coordinates. Atomic positions are stored as rows so their transformation is $RQ^\mathsf T$. A dipole stored as a length-three vector uses `Q @ mu`.

```python
Q = np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
names, R = systems["H2O"]
shifted = moment(names, R, origin=(2.,-1.,.4))
rotated = moment(names, np.array(R) @ Q.T)
np.testing.assert_allclose(shifted, moments["H2O"], atol=1e-6)
np.testing.assert_allclose(rotated, Q @ moments["H2O"], atol=1e-6)
print("Shifted origin, rotated geometry (D)", shifted.round(6), rotated.round(6))
```

```text
Shifted origin, rotated geometry (D) [-0.        0.        2.630272] [ 2.630272 -0.       -0.      ]
```

## 2 · Follow one original record into the table

The [QM9 paper](https://doi.org/10.1038/sdata.2014.22) and [file specification](https://doi.org/10.6084/m9.figshare.978904_D7) describe B3LYP/6-31G(2df,p) reference data. Count lines from zero. Line 0 gives the atom count. Line 1 contains `gdb`, index, three rotational constants and then the dipole. The next $N$ lines contain atom, coordinates and partial charge. Frequencies follow. Of the two SMILES fields on the next line we use the first, the source connectivity.

The first five tokens of the property line are easy to miscount. Comparing the extracted value with a known record prevents a silent column shift into polarizability. QM9 supplies a magnitude here. It is impossible to recover the three components from this scalar alone.

```python
lines = read_bytes("record.xyz",
    "0fb92a2e4710529b60a6e5b27703e8dd67cebc5166a8bfad4c8650a382231ac7").decode().splitlines()
n = int(lines[0])
tokens = lines[1].split()
i, mu = int(tokens[1]), float(tokens[5])
s = lines[n+3].split()[0]
row = df.loc[df.id.eq(i)].iloc[0]
assert row.split == "train" and row.smiles == s and row.mu_D == mu
assert Chem.AddHs(Chem.MolFromSmiles(s)).GetNumAtoms() == n
print(lines[1], lines[2], lines[n+3], sep="\n")
print(row.to_string())
display(Draw.MolToImage(Chem.MolFromSmiles(s), size=(340,210)))
```

```text
gdb 124996	2.20726	1.60207	0.97732	2.9603	72.11	-0.2246	0.0054	0.23	1182.4902	0.136134	-455.146919	-455.137952	-455.137008	-455.180629	33.007
C	 0.1900276438	 1.5428611519	 0.1572448434	-0.495317
CC1=C(CO)C(N)=NO1	Cc1c(CO)c(N)no1
id                     124996
smiles      CC1=C(CO)C(N)=NO1
identity        Cc1onc(N)c1CO
mu_D                   2.9603
nitrile                     0
split                   train
```

![A01-data · result 1](figures/A01-data-1.png)

For ID 124996 the parser reads 17 atoms and 2.9603 D. The next token, 72.11, is the polarizability in cubic bohr. A one-column indexing mistake would silently turn this into another learning problem.

The coordinates, partial charges, HOMO, LUMO and polarizability are excluded from the predictor. Obtaining them would require the expensive calculation our screening task is intended to avoid. A separate experiment could explicitly budget for a cheap quantum calculation. Including the GDB index would also allow the model to exploit enumeration order.

## 3 · Define the tests before looking at the labels

A split is a physical assertion about the next molecule. A random non-nitrile test estimates interpolation among other sampled non-nitriles. Holding out the entire nitrile family asks what happens when a polar motif was absent throughout development. Neither design tests large biomolecules, new elements or different solvents.

The [extraction code](https://github.com/Dilawars9/molecular-machine-learning/blob/main/tools/subset.py) excludes flagged geometries and difficult cases, ranks eligible IDs by a fixed hash, and keeps 5,000 distinct canonical connectivities. This avoids taking a prefix ordered by molecular size. Removing repeated identities before splitting prevents the same connectivity appearing on both sides. This conservative choice collapses stereoisomers and does not standardize tautomers.

Reconstruct the split from structures alone. Hashing the string `split1/` followed by a canonical identity produces a deterministic ordering independent of file order. An indicator of the form `df.split.eq("train")` gives one Boolean per row. Only those positions enter a training fit.

```python
molecules = [Chem.MolFromSmiles(z) for z in df.smiles]
assert all(m is not None and Chem.GetFormalCharge(m)==0 for m in molecules)
keys = [Chem.MolToSmiles(m, isomericSmiles=False) for m in molecules]
assert keys == df.identity.tolist()
cn = Chem.MolFromSmarts("[#6]-[C]#[N]")
family = np.array([m.HasSubstructMatch(cn) for m in molecules])
assert np.array_equal(family, df.nitrile.astype(bool))
pool = sorted(np.flatnonzero(~family),
              key=lambda j: sha256(("split1/"+keys[j]).encode()).hexdigest())
a, b = round(.70*len(pool)), round(.85*len(pool))
role = np.full(len(df), "family", dtype=object)
role[pool[:a]], role[pool[a:b]], role[pool[b:]] = "train", "validation", "random"
assert np.array_equal(role, df.split)
print(pd.crosstab(df.split, family, colnames=["nitrile"]).to_string())
```

```text
nitrile     False  True
split
family          0    643
random        654      0
train        3050      0
validation    653      0
```

## 4 · Turn a graph into numbers

A molecule has a variable number of atoms. A linear model needs a fixed number of columns in a fixed order. Begin with counts of C, H, N, O and F. Hydrogen is frequently implicit in SMILES, so we add it before counting. For the second representation count graph matches with [SMARTS patterns](https://www.rdkit.org/docs/GettingStartedInPython.html#substructure-searching). `[#6]` matches carbon by atomic number, `[C]` aliphatic carbon, and `[r3]` an atom in a three-membered smallest ring. Counting ring atoms and counting rings give different values.

These deliberately simple patterns overlap. One C–F bond may also be counted through elemental F. `amine_like` is an operational query with exceptions, not a complete chemical taxonomy. Redundant columns will give us a real numerical issue to solve in A02. The nitrile column provides a second diagnostic. It is exactly zero during training.

```python
# Shared implementation · count atoms and local environments
atoms = ["C", "H", "N", "O", "F"]
patterns = {
    "carbonyl": "[C]=[O]", "hydroxyl": "[O;H1]", "ether": "[O;X2;H0]([#6])[#6]",
    "amine_like": "[N;X3;!$(N-C=O)]", "aromatic_N": "[n]",
    "C_F": "[#6]-F", "C_N": "[#6]-[#7]", "C_O": "[#6]-[#8]",
    "N_O": "[#7]~[#8]", "C_eq_N": "[C]=[N]", "C_eq_C": "[C]=[C]",
    "ring3": "[r3]", "aromatic": "[a]", "branched_C": "[C;D3,D4]",
    "nitrile": "[#6]-[C]#[N]"
}
queries = {k: Chem.MolFromSmarts(v) for k,v in patterns.items()}

def describe(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(smiles)
    symbols = [a.GetSymbol() for a in Chem.AddHs(m).GetAtoms()]
    counts = {s:symbols.count(s) for s in atoms}
    counts.update({k:len(m.GetSubstructMatches(q)) for k,q in queries.items()})
    return counts

X = pd.DataFrame([describe(s) for s in df.smiles])
assert X.nitrile.gt(0).equals(df.split.eq("family"))
assert X.loc[train, "nitrile"].sum() == 0
print(X.shape)
print(X.loc[row.name].to_string())
assert X.loc[row.name, atoms].sum() == n
assert describe(Chem.MolToSmiles(molecules[row.name],doRandom=True)) == describe(s)
```

```text
(5000, 20)
C             5
H             8
N             2
O             2
F             0
carbonyl      0
hydroxyl      1
ether         0
amine_like    1
aromatic_N    1
C_F           0
C_N           1
C_O           1
N_O           1
C_eq_N        0
C_eq_C        0
ring3         0
aromatic      5
branched_C    0
nitrile       0
```

## 5 · A lower bound that no model can beat with these inputs

Suppose two molecules have exactly the same five counts and measured labels $a,b$. Every deterministic predictor of just those counts returns the same $c$ on both. Completing the square gives

$$
\frac{(a-c)^2+(b-c)^2}{2}
=\left(c-\frac{a+b}{2}\right)^2+\frac{(a-b)^2}{4}.
$$

The minimum pair MSE is the last term. For more than two rows the optimal common value is their group mean. Summing within-group squared deviations and dividing by the total number of training rows gives the empirical minimum MSE on these rows for *any* composition-only function. It is an optimistic in-sample limit. It places no universal lower bound on another population.

Find an actual pair using **training labels only**. The first view deliberately selects a large contrast to make the issue visible.

```python
dev = X.loc[train,atoms].copy()
dev["mu"] = y[train]
by_formula = dev.groupby(atoms)["mu"]
minimum = np.mean((dev.mu - by_formula.transform("mean"))**2)
pairs = [(int(v.idxmin()), int(v.idxmax())) for _,v in by_formula if len(v)>1]
pairs.sort(key=lambda ij: y[ij[1]]-y[ij[0]], reverse=True)
i,j = pairs[0]
print("Formula groups", by_formula.ngroups, "empirical RMSE floor (D)", round(np.sqrt(minimum),4))
print(df.loc[[i,j],["id","smiles","mu_D"]].to_string(index=False))
print("Pair MSE floor (D²)", round((y[i]-y[j])**2/4,4))
assert np.array_equal(X.loc[i,atoms], X.loc[j,atoms])
```

```text
Formula groups 255 empirical RMSE floor (D) 1.17
    id                 smiles    mu_D
118182         CC(CCO)OC(N)=O  2.2247
101807 [NH3+]CC(O)CCC([O-])=O 22.9605
Pair MSE floor (D²) 107.4934
```

## 6 · Explore the collisions

Move through pairs ranked by dipole difference. Switch between composition and connectivity. The bars show exactly what enters the fitting matrix. Black molecular bonds and colored heteroatoms belong to 2D drawings, so the drawing orientation has no relationship to the reference dipole direction.

```python
def compare_pair(rank=1, representation="connectivity"):
    i,j = pairs[rank-1]
    cols = list(X) if representation=="connectivity" else atoms
    fig, panel = plt.subplots(1,3, figsize=(11,4), width_ratios=[1,1,1.45],layout="constrained")
    for k,index in enumerate([i,j]):
        ax = panel[k]
        ax.imshow(Draw.MolToImage(molecules[index],size=(320,260)))
        ax.set_title(f"QM9 {df.id[index]}  ·  {y[index]:.3f} D", color=[ink,orange][k])
        ax.axis("off")
    ax=panel[2]
    pos=np.arange(len(cols))
    for k,index in enumerate([i,j]):
        ax.barh(pos+(k-.5)*.39,X.loc[index,cols],.38,color=[ink,orange][k])
    ax.set_yticks(pos,cols,fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Count per molecule")
    plt.show()

compare_pair()
```

![A01-data · result 2](figures/A01-data-2.png)

```python
def show_control(fn, **controls):
    panel = widgets.interactive(fn, **controls)
    display(panel)
    return panel
control = show_control(compare_pair,
    rank=widgets.IntSlider(min=1,max=len(pairs),value=1,continuous_update=False),
    representation=["connectivity","composition"])
```

At rank 1, QM9 101807 has formal ammonium and carboxylate centers despite its zero total charge. Its 22.9605 D is consistent with strong charge separation. The comparison with QM9 118182 (2.2247 D) was selected for contrast. It does not establish a typical isomer difference, and the drawing alone cannot reproduce the 3D charge distribution. For an unusual target, inspect the original geometry and electronic convergence before declaring a bad label. Retain the record under our stated filters.

The differing columns offer the next model a way to distinguish these particular structures. They still discard relative bond orientations and conformational averaging. A vector sum can cancel even when the number of polar groups grows. This physical limitation will reappear in the residuals.

**Transfer to another calculation.** For conformers of one molecule, every graph feature above could stay fixed. Grouping solely by connectivity would put the entire conformational series in a single partition. A coordinate-dependent representation and a split by geometry region or independent trajectory would be essential.

[Continue to A02 · Ridge regression](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.md)
