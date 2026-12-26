# F05 · Molecular representations and the information they discard

[Run in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.md) · [Foundations](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/README.md)

Two optimized molecules in QM9 have seven carbons, twelve hydrogens and two oxygens each. Both oxygens are ether oxygens. Even counting every atom together with its immediate bonded neighbors gives the same inventory in these two molecules. Yet their calculated dipole magnitudes differ by more than a debye.

We will find this pair by searching the training records, construct its fingerprints from first principles and follow a single geometry through translations, rotations, permutations and reflection. Each operation isolates a decision about the information a predictor can use. The last experiment separates a scalar measurement from a directional one, a distinction that matters as soon as we want forces or transition moments.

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

## 1 · Recover one molecule from two kinds of record

[Ramakrishnan et al.](https://doi.org/10.1038/sdata.2014.22) reported optimized geometries and calculated properties in QM9. Here `qm` is a table of 5,000 distinct connectivity identities from that project. Its `mu_D` field is the B3LYP/6-31G(2df,p) dipole **magnitude** for the corresponding geometry, in debye. It contains no direction, ensemble averaging or solvent effect.

A geometry has a variable number of atoms. The archive concatenates their coordinates in one array, so record $i$ occupies rows from `start[i]` up to but excluding `start[i+1]`. A different molecule can have a different number of rows. A graph, by contrast, has an adjacency structure and attributes such as bond order. Here parsing the SMILES gives a graph with most hydrogen counts implicit. The coordinate record has explicit hydrogens.

First check elemental composition independently in the two records. The graph and coordinates must refer to the same molecule. Common molecular identity does not guarantee common atom order. We will calculate graph and geometry summaries separately, avoiding any hidden correspondence between RDKit indices and coordinate rows.

```python
from rdkit import Chem
from rdkit.Chem import Draw
from collections import Counter, defaultdict
mols = [Chem.MolFromSmiles(s) for s in qm.smiles]
train = qm.split.eq("train").to_numpy()
y = qm.mu_D.to_numpy()

def atoms(i):
    start,stop = geo["start"][i:i+2]
    return geo["Z"][start:stop].astype(int),geo["R"][start:stop]

for i,m in enumerate(mols):
    z,R = atoms(i)
    assert R.shape==(len(z),3) and np.isfinite(R).all()
    assert Counter(a.GetAtomicNum() for a in Chem.AddHs(m).GetAtoms()) == Counter(z)
print("Matched records",len(mols),"training records",train.sum())
```

```text
Matched records 5000 training records 3050
```

## 2 · Construct a local fingerprint without hashing

Start with the chemical attributes of atom $i$. Our initial tag $t_i^{(0)}$ contains atomic number, formal charge, attached hydrogen count and an aromatic flag. At the next pass append a sorted list of pairs. Each pair contains a bond order and the neighboring atom's previous tag. For graph distance $s$ write

$$
t_i^{(s+1)}=\left(t_i^{(s)},
\mathrm{sort}\left[(b_{ij},t_j^{(s)})\right]_{j\in N(i)}\right).
$$

Sorting is the first symmetry choice. Reordering a neighbor list must leave the local environment unchanged. Retain repeated neighbors. Two identical branches and a single such branch are different environments. Each update reads only the preceding pass. Overwriting tags in place during the loop would cause later atoms to see information from farther away.

Now count occurrences of each tag $u$ at each radius $s$. The descriptor component is

$$
x_{s,u}=\sum_i \mathbf{1}\left[t_i^{(s)}=u\right].
$$

A permutation of atom labels only rearranges the sum. More formally, the initial attributes follow the permutation, the sorted neighbor multisets follow it by induction, and their counts are invariant. These two operations, local aggregation and a global sum, also appear in learned message-passing representations.

This is a transparent relative of [extended-connectivity fingerprints](https://doi.org/10.1021/ci100050t). Our exact tuples let us separate loss due to locality from loss due to a finite bit vector. [RDKit's Morgan implementation](https://www.rdkit.org/docs/cppapi/namespaceRDKit_1_1MorganFingerprints.html) has its own atom invariants, redundancy handling and options for additional chemical information. The outputs need not coincide.

```python
def graph(mol,depth=1):
    tags = [(a.GetAtomicNum(),a.GetFormalCharge(),a.GetTotalNumHs(),int(a.GetIsAromatic()))
            for a in mol.GetAtoms()]
    keys = [(0,s) for s in tags]
    for radius in range(1,depth+1):
        updated = []
        for i,a in enumerate(mol.GetAtoms()):
            edges = [(b.GetBondTypeAsDouble(),tags[b.GetOtherAtomIdx(i)]) for b in a.GetBonds()]
            updated.append((tags[i],tuple(sorted(edges))))
        tags = updated
        keys.extend((radius,s) for s in tags)
    return Counter(keys)

def fingerprint_groups(depth):
    bins = defaultdict(list)
    for i in np.flatnonzero(train):
        signature = tuple(sorted(graph(mols[i],depth).items()))
        bins[signature].append(i)
    return bins

def summarize(bins):
    ambiguous = [g for g in bins.values() if len(g)>1]
    return dict(distinct=len(bins),shared_groups=len(ambiguous),
                molecules_in_groups=sum(map(len,ambiguous)),
                largest_range_D=max((np.ptp(y[g]) for g in ambiguous),default=0.))

exact = []
for depth in range(3):
    bins = fingerprint_groups(depth)
    exact.append(dict(depth=depth,**summarize(bins)))
    if depth==1:
        pair = max(bins.values(),key=lambda g:np.ptp(y[g]))
print(pd.DataFrame(exact).round(4).to_string(index=False))
print(qm.loc[pair,["id","smiles","mu_D"]].to_string(index=False))
i,j = pair
reverse = list(reversed(range(mols[i].GetNumAtoms())))
assert graph(Chem.RenumberAtoms(mols[i],reverse),2)==graph(mols[i],2)
assert graph(mols[i],1)==graph(mols[j],1)
assert graph(mols[i],2)!=graph(mols[j],2)
print("Ether oxygen and neighbors",
      [tag for depth,tag in graph(mols[i]) if depth==1 and tag[0][0]==8])
```

```text
 depth  distinct  shared_groups  molecules_in_groups  largest_range_D
     0      1514            517                 2053           5.6560
     1      3031             18                   37           1.1734
     2      3050              0                    0           0.0000
   id        smiles   mu_D
96177 CC1CCOC2COC12 1.6376
95372 CC1COC2CCOC12 0.4642
Ether oxygen and neighbors [((8, 0, 0, 0), ((1.0, (6, 0, 1, 0)), (1.0, (6, 0, 2, 0))))]
```

The radius-one map has 3,031 distinct keys for 3,050 training molecules. Eighteen groups contain more than one identity. We deliberately select the largest dipole spread among them. This deliberate selection exaggerates the typical error. In both selected graphs each oxygen is attached to one CH and one CH₂. Radius two distinguishes the two molecules because it includes the surroundings of those carbons.

Suppose a deterministic regression predicts $p$ from their shared key. Write $\bar y=(y_i+y_j)/2$. Completing the square shows that even the best prediction must pay for this coincidence.

$$
\frac{(y_i-p)^2+(y_j-p)^2}{2}
=(p-\bar y)^2+\frac{(y_i-y_j)^2}{4}.
$$

At the midpoint the pair's root mean square error is still 0.5867 D. This floor concerns just these two labels under this descriptor. Zero shared radius-two keys within the sample does not imply perfect generalization. A table of unique identifiers could memorize every training molecule and say little about the next one.

```python
fig,axes = plt.subplots(1,2,figsize=(8.6,3.1),layout="constrained")
for ax,n in zip(axes,pair):
    ax.imshow(Draw.MolToImage(mols[n],size=(420,245)))
    ax.set_title(f"GDB {qm.id.iloc[n]}    ·    {y[n]:.4f} D")
    ax.axis("off")
plt.show()
print("Best joint prediction and minimum pair RMSE (D)",
      y[pair].mean().round(4),np.ptp(y[pair]).round(4)/2)
```

![F05-representations · result 1](figures/F05-representations-1.png)

```text
Best joint prediction and minimum pair RMSE (D) 1.0509 0.5867
```

## 3 · Separate locality, counting and finite memory

Assign a column number $k$ to each observed pair of radius and tag. To store the result in $m$ columns, we can fold column $k$ into bin $k\bmod m$. One form adds all counts in a bin. A second form stores only whether the sum is positive.

$$
c_b=\sum_{k:\ k\bmod m=b}x_k,\qquad
f_b=\mathbf{1}[c_b\ge 1].
$$

The binary version loses multiplicity even if every tag has its own bin. Two distinct tags can also collide in the same bin. That is different again from two whole molecules getting identical fingerprints. The next experiment compares the two storage schemes and counts whole-molecule collisions. We use lexicographic tag indices for an inspectable example. Their residues are correlated with chemical ordering, so the numerical collision counts depend on this particular encoding.

```python
signatures = {n:graph(mols[n],2) for n in np.flatnonzero(train)}
dictionary = sorted({k for row in signatures.values() for k in row})
column = {k:n for n,k in enumerate(dictionary)}
def compress(row,width,binary):
    bins = Counter()
    for key,count in row.items():
        bins[column[key]%width] += count
    return tuple(sorted(bins)) if binary else tuple(sorted(bins.items()))

audit = []
for width in [8,16,32,64,128,256,512,1024,len(dictionary)]:
    for binary in [False,True]:
        grouped = defaultdict(list)
        for n,row in signatures.items():
            grouped[compress(row,width,binary)].append(n)
        audit.append(dict(width=width,binary=binary,tags=len(dictionary),**summarize(grouped)))
audit = pd.DataFrame(audit)
audit.to_csv(out/"F05-folding.csv",index=False)
print(audit.to_string(index=False))
assert audit.loc[(audit.width==len(dictionary)) & ~audit.binary,"distinct"].item()==train.sum()
```

```text
 width  binary  tags  distinct  shared_groups  molecules_in_groups  largest_range_D
     8   False 12836      3031             18                   37          11.8331
     8    True 12836        42             27                 3035          22.9598
    16   False 12836      3050              0                    0           0.0000
    16    True 12836      1756            574                 1868          14.2731
    32   False 12836      3050              0                    0           0.0000
    32    True 12836      3050              0                    0           0.0000
    64   False 12836      3050              0                    0           0.0000
    64    True 12836      3050              0                    0           0.0000
   128   False 12836      3050              0                    0           0.0000
   128    True 12836      3050              0                    0           0.0000
   256   False 12836      3050              0                    0           0.0000
   256    True 12836      3050              0                    0           0.0000
   512   False 12836      3050              0                    0           0.0000
   512    True 12836      3050              0                    0           0.0000
  1024   False 12836      3050              0                    0           0.0000
  1024    True 12836      3050              0                    0           0.0000
 12836   False 12836      3050              0                    0           0.0000
 12836    True 12836      3050              0                    0           0.0000
```

### Distortion of similarity between different molecules

With eight binary columns 3,035 of 3,050 training molecules share their full code with at least one other molecule. At 32 binary columns the full fingerprints are unique here. Yet 12,836 distinct tags are being squeezed into 32 possible slots. The fingerprints may be poor for retrieving chemically similar molecules even though exact matches are gone.

For two sets of active bits $A,B$, the [Tanimoto similarity](https://www.rdkit.org/docs/GettingStartedInPython.html) measures the fraction of their union that is shared. Since the union counts each common bit only once,

$$
T(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}.
$$

If two chemically unrelated tags fold together, the intersection can grow spuriously. If shared tags collide with one another, it can also shrink. The next calculation holds the sampled molecule pairs fixed and measures the change relative to the unfolded presence vectors. This statistic probes similarity distortion even when all complete codes are unique.

```python
rng = np.random.default_rng(51)
indices = rng.choice(np.flatnonzero(train),size=(2000,2))
indices = indices[indices[:,0]!=indices[:,1]]
def overlap(width):
    sets = {n:set(compress(row,width,True)) for n,row in signatures.items()}
    return np.array([len(sets[a]&sets[b])/len(sets[a]|sets[b]) for a,b in indices])
baseline = overlap(len(dictionary))
widths = audit.loc[audit.binary,"width"].to_numpy()
distortion = np.array([np.mean(abs(overlap(m)-baseline)) for m in widths])
print(pd.DataFrame(dict(width=widths,mean_abs_change=distortion)).round(4).to_string(index=False))
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.2),layout="constrained")
for binary,color,kind in [(True,orange,"Presence"),(False,teal,"Counts")]:
    t = audit[audit.binary==binary]
    ax.plot(t.width,t.molecules_in_groups,"o-",color=color,label=kind)
ax.set(xscale="log",yscale="symlog",ylim=(0,7000),xlabel="Available columns",
       ylabel="Molecules sharing a fingerprint",title="Identical fingerprints")
ax.legend(frameon=False)
bx.plot(widths,distortion,"o-",color=ink)
bx.set(xscale="log",xlabel="Available binary columns",ylabel="Mean absolute change in T",
       title="Distortion of similarity")
plt.show()
```

```text
 width  mean_abs_change
     8           0.8098
    16           0.5330
    32           0.2949
    64           0.1526
   128           0.0764
   256           0.0413
   512           0.0203
  1024           0.0067
 12836           0.0000
```

![F05-representations · result 2](figures/F05-representations-2.png)

At 32 bits, the mean absolute change in similarity is still **0.295** despite no shared complete codes. It falls to 0.0067 at 1,024 bits for these sampled pairs. The counts above are for the training dictionary. For deployment the order and every tag-to-column mapping must persist. Rebuilding an alphabet after adding new molecules would quietly reassign old indices. A genuinely unseen tag also needs an explicit rule such as an unknown bucket, a stable hash, or a rejection with a coverage warning. High uniqueness here cannot resolve missing stereochemistry, conformers or electronic states.

## 4 · Put distance back into the representation

The two molecules each have two oxygen atoms. Measuring their separation directly uses geometry without inferring bond order. For columns $R_i$ and an orthogonal transformation $Q$ plus translation $t$,

$$
\Vert Q R_i+t-(Q R_j+t)\Vert ^2=(R_i-R_j)^T Q^T Q(R_i-R_j)=d_{ij}^2.
$$

Build a flexible expansion by evaluating distances against Gaussian windows with centers $s$ and common width $\sigma$. For each unordered element pair $A,B$, sum over the corresponding unordered atom pairs.

$$
G_{AB}(s)=\sum_{(i,j)\in\mathcal{P}_{AB}}
\exp\left[-\frac{(d_{ij}-s)^2}{2\sigma^2}\right].
$$

With distances and widths in Å these entries are dimensionless. Their derivative with respect to one contributing distance is that pair's Gaussian value times $(s-d_{ij})/\sigma^2$. A small displacement moves signal smoothly between windows. A hard histogram instead jumps at a bin edge. A width much narrower than the center spacing can leave a distance nearly invisible. A very wide window behaves more like a count.

This global pair sum borrows a radial idea from [atom-centered symmetry functions](https://doi.org/10.1063/1.3553717). It has no angular channels, local center labels or finite cutoff. Even a pooled list of all distances by element type discards which pairs share an atom.

```python
def radial(z,R,A,B,centers,width):
    a,b = np.triu_indices(len(z),k=1)
    keep = ((z[a]==A)&(z[b]==B)) | ((z[a]==B)&(z[b]==A))
    d = np.linalg.norm(R[a[keep]]-R[b[keep]],axis=1)
    return np.exp(-.5*((d[:,None]-centers)/width)**2).sum(0)

measurements = []
for n in pair:
    z,R = atoms(n)
    oxygens = [a.GetIdx() for a in mols[n].GetAtoms() if a.GetAtomicNum()==8]
    steps = Chem.GetDistanceMatrix(mols[n])[tuple(oxygens)]
    d = np.linalg.norm(R[z==8][0]-R[z==8][1])
    measurements.append(dict(id=qm.id.iloc[n],mu_D=y[n],OO_bonds=steps,OO_A=d))
print(pd.DataFrame(measurements).round(5).to_string(index=False))
```

```text
   id   mu_D  OO_bonds    OO_A
96177 1.6376       3.0 2.95941
95372 0.4642       3.0 3.17445
```

Both oxygen pairs are three bonds apart. Their distances are 2.959 and 3.174 Å. This tells us a geometry descriptor *can* separate the cases. The difference in dipole need not be caused by this one distance. In particular, opposite contributions from different parts of a molecule can cancel.

## 5 · Recover a direction and test the transformation law

An invariant descriptor predicts a scalar consistently after a rigid rotation. To see the obstruction for a vector, assume $x(QR)=x(R)$ and use only that descriptor as input to a deterministic function $g$. Its output is identical for all rotations. A physical polar vector instead requires $v(QR)=Qv(R)$. The only vector left fixed by every rotation is zero. We need orientation somewhere in the model.

One construction predicts scalar charges invariant to orientation and forms a weighted sum of coordinates. [PhysNet](https://arxiv.org/abs/1902.08408) uses learned charges in molecular predictions. For a transparent test of the algebra, place a total weight of +1 uniformly on the carbons and −1 uniformly on the oxygens. This is simply the carbon centroid minus the oxygen centroid, in Å. The weights are illustrative and have no electronic interpretation. No vector dipole labels enter this example.

$$
v(R)=\sum_i q_i R_i,\qquad
v(QR+t)=Qv(R)+t\sum_i q_i.
$$

Neutrality removes the second term. For an ion one must specify an origin for a dipole. The origin dependence follows immediately by moving the origin by $a$, which translates relative coordinates by $-a$. The resulting shift is $-a\sum_i q_i$.

NumPy stores atoms as rows, so we right-multiply the position array by the transpose of the column-vector rotation. We permute both species and coordinates consistently. The last check reflects space. A signed volume built from a fixed ordered set of four points changes sign because $\det Q=-1$. Distances cannot recover that sign. The example is an orientation test on labeled coordinates. A stereochemical descriptor would additionally need a chemically defined ordering.

```python
def centroid_arrow(z,R):
    return R[z==6].mean(0)-R[z==8].mean(0)

def rotation(angle):
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

centers = np.linspace(1.5,4.5,151)
for n,row in zip(pair,measurements):
    z,R = atoms(n)
    v = centroid_arrow(z,R)
    row["centroid_A"] = np.linalg.norm(v)
    perm = np.random.default_rng(19).permutation(len(z))
    volume6 = np.linalg.det(R[1:4]-R[0])
    assert abs(volume6)>1e-4
    for parity in [1,-1]:
        Q = rotation(57)@np.diag([parity,1,1])
        moved = R@Q.T + [3,-2,7]
        np.testing.assert_allclose(centroid_arrow(z[perm],moved[perm]),Q@v,atol=1e-12)
        np.testing.assert_allclose(radial(z[perm],moved[perm],8,8,centers,.15),
                                   radial(z,R,8,8,centers,.15),atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(moved[1:4]-moved[0]),parity*volume6)
pd.DataFrame(measurements).to_csv(out/"F05-pair.csv",index=False)
print(pd.DataFrame(measurements).round(5).to_string(index=False))
```

```text
   id   mu_D  OO_bonds    OO_A  centroid_A
96177 1.6376       3.0 2.95941     1.19324
95372 0.4642       3.0 3.17445     0.43680
```

## 6 · Follow the same molecule as its axes change

The left panel shows a projection of the actual heavy-atom coordinates. Thin lines link close heavy atoms for orientation. The teal arrow runs between the two centroids. The right panel tracks the oxygen pair response for both molecules. Rotate the molecule about the laboratory z axis. The components of the arrow change, its length and radial features stay fixed. Increase the width to see two distinct peaks become harder to distinguish. Select the other structure to see how a small centroid displacement can accompany a small dipole.

The vertical scale on the right is a feature value. Its area is not a probability. The Cartesian projection on the left hides the third component, whereas the length in the title uses all three.

```python
def orient(molecule=96177,angle=0,width=.15,mirror=False):
    n = int(qm.index[qm.id==molecule][0])
    z,R = atoms(n)
    Q = rotation(angle)@np.diag([-1 if mirror else 1,1,1])
    X = (R-R[z>1].mean(0))@Q.T
    v = centroid_arrow(z,X)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.2,4),layout="constrained")
    for a,b in zip(*np.triu_indices(len(z),k=1)):
        if min(z[a],z[b])>1 and np.linalg.norm(X[a]-X[b])<1.65:
            ax.plot(*X[[a,b],:2].T,color="#adbcc8",zorder=0)
    for element,color,name in [(6,ink,"C"),(8,orange,"O")]:
        ax.scatter(*X[z==element,:2].T,s=70,color=color,label=name)
    ax.annotate("",xy=X[z==6,:2].mean(0),xytext=X[z==8,:2].mean(0),
                arrowprops=dict(arrowstyle="-|>",color=teal,lw=2.6))
    ax.set(xlim=(-3.5,3.5),ylim=(-3.5,3.5),aspect="equal",ylabel="y (Å)",
           xlabel=f"x (Å)    ·    v = ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) Å",
           title=f"GDB {molecule}   ·   |v| = {np.linalg.norm(v):.3f} Å")
    ax.legend(frameon=False,ncol=2,loc="upper left")
    for k,color in zip(pair,[teal,orange]):
        g = radial(*atoms(k),8,8,centers,width)
        bx.plot(centers,g,color=color,lw=3 if k==n else 1.5,
                label=f"GDB {qm.id.iloc[k]}   ·   {y[k]:.4f} D")
    bx.set(xlabel="Window center (Å)",ylabel="O–O feature",ylim=(-.03,1.30),
           title=f"Radial width {width:.2f} Å")
    bx.legend(frameon=False)
    plt.show()

orient()
```

![F05-representations · result 3](figures/F05-representations-3.png)

```python
controls = widgets.interactive(orient,
    molecule=widgets.Dropdown(options=qm.id.iloc[pair].tolist(),value=96177,description="GDB ID"),
    angle=widgets.IntSlider(min=-180,max=180,step=5,value=0,description="Angle (°)",continuous_update=False),
    width=widgets.FloatSlider(min=.05,max=1.,step=.05,value=.15,description="Width (Å)",continuous_update=False),
    mirror=widgets.Checkbox(value=False,description="Reflect x"))
display(controls)
```

## 7 · Carry the symmetry test into electronic structure

For an isolated molecule without an external field the energy is invariant to rotating all nuclei. If $E(QR)=E(R)$, the chain rule gives $Q^T\nabla E(QR)=\nabla E(R)$ for each atom. Orthogonality then implies $F_i(QR)=QF_i(R)$. This explains how differentiating a smooth invariant energy can yield equivariant forces. A graph-only model constant along a bond stretch would have a zero derivative along that stretch. Optimized geometry information in a descriptor is useful only when the geometry will actually be available at inference time.

An external electric field breaks the freedom to rotate a molecule alone. Rotating both field and molecule restores the scalar energy relation. For transition dipoles there is a further electronic phase convention. Changing the sign of one real state flips the transition vector even at fixed nuclear geometry. Spatial equivariance cannot by itself resolve that ambiguity. These considerations motivate architectures such as [PaiNN](https://proceedings.mlr.press/v139/schutt21a.html) that keep directional information in their internal representations.

The next chapter holds a representation fixed and changes the rule that maps it to a prediction. This separates two potential causes of an error. Information can have disappeared before fitting, or the chosen function family can be unable to use information still present.

[Previous · Optimization and regularization](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.md) · [Next · Learning algorithms](https://github.com/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.md)
