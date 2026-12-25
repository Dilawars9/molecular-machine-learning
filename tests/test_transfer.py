"""Round-trip checks for the geometry, ensemble and response studies."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

df = pd.read_csv("data/qm9.csv")
archive = Path("data/geometry.npz")
with np.load(archive, allow_pickle=False) as data:
    ids, z, R, start, alpha = [data[key] for key in ("ids","Z","R","start","alpha")]

def test_geometry_identity_and_units():
    assert sha256(archive.read_bytes()).hexdigest() == (
        "259cd2d8cec213ef1ef85178ccc7b3edd560a7ea31c5f0fe689cf9b70f6cfc08")
    np.testing.assert_array_equal(ids,df.id)
    assert R.shape==(len(z),3) and np.isfinite(R).all()
    assert len(start)==len(ids)+1 and start[0]==0 and start[-1]==len(R)
    for s,a,b in zip(df.smiles,start[:-1],start[1:]):
        m=Chem.AddHs(Chem.MolFromSmiles(s))
        assert sorted(z[a:b])==sorted(atom.GetAtomicNum() for atom in m.GetAtoms())
    lines=Path("data/record.xyz").read_text().splitlines()
    j=np.flatnonzero(ids==int(lines[1].split()[1]))[0]
    xyz=np.array([line.split()[1:4] for line in lines[2:2+int(lines[0])]],float)
    np.testing.assert_allclose(xyz,R[start[j]:start[j+1]])
    assert alpha[j]==float(lines[1].split()[6])

@pytest.mark.parametrize("chapter,models",[
    ("A04",["counts","counts+bits","counts+3D","all"]),
    ("A05",["ridge","stumps","forest","boost"]),
    ("A06",["mean","size","elements","graph","per_atom"])])
def test_reconstruct(chapter,models):
    p=pd.read_csv(f"runs/{chapter}-predictions.csv")
    scores=pd.read_csv(f"runs/{chapter}-metrics.csv").set_index(["model","split"])
    ref=df.assign(alpha=alpha)
    ref=ref[ref.split.isin(["random","family"])]
    target="alpha" if chapter=="A06" else "mu_D"
    np.testing.assert_array_equal(ref.id,p.id)
    np.testing.assert_array_equal(ref.split,p.split)
    np.testing.assert_allclose(ref[target],p[target])
    assert len(scores)==2*len(models) and scores.index.is_unique
    for key in models:
        for split,tab in p.groupby("split"):
            row=scores.loc[(key,split)]
            e=(tab[key]-tab[target]).to_numpy()
            for metric,val in dict(mae=abs(e).mean(),p95=np.quantile(abs(e),.95),
                                   bias=e.mean(),rmse=np.mean(e**2)**.5).items():
                if metric in row:
                    assert row[metric]==pytest.approx(val,abs=1e-7)
    if chapter!="A06":
        old=pd.read_csv("runs/predictions.csv")
        np.testing.assert_array_equal(p.id,old.id)
        np.testing.assert_allclose(p[models[0]],old.graph,atol=1e-8)
    else:
        assert np.isclose(scores.loc[("graph","random"),"mae"],1.57681546)

def test_learning_curves():
    data=pd.read_csv("runs/A05-learning.csv")
    assert data.groupby(["seed","model","size"]).size().eq(1).all()
    assert len(data)==24 and data["size"].max()==(df.split=="train").sum()
    assert (data[["train","validation"]]>0).all().all()
