from pathlib import Path
from hashlib import sha256
import json, re
import pytest
import numpy as np
import pandas as pd
import nbformat as nb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from molml.dipole import describe, atoms, fit_ridge, predict, tune
from tools.extract import extract

df = pd.read_csv("data/qm9.csv")
p = pd.read_csv("runs/predictions.csv")
X = pd.DataFrame(map(describe,df.smiles))
tr = (df.split=="train").to_numpy()
va = (df.split=="validation").to_numpy()
y = df.mu_D.to_numpy()

def test_inputs():
    for name,check in json.loads(Path("data/manifest.json").read_text())["files"].items():
        assert sha256((Path("data")/name).read_bytes()).hexdigest()==check
    assert df.id.nunique()==df.identity.nunique()==len(df)==5000
    assert df.split.value_counts().to_dict()==dict(train=3050,validation=653,random=654,family=643)
    assert X.nitrile.gt(0).equals(df.split.eq('family'))
    assert p.id.is_unique and set(p.id)==set(df.id[~(tr|va)])
    assert set(p.nearest_id)<=set(df.id[tr])
    np.testing.assert_array_equal(p.mu_D,df.set_index("id").loc[p.id,"mu_D"])

def test_representation():
    assert describe("COC")==describe("C(OC)")
    assert describe("CCO")["H"]==6
    assert describe("CCO")["hydroxyl"]==1
    assert describe("COC")["hydroxyl"]==0
    assert describe("CC#N")["nitrile"]==1
    assert describe("C#CC")["nitrile"]==0

def test_solver():
    A = X.to_numpy(float)
    keep = A[tr].std(0)>0
    scale = StandardScaler().fit(A[tr][:,keep])
    Z = scale.transform(A[:,keep])
    for lam in (0,10,1e4):
        model = fit_ridge(A[tr],y[tr],lam)
        assert np.all(model[0][~keep]==0)
        if lam:
            ref = Ridge(alpha=lam,solver="svd").fit(Z[tr],y[tr]).predict(Z)
        else:
            ref = Z @ np.linalg.lstsq(Z[tr], y[tr]-y[tr].mean(), rcond=None)[0]+y[tr].mean()
        np.testing.assert_allclose(predict(A,model),ref,atol=1e-8)
    with pytest.raises(ValueError):
        fit_ridge(A,y[:,None],1)
    with pytest.raises(ValueError):
        tune(A,y,tr,tr)

@pytest.mark.parametrize("name",["graph","counts"])
def test_rebuild(name):
    A = (X if name=="graph" else X[atoms]).to_numpy(float)
    m,g,_ = tune(A,y,tr,va)
    scrambled = y.copy()
    scrambled[~(tr|va)] = 1e4
    other,k,_ = tune(A,scrambled,tr,va)
    assert k==g
    np.testing.assert_allclose(m[0],other[0])
    assert m[1]==other[1]
    lookup = pd.Series(predict(A,m),index=df.id)
    np.testing.assert_allclose(lookup.loc[p.id],p[name],atol=1e-8)

def test_all_metrics():
    scores = pd.read_csv("runs/metrics.csv")
    assert len(scores)==8
    np.testing.assert_allclose(p["mean"], y[tr].mean())
    np.testing.assert_allclose(p["median"],np.median(y[tr]))
    for r in scores.itertuples():
        z = p[p.split==r.split]
        e = (z[r.model]-z.mu_D).to_numpy()
        assert len(e)==r.n
        np.testing.assert_allclose([np.mean(abs(e)),np.linalg.norm(e)/np.sqrt(r.n),
                                    e.mean(),np.percentile(abs(e),95)],
                                   [r.mae,r.rmse,r.bias,r.p95],atol=1e-8)
    np.testing.assert_allclose(scores.mae,[1.11501,1.09244,.90862,.83663,
                                          1.79084,1.99522,1.69057,1.85333],atol=1e-5)

def test_reading_copies():
    assert Path("src/molml/dipole.py").read_text()==extract()
    files = sorted(Path("studies").glob("A-*/A0[123456]-*.ipynb"))
    assert len(files)==6
    for f in files:
        book = nb.read(f,4)
        nb.validate(book)
        md = f.with_suffix(".md").read_text()
        for cell in book.cells:
            assert cell.source in md
            if cell.cell_type=="code":
                assert cell.execution_count
                assert all(o.output_type!="error" for o in cell.outputs)
        assert 'show_control(' in md and 'figures/' in md
        for img in re.findall(r'!\[.*?\]\((.*?)\)',md):
            assert (f.parent/img).is_file()

def test_github_math():
    for f in Path('studies').glob('*/*.md'):
        text = re.sub(r'```.*?```','', f.read_text(), flags=re.S)
        assert r'\operatorname' not in text, f
        for block in text.split('\n\n'):
            assert block.count('$') % 2 == 0, (f, block)
            if '$$' not in block:
                for inline in block.split('$')[1::2]:
                    assert inline.count('}_') < 2, "Use display math for paired subscripts after braces"
            if '$$' in block:
                assert block.startswith('$$\n') and block.endswith('\n$$'), (f, block)
