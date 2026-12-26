"""Independent recovery of the numerical claims and links in the foundations."""
import ast
import inspect
import json
from hashlib import sha256
from pathlib import Path
import re

import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist
from sklearn.linear_model import Ridge
from molml import screening

directory = Path("studies/F-foundations")
qm = pd.read_csv("data/qm9.csv")
train = qm.split.eq("train").to_numpy()
with np.load("data/geometry.npz",allow_pickle=False) as g:
    Z,R,start,alpha = (g[key] for key in ("Z","R","start","alpha"))
    np.testing.assert_array_equal(g["ids"],qm.id)


def load(stem):
    return pd.read_csv(f"runs/{stem}.csv")


def test_f01_conditional_means_and_occupancy():
    table = load("F01-dipoles")
    count = np.add.reduceat((Z>=7).astype(int),start[:-1])
    np.testing.assert_array_equal(count,table.hetero)
    np.testing.assert_array_equal(table.id,qm.id)
    lookup = qm.loc[train].groupby(count[train]).mu_D.mean()
    expected = lookup.loc[count].to_numpy()
    np.testing.assert_allclose(expected,table.pred_D)
    for row in load("F01-scores").itertuples():
        keep = qm.split==row.split
        p = qm.mu_D[train].mean() if row.model=="constant" else expected[keep]
        d = p-qm.mu_D[keep]
        assert len(d)==row.n
        np.testing.assert_allclose([abs(d).mean(),np.sqrt((d**2).mean()),d.mean()],
                                   [row.mae_D,row.rmse_D,row.bias_D],atol=1e-10)
    occ = load("F01-occupancy")
    pop = pd.read_csv("runs/C04-populations.csv").iloc[:501]
    np.testing.assert_allclose(occ.fraction,pop.active)
    np.testing.assert_array_equal(occ.excited,pop.active_count)
    assert occ.n.eq(200).all()


def test_f02_independent_fit_and_torque():
    scan = pd.read_csv("data/ethanol.csv")
    table = load("F02-curve")
    np.testing.assert_allclose(table.E,scan.E)
    phi = np.deg2rad(scan.phi.to_numpy())
    train_angle = scan.phi%30==0
    assert (table.split.eq("train")==train_angle).all()
    assert table.groupby(table.phi.abs()).split.nunique().max()==1
    order = load("F02-orders").set_index("order").validation_rmse.idxmin()
    assert order==6
    # cos(k*phi) = T_k(cos(phi)). Fit with the Chebyshev polynomial implementation.
    from numpy.polynomial import Chebyshev
    model = Chebyshev.fit(np.cos(phi[train_angle]),scan.E[train_angle],order,domain=[-1,1])
    np.testing.assert_allclose(model(np.cos(phi)),table.prediction,atol=1e-10)
    off = load("F02-offgrid").set_index("model")
    assert off.angle_deg.eq(37).all() and 37 not in set(scan.phi)
    x = np.deg2rad(37)
    predicted = [model(np.cos(x)),model.deriv()(np.cos(x))*np.sin(x)]
    np.testing.assert_allclose(predicted,off.loc["periodic"].to_numpy()[1:])
    np.testing.assert_allclose(predicted,off.loc["RHF"].to_numpy()[1:],atol=2e-4)
    assert abs(off.torque_kcal_mol_rad.RHF-off.torque_kcal_mol_rad.ripple)>1.4


def test_f03_f04_projection_and_ridge():
    raw = pd.read_csv("data/formaldehyde.csv").query("h >= 0")
    f = load("F04-predictions")
    np.testing.assert_array_equal(raw.id,f.id)
    assert len(f)==231 and f.groupby("r").split.nunique().max()==1
    u = f.split=="train"
    v = f.split=="validation"
    assert (u.sum(),v.sum(),(~(u|v)).sum()) == (143,44,44)
    x,h = raw.r.to_numpy()-1.20,raw.h.to_numpy()
    X = np.c_[x,x*x,h*h,x**3,x*h*h]
    y = raw.E.to_numpy()
    p = load("F03-projections")
    np.testing.assert_array_equal(f.id[u],p.id)
    U = np.linalg.svd(X[u],full_matrices=False)[0]
    for k in range(1,6):
        expected = U[:,:k]@(U[:,:k].T@y[u])
        np.testing.assert_allclose(expected,p[f"rank_{k}"],atol=1e-9)
    spread = f[u].groupby("r").E.var(ddof=0)
    np.testing.assert_allclose(spread,load("F03-conditional").var_E)
    assert np.sqrt(spread.mean()) == pytest.approx(1.032665,abs=1e-6)
    search = load("F04-penalties")
    assert search.penalty[search.selected].item()==search.loc[search.validation_rmse.idxmin(),"penalty"]==.001
    normalized = X/np.sqrt(np.mean(X[u]**2,axis=0))
    for row in search.itertuples():
        model = Ridge(alpha=u.sum()*row.penalty,fit_intercept=False,solver="svd")
        pred = model.fit(normalized[u],y[u]).predict(normalized)
        assert np.sqrt(np.mean((pred[v]-y[v])**2)) == pytest.approx(row.validation_rmse)
        if row.selected:
            np.testing.assert_allclose(pred,f.ridge,atol=1e-9)
        if row.penalty==0:
            np.testing.assert_allclose(pred,f.least_squares,atol=1e-9)


def test_f05_pair_and_feature_folding():
    for item in load("F05-pair").itertuples():
        i = qm.index[qm.id==item.id].item()
        sl = slice(start[i],start[i+1])
        assert train[i] and item.mu_D==qm.mu_D[i]
        xyz,z = R[sl],Z[sl]
        assert pdist(xyz[z==8]).item() == pytest.approx(item.OO_A)
        assert np.linalg.norm(xyz[z==8].mean(0)-xyz[z==6].mean(0)) == pytest.approx(item.centroid_A)
    counts = load("F05-folding")
    assert counts[counts.binary].set_index("width").distinct.loc[[8,16,32]].tolist()==[42,1756,3050]


def test_f06_features_selection_and_metrics():
    p = load("F06-predictions")
    np.testing.assert_array_equal(qm.id,p.id)
    np.testing.assert_allclose(alpha,p.alpha)
    search = load("F06-search")
    for _,values in search.groupby("model"):
        assert values[values.selected].setting.item()==values.loc[values.validation.idxmin(),"setting"]
    counts = np.stack([np.add.reduceat(Z==z,start[:-1]) for z in [1,6,7,8,9]],axis=1)
    radial = []
    for l,r in zip(start[:-1],start[1:]):
        distances = pdist(R[l:r][Z[l:r]>1])[:,None]
        radial.append(np.exp(-.5*((distances-[1.4,2.4,3.4,4.4])/.35)**2).sum(0))
    X = np.column_stack([counts,radial])
    X = (X-X[train].mean(0))/X[train].std(0)
    ref = Ridge(alpha=.1).fit(X[train],alpha[train])
    np.testing.assert_allclose(ref.predict(X),p.ridge,atol=1e-8)
    for entry in load("F06-scores").itertuples():
        group = p[p.split==entry.split]
        error = group[entry.model]-group.alpha
        assert len(error)==entry.n
        np.testing.assert_allclose([abs(error).mean(),np.sqrt((error**2).mean()),error.mean()],
                                   [entry.mae,entry.rmse,entry.bias],atol=1e-9)


def test_f07_leakage_and_coverage():
    demo = load("F07-leakage")
    assert set(demo.id)<=set(qm.id[train]) and demo.copied.sum()==300
    assert demo.contaminated_D[demo.copied].max()==0
    assert demo.honest_D.mean()>demo.contaminated_D.mean()
    f = load("F07-intervals")
    assert set(f.nearest_id)<=set(qm.id[train]) and set(f.id)==set(qm.id[~train])
    res = (f.mu_D-f.estimate_D).abs()
    cal = np.sort(res[f.split=="validation"])
    radius = cal[int(np.ceil(.90*(len(cal)+1)))-1]
    assert radius==pytest.approx(2.081771428571)
    np.testing.assert_allclose(f.low_D,np.maximum(f.estimate_D-radius,0),atol=1e-10)
    np.testing.assert_allclose(f.high_D,f.estimate_D+radius)
    np.testing.assert_array_equal(f.covered,res<=radius+1e-12)
    assert f.groupby("split").covered.sum().loc[["random","family"]].tolist()==[585,371]


def test_f08_reuse_and_abstention():
    path = Path("runs/F08-model.json")
    artifact = json.loads(path.read_text())
    assert artifact["reference_revision"] in (directory/"F08-workflow.md").read_text()
    screen = screening.restore(path)
    rows = load("F08-predictions")
    np.testing.assert_array_equal(rows.id,qm.id)
    np.testing.assert_allclose(rows.alpha_bohr3,alpha)
    assert rows.groupby("split").served.sum().loc[["random","family"]].tolist()==[618,0]
    for item in rows[rows.split.isin(["random","family"])].itertuples():
        output = screen(item.smiles)
        if item.served:
            assert output["alpha_bohr3"] == pytest.approx(item.environments)
        else:
            assert output["alpha_bohr3"] is None
    for bad in ("[13CH4]","CO.C","[CH3]","[NH4+]","CS"):
        with pytest.raises(ValueError):
            screen(bad)
    notebook = nbformat.read(directory/"F08-workflow.ipynb",4)
    definitions = [node for c in notebook.cells if c.cell_type=="code"
                   for node in ast.parse(c.source).body if isinstance(node,ast.FunctionDef)]
    for fn in [screening.leverage,screening.build_encoder,screening.restore]:
        node, = [n for n in definitions if n.name==fn.__name__]
        assert ast.dump(node)==ast.dump(ast.parse(inspect.getsource(fn)).body[0])


@pytest.mark.parametrize("key",[f"F{i:02d}" for i in range(1,9)])
def test_foundation_notebook(key):
    path, = directory.glob(key+"-*.ipynb")
    doc = nbformat.read(path,4)
    nbformat.validate(doc)
    md = path.with_suffix(".md").read_text()
    launch = "https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/"+str(path)
    for source in [md,(directory/"README.md").read_text(),Path("README.md").read_text()]:
        assert launch in source and path.stem+".md" in source
    for cell in doc.cells:
        assert cell.source in md
        if cell.cell_type=="code":
            assert cell.execution_count and not any(o.output_type=="error" for o in cell.outputs)
            for name,digest in re.findall(r'fetch\("([^"]+)","([a-z0-9]{64})"\)',cell.source):
                assert sha256((Path("data")/name).read_bytes()).hexdigest()==digest
        else:
            for match in re.finditer(r'\$\$?([^$]+?)\$\$?',cell.source):
                assert not cell.source[match.end():match.end()+1].isalpha()
                formula = match[1]
                assert r'\,' not in formula and '>' not in formula
    figures = re.findall(r'!\[.*?\]\((figures/.*?)\)',md)
    assert len(figures)>=2 and "widgets.interactive(" in md
    for image in figures:
        assert (directory/image).is_file()
