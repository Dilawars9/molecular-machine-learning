"""Independent checks of the Part B geometry, data isolation, fits and metrics."""
from hashlib import sha256
from pathlib import Path
import json

import nbformat
import numpy as np
import pandas as pd
import pytest
from molml.surfaces import formaldehyde, ethanol, torsion

f = pd.read_csv("data/formaldehyde.csv").set_index("id")
e = pd.read_csv("data/ethanol.csv").set_index("id")
half = f[f.h >= 0]
anchor = half[(half.r == 1.2) & (half.h == 0)].index.item()


def test_reference_data():
    meta = json.loads(Path("data/scans.json").read_text())
    assert not meta["failures"]
    for name, table, idx, count in [("formaldehyde", f, anchor, 441), ("ethanol", e, 0, 72)]:
        assert table.index.tolist() == list(range(count))
        assert table.converged.all() and table.cycles.between(1, 100).all()
        ref = meta[name]["E0_hartree"]
        assert abs(table.E_hartree[idx] - ref) < 1e-10
        np.testing.assert_allclose((table.E_hartree - ref)*627.509474, table.E, atol=1e-8)
    assert len(half) == 231
    grid = f.pivot(index="r", columns="h", values="E").to_numpy()
    np.testing.assert_allclose(grid, grid[:, ::-1], atol=1e-7)
    np.testing.assert_allclose(e.E[1:], e.E[:0:-1], atol=1e-7)
    assert f.r[f.E.idxmin()] == 1.185
    assert e.E.max() == pytest.approx(2.15807, abs=1e-5)


def test_actual_coordinates():
    for r,h in f[["r","h"]].to_numpy():
        c,o,a,b = formaldehyde(r,h)
        np.testing.assert_allclose(np.linalg.norm([o-c,a-c,b-c],axis=1),[r,1.1,1.1])
        assert o[2] == h
        assert (a-c)@(b-c)/1.1**2 == pytest.approx(np.cos(np.deg2rad(116)))
    for phi in e.phi:
        R = ethanol(phi)
        np.testing.assert_allclose(np.linalg.norm(np.diff(R[:4],axis=0),axis=1),[1.52,1.43,.96])
        np.testing.assert_allclose(np.linalg.norm(R[4:]-R[[1,1,0,0,0]],axis=1),1.09)
        assert abs((torsion(R[:4])-phi+180)%360-180) < 1e-10
    np.testing.assert_allclose(ethanol(180), ethanol(-180), atol=1e-12)
    with pytest.raises(ValueError):
        torsion(np.zeros((4,3)))
    with pytest.raises(ValueError):
        formaldehyde(.1,.35)


def test_nested_kernel_designs():
    tab = pd.read_csv("runs/B02-predictions.csv").set_index("id")
    scores = pd.read_csv("runs/B02-metrics.csv").set_index("n")
    search = pd.read_csv("runs/B02-search.csv")
    assert tab.index.equals(half.index)
    assert tab.role.value_counts().to_dict() == {"audit":85, "validation":80, "design":66}
    prev = set()
    for n in (9,36,66):
        train = tab[f"fit_{n}"]
        assert train.sum()==n and train.loc[anchor] and (tab.role[train]=="design").all()
        assert prev.issubset(tab.index[train])
        prev = set(tab.index[train])
        chosen = search.loc[search.loc[search.n==n,"valid_mae"].idxmin()]
        np.testing.assert_allclose([chosen.length_A,chosen.penalty],
                                   scores.loc[n,["length_A","penalty"]],rtol=1e-8,atol=0)
        err = (tab[f"pred_{n}"] - half.E).abs()
        audit = err[tab.role=="audit"]
        assert audit.idxmax() == scores.loc[n,"worst_id"]
        np.testing.assert_allclose([err[train].mean(),err[tab.role=="validation"].mean(),
                                    audit.mean(),audit.max()],
                                   scores.loc[n,["train_mae","valid_mae","audit_mae","audit_max"]],
                                   atol=2e-8)
    np.testing.assert_allclose(scores.audit_mae,[1.37753,.00317,.00122],atol=1e-4)


def test_blocked_geometry_and_torsion():
    tab = pd.read_csv("runs/B03-surface.csv").set_index("id")
    assert tab.index.equals(half.index)
    common = tab.gap_test & tab.edge_test
    assert common.sum()==22
    for row in pd.read_csv("runs/B03-metrics.csv").itertuples():
        mask = tab[row.split+"_test"] if row.region=="test" else common
        assert not mask.loc[anchor] and mask.sum()==row.n
        err = (tab[row.split+"_prediction"]-half.E)[mask].to_numpy()
        np.testing.assert_allclose([abs(err).mean(),np.mean(err**2)**.5,err.mean(),abs(err).max()],
                                   [row.mae,row.rmse,row.bias,row.max_abs],atol=1e-8)
    tors = pd.read_csv("runs/B03-ethanol.csv").set_index("id")
    np.testing.assert_array_equal(tors.phi,e.phi)
    for name,rise in [("distributed",2.082),("missing_arc",.9852)]:
        mask = tors[name+"_train"]
        assert mask.sum()==11 and mask[0] and not mask[36]
        assert set(abs(e.phi[mask])).isdisjoint(abs(e.phi[~mask]))
        assert tors[name][36]-tors[name][0]==pytest.approx(rise,abs=.001)


def test_paired_acquisition_and_final_coverage():
    paths = pd.read_csv("runs/B04-paths.csv")
    final = pd.read_csv("runs/B04-final.csv")
    metrics = pd.read_csv("runs/B04-metrics.csv")
    assert len(metrics)==360 and len(paths)==1440 and len(final)==2052
    rows = metrics.loc[metrics.budget==40].set_index(["seed","policy","region"])
    assert rows.index.is_unique
    test = set(half.index[half.r>=1.35])
    val = set(final.id[final.region=="validation"])
    assert len(val)==24 and len(test)==33 and test.isdisjoint(val)
    assert set(paths.id)<=set(half.index)-test-val
    for seed,group in paths.groupby("seed"):
        assert group[group.step<=8].groupby("step").id.nunique().eq(1).all()
        for policy,g in group.groupby("policy"):
            assert g.id.nunique()==40 and g.iloc[0].id==anchor
            np.testing.assert_array_equal(g.step,np.arange(1,41))
    for key,g in final.groupby(["seed","policy","region"]):
        assert set(g.id)==(val if key[-1]=="validation" else test)
        err = abs(g["mean"].to_numpy()-half.E.loc[g.id].to_numpy())
        sd = g.sd.to_numpy()
        assert (sd>0).all()
        np.testing.assert_allclose([err.mean(),err.max(),np.mean(err<=1.96*sd),3.92*sd.mean()],
                                   rows.loc[key,["mae","max_error","coverage95","width95"]],atol=1e-8)


def test_books_and_data_pins():
    books = sorted(Path("studies/B-potential-surfaces").glob("B*.ipynb"))
    assert len(books)==4
    for file in books:
        book = nbformat.read(file,4)
        nbformat.validate(book)
        md = file.with_suffix(".md").read_text()
        for cell in book.cells:
            assert cell.source in md
            if cell.cell_type=="code":
                assert cell.execution_count and all(o.output_type!="error" for o in cell.outputs)
        assert "widgets.interactive" in md and "figures/" in md
        for name in ("formaldehyde","ethanol"):
            assert sha256(Path(f"data/{name}.csv").read_bytes()).hexdigest() in md
