"""Reconstruct Part C results independently from the distributed numerical records."""
from hashlib import sha256
from pathlib import Path
import re

import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, average_precision_score

folder = Path("data/fulvene")
studies = Path("studies/C-trajectory-analysis")
archive = folder/"adjnac.npz"
with np.load(archive, allow_pickle=False) as records:
    ids, k = records["traj"], records["step"]
    xyz = records["bohr"]*0.529177210903
    t, lo, hi, pot, total = records["energy"].T
    a, pre, m = records["state"], records["pre"], records["mult"]
    p1 = np.sum(records["coeff"][:, 1]**2, axis=1)
    split = np.array(["train", "validation", "test"])[records["partition"]]
gap = (hi-lo)*27.211386245988


def read(name):
    return pd.read_csv(f"runs/{name}.csv")


def test_source_and_time():
    assert sha256(archive.read_bytes()).hexdigest() == (
        "30ead3076046c926d6dac35983b25e0e270e3a27caab1e796311ab99453ce95a")
    starts, counts = np.unique(ids, return_counts=True)
    np.testing.assert_array_equal(starts, np.arange(1, 201))
    np.testing.assert_array_equal(ids, np.repeat(starts, counts))
    np.testing.assert_array_equal(k, np.concatenate([np.arange(n) for n in counts]))
    assert (len(k), len(np.unique(xyz[k == 0], axis=0))) == (120152, 200)
    np.testing.assert_allclose(k/10, t)
    shuffled = np.random.default_rng(21).permutation(starts)
    mapping = dict(zip(shuffled, ["train"]*120+["validation"]*40+["test"]*40))
    assert (split == np.repeat([mapping[i] for i in starts], counts)).all()
    source = (ids == 133) & (k >= 92) & (k <= 94)
    np.testing.assert_array_equal(np.c_[t,lo,hi,pot,total][source], np.loadtxt(folder/"en.txt"))
    np.testing.assert_array_equal(a[source], [1,0,0])
    np.testing.assert_array_equal(pre[source], [1,1,0])
    assert "CYCLE COUNT:       93" in (folder/"sh.txt").read_text()


def test_c01_event_bookkeeping():
    audit = read("C01-audit").set_index("traj")
    assert audit.query("frames < 601").frames.to_dict() == {3:580, 93:598, 178:577}
    assert m.sum() == 359 and np.count_nonzero(a != pre) == 355
    assert list(zip(ids[m == 2], k[m == 2])) == [(196,75),(197,67)]
    np.testing.assert_array_equal(a,(pre+m)%2)
    np.testing.assert_array_equal(np.where(a,hi,lo),pot)
    assert ((pre[k>0] == a[:-1][np.diff(ids)==0])).all()
    np.testing.assert_array_equal(read("C01-cycles")[["traj","step","mult"]], np.c_[ids,k,m][m>0])
    np.testing.assert_array_equal(audit.changes, np.bincount(ids,weights=m)[1:])
    jump = abs(total - np.repeat(total[k==0], audit.frames))*27211.386245988
    np.testing.assert_allclose(audit.max_abs_meV, np.maximum.reduceat(jump,np.flatnonzero(k==0)))


def test_c02_rebuild_distance_projection():
    table = read("C02-projection")
    sample = (k%10==0)
    np.testing.assert_array_equal(table[["traj","step"]], np.c_[ids,k][sample])
    i,j = np.tril_indices(12,-1)
    X = xyz[sample]
    dist = np.linalg.norm(X[:,i]-X[:,j],axis=2)
    np.testing.assert_allclose(dist[0,:3],[1.447360,2.372673,1.529240],rtol=0,atol=1e-6)
    fit = split[sample]=="train"
    pca = PCA(n_components=2,svd_solver="full").fit(dist[fit])
    projected = pca.transform(dist)
    np.testing.assert_allclose(abs(projected), abs(table[["pair_pc1_A","pair_pc2_A"]]), atol=1e-10)
    test = split[sample]=="test"
    col = np.flatnonzero((i==5)&(j==4)).item()
    rec = pca.inverse_transform(projected[test])
    actual = dist[test,col]
    res = read("C02-variance").query("split=='test' and q==2").iloc[0]
    assert abs(rec[:,col]-actual).mean() == pytest.approx(res.pair_r56_mae_A)
    assert res.cart_r56_mae_A == pytest.approx(.09621927,abs=1e-7)


def test_c03_training_centers_and_exposure():
    groups = read("C03-motifs")
    np.testing.assert_array_equal(groups[["traj","step"]],np.c_[ids,k][k%10==0])
    train = (groups.split=="train").to_numpy()
    features = groups[["r56_A","contrast_A","twist"]].to_numpy()
    z = (features-features[train].mean(0))/features[train].std(0)
    centers = np.stack([z[train & (groups.motif==j)].mean(0) for j in range(3)])
    d = cdist(z,centers)
    np.testing.assert_array_equal(d.argmin(1),groups.motif)
    np.testing.assert_allclose(d.min(1),groups.distance,atol=1e-10)
    chosen = groups[groups.representative]
    assert len(chosen)==3 and (chosen.split=="train").all()
    np.testing.assert_allclose(d[train].min(0),chosen.sort_values("motif").distance)
    test = groups.split=="test"
    assert (groups.loc[test,"dbscan"]>=0).mean() == pytest.approx(.58606557377)
    exposure = read("C03-exposure")
    risk = (split=="test") & (k>0) & (pre==1)
    assert exposure.cycles.sum()==risk.sum()
    assert exposure.down.sum()==np.count_nonzero(risk & (a==0))==51
    assert exposure.down.tolist()==[0,10,41]
    assert np.count_nonzero(risk & (a==0) & (k%10==0))==5


def test_c04_populations_and_event_alignment():
    table = read("C04-populations")
    n = np.bincount(k)
    np.testing.assert_array_equal(table.n,n)
    np.testing.assert_allclose(table.active,np.bincount(k,weights=a)/n)
    np.testing.assert_allclose(table.electronic,np.bincount(k,weights=p1)/n)
    assert table.active_count.iloc[[200,600]].tolist()==[77,9]
    assert table.ever_down.iloc[200]==171
    assert len(np.unique(ids[(pre==1)&(m>0)&(k<=200)]))==172
    down = np.flatnonzero(a<pre)
    ev = read("C04-events")
    np.testing.assert_array_equal(ev[["traj","step"]],np.c_[ids,k][down])
    assert ev.region.value_counts().to_dict()=={"planar":238,"stretched":19,"shrunk":16}
    assert ev.first_net_down.sum()==199
    w = down[:,None]+np.arange(-40,41)
    assert (ids[w]==ids[down,None]).all()
    aligned = read("C04-profiles")
    np.testing.assert_allclose(aligned.lag_fs,np.arange(-40,41)/10)
    np.testing.assert_allclose(aligned.gap_eV,gap[w].mean(0))
    np.testing.assert_allclose(aligned.gap_eV_first,gap[w[ev.first_net_down]].mean(0))


def twist(R):
    """Plane normals and atan2 independent of the C05 projection/arccos code."""
    axis = R[...,5,:]-R[...,4,:]
    def pair(i,j):
        u = np.cross(axis,R[...,i,:]-R[...,4,:])
        v = np.cross(axis,R[...,j,:]-R[...,5,:])
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v),axis=-1),(u*v).sum(-1)))
    return (pair(0,10)+pair(3,11)+360-pair(0,11)-pair(3,10))/4


def test_c05_no_future_features_and_refit():
    f = read("C05-forecasts")
    np.testing.assert_array_equal(f.traj,ids[k==0])
    np.testing.assert_array_equal(f.split,split[k==0])
    # Construct all features from just three early frames.
    R = xyz[np.isin(k,[0,80,100])].reshape(200,3,12,3)
    def secants(v):
        return np.c_[v[:,0],v[:,2],(v[:,2]-v[:,1])/2]
    X = np.c_[secants(twist(R)),secants(np.linalg.norm(R[:,:,5]-R[:,:,4],axis=-1))]
    np.testing.assert_allclose(f.iloc[:,-6:],X,atol=1e-9)
    peak = twist(xyz[(k>=400)&(k<=500)]).reshape(200,101).max(1)
    np.testing.assert_allclose(f.peak_deg,peak)
    y = (peak>=30).astype(int)
    np.testing.assert_array_equal(f.observed,y)
    tr, va = (f.split==s for s in ["train","validation"])
    z = (X-X[tr].mean(0))/X[tr].std(0)
    np.testing.assert_allclose(f.constant,y[tr].mean())
    choices = read("C05-penalties")
    for row in choices.itertuples():
        fit = LogisticRegression(C=1/row.penalty,tol=1e-11,max_iter=500).fit(z[tr],y[tr])
        pred = fit.predict_proba(z)[:,1]
        assert log_loss(y[va],pred[va]) == pytest.approx(row.validation_loss,abs=1e-7)
        if row.selected:
            np.testing.assert_allclose(f.logistic,pred,atol=1e-7)
    assert choices.loc[choices.selected,"penalty"].item()==choices.loc[choices.validation_loss.idxmin(),"penalty"]==10
    for row in read("C05-scores").itertuples():
        mask = f.split==row.split
        obs, p = y[mask], f.loc[mask,row.model]
        assert (row.n,row.events)==(mask.sum(),obs.sum())
        np.testing.assert_allclose([log_loss(obs,p),brier_score_loss(obs,p),average_precision_score(obs,p)],
                                   [row.log_loss,row.brier,row.average_precision])


@pytest.mark.parametrize("i",range(1,6))
def test_c_reading_copy_and_navigation(i):
    book, = studies.glob(f"C0{i}-*.ipynb")
    md = book.with_suffix(".md").read_text()
    doc = nbformat.read(book,as_version=4)
    nbformat.validate(doc)
    for cell in doc.cells:
        assert cell.source in md
        if cell.cell_type=="code":
            assert cell.execution_count and not any(out.output_type=="error" for out in cell.outputs)
    for image in re.findall(r'!\[.*?\]\((figures/.*?)\)',md):
        assert (studies/image).is_file()
    assert md.count("](figures/")>=2 and "widgets.interactive(" in md
    launch = "https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/"+book.as_posix()
    for text in (Path("README.md").read_text(),(studies/"README.md").read_text(),md):
        assert launch in text and book.with_suffix(".md").name in text

    # These two spellings are altered by the GitHub Markdown preprocessor.
    for cell in doc.cells:
        if cell.cell_type=="markdown":
            for formula in re.findall(r'\$\$?([^$]+?)\$\$?',cell.source):
                assert r'\,' not in formula and '>' not in formula
