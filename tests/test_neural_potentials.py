"""Independent checks on the physical quantities and D-series reading copies."""
import ast
from hashlib import sha256
import inspect
from pathlib import Path
import re

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from ase import units

from molml import well
from molml.surfaces import ethanol

D = Path("studies/D-neural-potentials")
KCAL, BOHR = 627.509474, 0.52917721092
with np.load("data/forces/formaldehyde.npz", allow_pickle=False) as data:
    z = dict(data)
R = z["R"]
E = (z["Eh"]-z["E0"]) * KCAL
F = -z["G"] * KCAL / BOHR
test_rows = np.flatnonzero(z["split"] == "test")


def table(stem):
    return pd.read_csv("runs/"+stem+".csv")


def test_reference_modes_and_sampling():
    assert abs(z["G0"]).max() < 1e-7
    assert z["cycles"].min() >= 1 and z["cycles"].max() <= 100
    np.testing.assert_array_equal(z["batch"], np.arange(512)//32)
    np.testing.assert_array_equal(z["split"], np.repeat(["train", "valid", "test"], [384,64,64]))
    np.testing.assert_array_equal(z["q"][::2], -z["q"][1::2])
    U = z["modes"].reshape(6,12)
    np.testing.assert_allclose(U @ U.T, np.eye(6), atol=1e-11)
    mass = np.sqrt(z["mass"].repeat(3))
    H = z["hessian"].transpose(0,2,1,3).reshape(12,12)
    np.testing.assert_allclose((U/mass) @ H @ (U/mass).T, np.diag(z["k"]), atol=1e-8)
    assert (z["k"] > 0).all()
    dx = (R - z["R0"]).reshape(-1,12)
    np.testing.assert_allclose(dx * mass / BOHR, z["q"] @ U, atol=1e-11)
    np.testing.assert_allclose(F.sum(1), 0., atol=1e-8)
    np.testing.assert_allclose(np.cross(R, F).sum(1), 0., atol=1e-3)
    fd = -np.diff(z["fdEh"], axis=-1)[...,0] * KCAL / (2*z["step"])
    np.testing.assert_allclose(fd, F[0], atol=3e-4, rtol=0)


def test_independent_energy_replays_match():
    history, energies = table("D01-learning"), table("D01-energies")
    assert len(history) == 500
    selected = history.iloc[history.validation_rmse.argmin()]
    assert energies.epoch.eq(selected.epoch).all()
    np.testing.assert_array_equal(energies.row, np.arange(len(R)))
    np.testing.assert_array_equal(energies.split, z["split"])
    np.testing.assert_allclose(energies.reference_kcal_mol, E, atol=1e-10)
    mean = (energies.original_view + energies.exchanged_view)/2
    np.testing.assert_allclose(energies.prediction_kcal_mol, mean, atol=1e-9)
    residual = mean.to_numpy()-E
    np.testing.assert_allclose(energies.residual_kcal_mol, residual, atol=1e-9)
    rms = np.sqrt(np.mean(residual[z["split"]=="valid"]**2))
    np.testing.assert_allclose(rms, selected.validation_rmse, atol=1e-9)
    forces = table("D02-forces")
    np.testing.assert_array_equal(forces.row, np.arange(len(R)).repeat(12))
    np.testing.assert_allclose(forces.energy_residual_kcal_mol, residual.repeat(12), atol=1e-8)
    np.testing.assert_allclose(forces.force_kcal_mol_A, F.ravel(), atol=1e-10)
    pred = forces.predicted_kcal_mol_A.to_numpy().reshape(F.shape)
    np.testing.assert_allclose(pred.sum(1), 0., atol=1e-9)
    np.testing.assert_allclose(np.cross(R, pred).sum(1), 0., atol=1e-9)
    np.testing.assert_allclose(forces.residual_kcal_mol_A, (pred-F).ravel(), atol=1e-9)


def test_ethanol_torque_from_path_tangent():
    saved = table("D02-torque")
    with np.load("data/forces/ethanol.npz", allow_pickle=False) as data:
        angles, force = data["phi"], -data["G"] * KCAL / BOHR
        old = pd.read_csv("data/ethanol.csv").set_index("phi").loc[angles]
        np.testing.assert_allclose(old.E_hartree, data["Eh"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(saved.angle_deg, angles)
    # A numerical path tangent avoids reusing D02's cross-product formula.
    h = 1.e-5
    d = np.rad2deg(h)
    tangent = np.array([(ethanol(p+d)-ethanol(p-d))/(2*h) for p in angles])
    values = np.sum(force*tangent, axis=(1,2))
    np.testing.assert_allclose(values, saved.torque_kcal_mol_rad, atol=1e-7)
    target = angles % 30 != 0
    np.testing.assert_array_equal(saved.stencil_kcal_mol_rad.notna(), target)
    stencil = -(np.roll(old.E,-1)-np.roll(old.E,1))/(2*np.deg2rad(15))
    np.testing.assert_allclose(stencil[target], saved.stencil_kcal_mol_rad[target], atol=1e-7)


def test_well_derivative_equivariance_and_scope():
    model = well.load_well("runs/D03-well.npz")
    x = R[test_rows[:3]]
    u, f = well.energy_forces(model, x)
    Q = np.linalg.qr(np.random.default_rng(6).normal(size=(3,3)))[0]
    Q[:,0] *= -1  # include an improper transformation
    xp = x[:, [0,1,3,2]] @ Q + [2.,-4.,1.]
    up, fp = well.energy_forces(model, xp)
    np.testing.assert_allclose(up, u, atol=1e-10)
    np.testing.assert_allclose(fp, f[:, [0,1,3,2]] @ Q, atol=1e-9)
    shifts = np.eye(12).reshape(12,4,3)*1.e-5
    ep = well.energy_forces(model, x[0]+shifts)[0]
    em = well.energy_forces(model, x[0]-shifts)[0]
    np.testing.assert_allclose((em-ep)/2.e-5, f[0].ravel(), atol=2e-6)
    u0, f0 = well.energy_forces(model, z["R0"][None])
    np.testing.assert_allclose(u0, 0., atol=1e-20)
    np.testing.assert_allclose(f0, 0., atol=1e-10)
    for bad in (x[0], np.zeros_like(x), np.full_like(x, np.nan), x[:,:3]):
        with pytest.raises(ValueError):
            well.energy_forces(model,bad)


def test_learning_curves_and_checkpoint():
    curves = table("D03-learning")
    assert set(curves.n) == {32,128,384}
    assert set(curves.seed) == {76,77,78}
    assert sorted(curves.weight.unique()) == [0,1]
    assert len(curves.drop_duplicates(["n","seed","weight"])) == len(curves) == 18
    wide = curves.pivot(index=["n","seed"], columns="weight", values="force_mae")
    assert (wide.loc[32,1] < wide.loc[32,0]).all()
    raw = table("D03-test")
    for weight, frame in raw.groupby("weight"):
        np.testing.assert_array_equal(frame.id, test_rows)
        np.testing.assert_allclose(frame.reference, E[test_rows], atol=1e-10)
        np.testing.assert_allclose(frame.residual, frame.prediction-frame.reference, atol=1e-10)
    # Different versions of the optimizer can choose different line searches.
    # Regression-test the fixed inference path separately from new fits.
    m = well.load_well("runs/D03-well.npz")
    e, f = well.energy_forces(m, R[test_rows])
    np.testing.assert_allclose(np.mean(abs(e-E[test_rows])), .00993681, atol=1e-7)
    np.testing.assert_allclose(np.mean(abs(f-F[test_rows])), .21252722, atol=1e-7)
    # Check the Hessian projection by differencing the force along each mode.
    V = z["modes"] * BOHR/np.sqrt(z["mass"])[None,:,None]
    h = 1e-4
    fp = well.energy_forces(m, z["R0"]+h*V)[1]
    fm = well.energy_forces(m, z["R0"]-h*V)[1]
    ratios = ((fm-fp)*V).sum((1,2))/(2*h*KCAL*z["k"])
    assert abs(ratios-1).max() < .01


def test_graph_controls():
    bends = table("D04-bend")
    rigid = bends[bends.model=="short scalar"]
    assert len(rigid)==65 and abs(rigid.torque).max() < 1e-7
    edge = bends[bends.offset_deg==8].set_index("model")
    assert abs(edge.loc["short scalar","shift"]) < 1e-7
    assert edge.loc["RHF","shift"] > 1.3
    assert abs(edge.loc["RHF","shift"]-edge.loc["wide vector","shift"]) < .01
    checks = table("D04-symmetry")
    assert checks.groupby("model").change.nunique().tolist() == [5]*4
    assert checks.select_dtypes("number").abs().max().max() < 1.e-7
    for _, scores in table("D04-validation").groupby("model"):
        assert scores.chosen.sum()==1 and scores.loc[scores.score.idxmin(),"chosen"]
    for _, frame in table("D04-predictions").groupby("model"):
        np.testing.assert_array_equal(frame.row,test_rows)
        np.testing.assert_allclose(frame.energy,E[test_rows],atol=1e-9)
        np.testing.assert_allclose(frame.filter(regex="^F_"),F[test_rows].reshape(-1,12),atol=1e-9)
        net = frame.filter(regex="^pred_F_").to_numpy().reshape(-1,4,3).sum(axis=1)
        np.testing.assert_allclose(net,0.,atol=1.e-7)


def test_verlet_motion_and_rhf_audit():
    motion, summary = table("D05-motion"), table("D05-steps")
    assert len(motion)==2246 and len(summary)==6
    for row in summary.itertuples():
        run = motion[(motion.surface==row.surface)&(motion.dt_fs==row.dt_fs)]
        np.testing.assert_allclose(run.t_fs, np.arange(0,80+row.dt_fs,row.dt_fs))
        H = run.K_kcal_mol + run.U_kcal_mol
        np.testing.assert_allclose(H-H.iloc[0],run.dH_kcal_mol,atol=1.e-10)
        np.testing.assert_allclose(abs(H-H.iloc[0]).max(),row.max_abs_dH_kcal_mol,atol=1.e-10)
    for _, rows in summary.groupby("surface"):
        err = rows.sort_values("dt_fs").max_abs_dH_kcal_mol.to_numpy()
        np.testing.assert_allclose(err[1:]/err[:-1],4.,rtol=.05)
    audit = table("D05-audit")
    np.testing.assert_array_equal(audit.t_fs, np.arange(0,81,10))
    x, v, ref = (audit.filter(regex="^"+s+"_").to_numpy().reshape(-1,4,3)
                 for s in ("R","v","F_RHF"))
    u, f = well.energy_forces(well.load_well("runs/D03-well.npz"), x)
    np.testing.assert_allclose(u,audit.U_joint,atol=1.e-9)
    K = .5*np.sum(v*v*z["mass"][None,:,None],axis=(1,2))/(units.fs**2 * units.kcal/units.mol)
    H = K + audit.U_RHF
    np.testing.assert_allclose(H-H.iloc[0],audit.dH_RHF,atol=1.e-10)
    np.testing.assert_allclose(np.sqrt(((f-ref)**2).mean((1,2))),audit.F_rms_joint,atol=1.e-9)
    direct = table("D05-direct")
    np.testing.assert_array_equal(direct.t_fs, np.arange(0,6.25,.25))
    for kind in ("Joint","Soft"):
        first = motion[(motion.surface==kind)&(motion.dt_fs==.25)].iloc[:25]
        np.testing.assert_allclose(first.CH1_A,direct[kind+"_CH1_A"],atol=1e-10)
    end = direct.iloc[-1]
    assert abs(end.Joint_CH1_A-end.CH1_RHF_A) < .001
    assert abs(end.Soft_CH1_A-end.CH1_RHF_A) > .05


@pytest.mark.parametrize("key",["D01","D02","D03","D04","D05"])
def test_reading_copy_and_pinned_inputs(key):
    path, = D.glob(key+"-*.ipynb")
    book = nbformat.read(path,4)
    nbformat.validate(book)
    md = path.with_suffix(".md").read_text()
    assert "widgets.interactive(" in md and "/Users/" not in md
    launch = "https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/"+str(path)
    for page in (md, (D/"README.md").read_text(), Path("README.md").read_text()):
        assert launch in page and path.stem+".md" in page
    nodes = {}
    for cell in book.cells:
        assert cell.source in md
        if cell.cell_type=="markdown":
            for tex in re.findall(r"\$\$?([^$]+?)\$\$?",cell.source):
                # These combinations can trigger emphasis inside GitHub math.
                assert not re.search(r"['*]_|_\*|\{\*,|}_\{[a-z]+\}=[^$]*_\{",tex), tex
        if cell.cell_type=="code":
            assert cell.execution_count and not any(o.output_type=="error" for o in cell.outputs)
            for node in ast.parse(cell.source).body:
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                    nodes[node.name]=node
            for filename,digest in re.findall(r'load_npz\("([^"]+)", "([a-f0-9]{64})"\)',cell.source):
                assert sha256(Path(filename).read_bytes()).hexdigest()==digest
    if key in ("D03","D05"):
        for func in (well.internal, well.LocalWell):
            assert ast.dump(nodes[func.__name__])==ast.dump(ast.parse(inspect.getsource(func)).body[0])
    images = re.findall(r'!\[.*?\]\((figures/.*?)\)', md)
    assert len(images)>=2 and all((D/name).is_file() for name in images)
