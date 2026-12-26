# Reproducing Molecular Machine Learning

[Foundations](studies/F-foundations/) · [Part A](studies/A-molecular-properties/) · [Part B](studies/B-potential-surfaces/) · [Part C](studies/C-trajectory-analysis/) · [Part D](studies/D-neural-potentials/) · [Input manifest](data/manifest.json) · [References](REFERENCES.md)

## Colab

Open any Colab link in the [README](README.md) and select a CPU runtime. Run all cells in order, including setup. The setup installs ipywidgets, RDKit in F01, F05–F08 and Part A, and PySCF in F02, A01, A06, B01, D04 and D05. Part D also uses PyTorch throughout and ASE in D05. Each notebook loads public data files by immutable Git revision and checks their SHA-256 hashes. No Google Drive mount is used. A03 produces `predictions.csv` and `metrics.csv` in the session directory. Download those files before deleting the runtime to keep them.

A fresh runtime avoids stale imports after package changes. If a widget is blank, rerun setup and the widget cell in order. The separate static plots and numerical assertions do not depend on widget input. A hash mismatch should be investigated against the [manifest](data/manifest.json) before continuing.

## Local replay

The reference run uses Python 3.12 on macOS arm64 with the scientific versions in [requirements.txt](requirements.txt). Use a clean environment. Jupyter kernels need access to local loopback ports.

```bash
git clone https://github.com/Dilawars9/molecular-machine-learning.git
cd molecular-machine-learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python tools/replay.py
python -m pytest -q
```

`python tools/replay.py A02` runs just one investigation. The notebook is the source. The script replaces executed notebooks, reading copies and figures. Replaying A03 also regenerates the two results files. For an interactive local session install JupyterLab in the environment and open the `studies` directory. The pinned versions describe the local scientific stack. Colab supplies its own compatible numerical packages.

To reuse the model outside the notebooks, run `python -m pip install -e .` after installing the requirements. The example below fits the locked connectivity model and prints a prediction for acetone. It demonstrates inference only. It does not establish whether this structure was seen previously.

```python
import pandas as pd
from molml.dipole import describe, predict, tune

df = pd.read_csv("data/qm9.csv")
features = pd.DataFrame(map(describe, df.smiles))
model, penalty, _ = tune(features.to_numpy(float), df.mu_D.to_numpy(),
                         df.split.eq("train").to_numpy(),
                         df.split.eq("validation").to_numpy())
new = pd.DataFrame([describe("CC(=O)C")], columns=features.columns)
print(predict(new, model)[0], "D")
```

The example assumes neutral, ordinary-valence H/C/N/O/F systems in this size regime. The parser alone cannot guard against extrapolation. In particular, the SMARTS representation lacks a complete account of formal charge separation, tautomerism, geometry and stereochemistry.

## Evidence and limitations

- The local runs executed all 23 notebooks in separate kernels. A second replay outside the checkout fetched the pinned files and exercised alternate widget settings. The hosted Colab environment is a separate runtime.
- `tools/extract.py` regenerates the shared module from matching annotated cells. Use it after changing those cells. The tests also compare each reading copy with the notebook sources.
- In Part A, the original two files support A01–A03 and A05. A04 and A06 also read the 2.3 MB geometry archive. Only [rebuilding the sample](data/README.md) requires the original archive.
- `runs/predictions.csv` contains 1,297 test molecules. `graph` is linear ridge on counts of graph environments, not a graph neural network. The `residual_D` column uses graph prediction minus reference. The nearest training neighbor uses Euclidean distance on training-standardized, nonconstant graph features. Ties may affect the identity selected.
- Output bytes can change with plot fonts, library releases, BLAS and last-digit rounding. Tests compare numerical values with tolerances. The checks do not validate experimental accuracy, other chemical families, different quantum methods or new sampling regimes.

## Replaying F01–F08

Each chapter stands alone. Run from the repository root after installing the reference environment.

```bash
python tools/replay.py F01 F02 F03 F04 F05 F06 F07 F08
python -m pytest -q tests/test_foundations.py
```

The [Foundations index](studies/F-foundations/) lists every notebook, control and numerical output. In a clean external directory the notebooks load public data from [revision 6dbdc5d](https://github.com/Dilawars9/molecular-machine-learning/tree/6dbdc5df69c4b708f9b8b63325baa835bf019094/data). In a local checkout they verify the same digests against disk. The Python code is embedded in each notebook. Run the widget cell to activate the controls. GitHub shows the static reference view.

- **F01.** The largest download in the foundations is the 39 MB [Newton-X extract](data/fulvene/), alongside [QM9](data/) and ethanol. All 200 paths contribute to the first 50 fs. The property model uses only training dipoles. The dynamics section independently reads active surfaces from the archived arrays.
- **F02.** The notebook runs three new PySCF single points and one analytic gradient. The center is 37°, and the finite-difference neighbors are displaced by 0.0001 **radian**. The pinned ethanol table supplies the energy zero. The fitted model sees twelve training angles. The validation and test angles are grouped under reflection.
- **F03–F04.** Retain one member of every formaldehyde reflection pair. Split all 231 remaining structures by entire C–O lengths into 143 training, 44 validation and 44 test geometries. Fit scales using training rows. Penalties in the reference library are multiplied by 143 to match the notebook objective.
- **F05–F06.** A fingerprint collision concerns the exact encoding used. Changing the vocabulary, ordering or RDKit release can change it. The four response models in F06 share inputs and partitions. The neural checkpoints are different stages of one training run.
- **F07.** The leakage demonstration uses copies of training molecules only. The subsequent seven-neighbor predictor reserves the validation molecules for calibration. It uses the 589th smallest absolute calibration residual for 90% nominal coverage. Evaluate the random and nitrile groups separately.
- **F08.** The [saved JSON](runs/F08-model.json) contains the ordered graph patterns, regression coefficients and support checks. The [inference module](src/molml/screening.py) uses the same encoder, leverage and restore functions as the notebook. A test compares their Python syntax trees and checks the restored decisions for all 1,297 test inputs. The shipped model requires RDKit 2025.09.3. A notebook run with another version writes an artifact for that environment. Revalidate the features and screening decisions before transferring it.

The [foundation tests](tests/test_foundations.py) reconstruct selected results with independent calculations, including Chebyshev fitting of the cosine series, spectral projections, a separate ridge fit, uncertainty coverage and model reload. All eight notebooks were also executed locally from temporary directories with downloads from the pinned public location. This tests the standalone data path. Google's hosted Colab runtime may use different library versions.

## Replaying A04–A06

Run `python tools/replay.py A04 A05 A06` from the checkout. These studies write separate files prefixed with their study identifier under [runs](runs/), or into the Colab working directory when launched independently. Each metrics file has a matching predictions file with the exact same 1,297 test IDs as A03. A05 also records training and validation MAEs for every size, model and seed. Test labels already inspected during A03 are reused for comparison.

The `counts` model in A04 includes all 20 graph counts and matches A03's `graph` and A05's `ridge`. In A06, `elements` uses five elemental counts, `graph` uses all 20 and `per_atom` learns a response divided by heavy-atom count. All saved A06 predictions are reconstructed molecular responses in cubic bohr. The [transfer tests](tests/test_transfer.py) verify the atom lists, the raw coordinate example, the predictions and their derived errors.

## Replaying B01–B04

From the same activated environment, run the following commands at the repository root.

```bash
python tools/replay.py B01 B02 B03 B04
python -m pytest -q
```

The four notebooks check the same two CSV inputs. The [scan generation instructions](calculations/README.md) describe the optional full calculation. Ordinary replay uses the stored electronic energies. B01 recomputes two of them from atomic positions. B02–B04 fit the models and replace their own CSVs under [runs](runs/). When Colab runs a single notebook it writes to the current runtime directory.

- B01 checks lengths, orientation, hydrogen permutation, alignment and periodicity. The source coordinate functions also live in [surfaces.py](src/molml/surfaces.py).
- B02 records all 54 validation candidates and pointwise predictions for three selected models on the reduced grid. A row marked `design` is eligible for the largest design. Read the individual `fit_9`, `fit_36` and `fit_66` flags to identify which rows entered each fit. The densest cases have condition numbers above 100 billion. Use float64. Expect small platform differences.
- B03 records the split indicators and predictions for formaldehyde and ethanol. Compare both blocked fits on their 22 common test points. The fitted ethanol profiles share the same anti reference.
- B04 logs every acquisition, five evaluation budgets per path, and final means and standard deviations. Join `B04-final.csv` to `data/formaldehyde.csv` on `id`. Each seed uses the same eight starting points across policies. The 24 validation and 33 extrapolation labels are excluded from the acquisition pool. All energy columns in the model results use kcal/mol.

The [Part B tests](tests/test_surfaces.py) recompute the numerical summaries from saved predictions, check the original grids and audit which geometries were available. Opening a Colab launch page verifies its destination. Execution in the hosted environment remains a separate check.

## Replaying C01–C05

Run these commands from the checkout in the reference environment.

```bash
python tools/replay.py C01 C02 C03 C04 C05
python -m pytest -q tests/test_trajectories.py
```

A local checkout includes [the extracted numerical arrays](data/fulvene/). Each notebook checks the SHA-256 digest before use. In a clean external directory it requests the same data at [revision 7d066a2](https://github.com/Dilawars9/molecular-machine-learning/tree/7d066a2eaa68da774ea284861be4da606d390bd3/data/fulvene). C01 additionally loads three short raw excerpts. Newton-X, COLUMBUS and a GPU are unnecessary for analysis. Generating new trajectories is outside this replay. The optional [full rebuild](data/fulvene/README.md) starts with the single published ADJNAC tarball.

The [Part C index](studies/C-trajectory-analysis/) lists the 13 CSV outputs. To retain them after a Colab session, download the files from the runtime's Files pane. The public notebooks include the last static figures. The interactive controls are constructed at run time.

- The 120/40/40 split is by complete trajectory ID, including each path's truncated tail if present. IDs 3, 93 and 178 end before 60 fs. Every path has the full 40–50 fs outcome window. Different ensembles or branched trajectories require reviewing independence before reusing that split.
- C02 and C03 subsample every tenth frame for fitting. C03 returns to the 0.1 fs grid to count cycles and switches by motif. C04 uses the complete available observations, with 2,000 whole-trajectory bootstrap draws (seed 604). Its time-dependent intervals are pointwise.
- C05 uses observation times 0, 8 and 10 fs. It selects a penalty on validation only and keeps the training fit. The uncertainty interval uses 5,000 paired resamples of the 40 test cases (seed 707), conditional on the fitted model. The test suite independently rebuilds the features, labels, scikit-learn fit and probability scores.
- The notebooks implement an analysis of a published simulation. The exact net direction counts match Table 2. The active fractions at 20 and 60 fs differ from Table 1's central values, as documented in C04. The bootstrap here quantifies sampling variation within the archive and cannot identify the authors' exact averaging convention.

## Replaying D01–D05

Run the five [neural potential investigations](studies/D-neural-potentials/) from the project root. Each notebook starts a fresh kernel. The default workflow needs CPU only. All notebooks use PyTorch, with PySCF in D04 and D05 and ASE in D05. The Colab setup uses its installed PyTorch when compatible. The local reference used PyTorch 2.9.1, ASE 3.27.0, PySCF 2.12.1 and float64 on the CPU.

```bash
python tools/replay.py D01 D02 D03 D04 D05
python -m pytest -q tests/test_neural_potentials.py
```

The archived data and model are pinned at [8f6a46e](https://github.com/Dilawars9/molecular-machine-learning/tree/8f6a46e8fda453a855ad449e42faafb469c4b990). See the [data dictionary and rebuild command](data/forces/README.md) for the distinction between absolute energies, gradients and forces. The [generator](calculations/forces.py) is optional. It writes new records separately so replay cannot silently change the inputs. D04 and D05 run fresh electronic calculations even with these records present.

- D01 and D02 train independently on identical energy labels. A validation checkpoint fixes the energy-only potential. Compare per-row energies across both chapters before interpreting the force errors. Empty stencil entries in `D02-torque.csv` are intentional. The central stencil only evaluates interpolation angles whose two neighbors are training angles.
- D03 trains with three initialization seeds and three nested training sizes. It reserves the 384-geometry, seed 76, unit force weight model for propagation. Optimizer trajectories can vary with software and hardware. The chapter compares the refit to the archived function. D05 always reads [the original arrays](runs/D03-well.npz), whose SHA-256 is `5c48aecf59defd5b0e1b8d67cbe4ea86309bc540642c21e3fbc0e224a8aa6e7a`.
- D04 fits four different readouts, chooses each ridge penalty on validation geometries, then evaluates a separate five-point RHF bending scan and the held-out batches. Pretrained weights are unnecessary.
- D05 compares position and velocity updates against ASE. Six 80 fs propagations cover two potentials and three step sizes. The electronic comparison consists of nine fixed-geometry checks along one path and a separate 25-frame, 6 fs RHF trajectory. The snapshots at later times do not constitute an 80 fs RHF propagation.

### Apply the fixed formaldehyde model

After the editable installation above, run this code at the repository root. The [inference module](src/molml/well.py) and both D03 and D05 use the same internal coordinates and network. The checkpoint consists of numerical arrays only. The order C, O, H, H is part of the input convention. Use a leading batch dimension even for a single geometry.

```python
import numpy as np
from molml.well import load_well, energy_forces

model = load_well("runs/D03-well.npz")
with np.load("data/forces/formaldehyde.npz", allow_pickle=False) as data:
    xyz = data["R"][0:1]                  # (1, 4, 3) in Å
energy, force = energy_forces(model, xyz)
print(energy[0], force[0, 0])             # kcal/mol and kcal/mol/Å
```

The first training geometry gives about 3.05939 kcal/mol above the optimized minimum. Its carbon force is approximately (64.35, −28.83, 18.38) kcal/mol/Å. These are predictions from the archived network. The model assumes a single near-equilibrium well. A finite output offers no assurance of accuracy on distant structures.
