# Reproducing Molecular Machine Learning

[Part A](studies/A-molecular-properties/) · [Part B](studies/B-potential-surfaces/) · [Part C](studies/C-trajectory-analysis/) · [Input manifest](data/manifest.json) · [References](REFERENCES.md)

## Colab

Open any Colab link in the [README](README.md) and select a CPU runtime. Run all cells in order, including setup. The setup installs ipywidgets, RDKit in Part A, and PySCF in A01, A06 and B01. Each notebook loads public data files by immutable Git revision and checks their SHA-256 hashes. No Google Drive mount is used. A03 produces `predictions.csv` and `metrics.csv` in the session directory. Download those files before deleting the runtime to keep them.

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

- The local runs executed all fifteen notebooks in separate kernels. A second replay outside the checkout fetched the pinned files and exercised alternate widget settings. The hosted Colab environment is a separate runtime.
- `tools/extract.py` regenerates the shared module from matching annotated cells. Use it after changing those cells. The tests also compare each reading copy with the notebook sources.
- In Part A, the original two files support A01–A03 and A05. A04 and A06 also read the 2.3 MB geometry archive. Only [rebuilding the sample](data/README.md) requires the original archive.
- `runs/predictions.csv` contains 1,297 test molecules. `graph` is linear ridge on counts of graph environments, not a graph neural network. The `residual_D` column uses graph prediction minus reference. The nearest training neighbor uses Euclidean distance on training-standardized, nonconstant graph features. Ties may affect the identity selected.
- Output bytes can change with plot fonts, library releases, BLAS and last-digit rounding. Tests compare numerical values with tolerances. The checks do not validate experimental accuracy, other chemical families, different quantum methods or new sampling regimes.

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
