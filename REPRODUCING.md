# Reproducing the dipole study

[Study index](studies/A-molecular-properties/) · [Input manifest](data/manifest.json) · [References](REFERENCES.md)

## Colab

Open any Colab link in the [README](README.md) and select a CPU runtime. Run all cells in order, including setup. The setup installs RDKit and ipywidgets, plus PySCF in A01 and A06. Each notebook loads the small public data files by immutable Git revision and checks their SHA-256 hashes. No Google Drive mount is used. A03 produces `predictions.csv` and `metrics.csv` in the session directory. Download those files before deleting the runtime to keep them.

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

- The local runs executed all six notebooks in separate kernels. A second replay outside the checkout fetched the pinned files and exercised alternate widget settings. The hosted Colab environment is a separate runtime.
- `tools/extract.py` regenerates the shared module from matching annotated cells. Use it after changing those cells. The tests also compare each reading copy with the notebook sources.
- The original two files support A01–A03 and A05. A04 and A06 also read the 2.3 MB geometry archive. Only [rebuilding the sample](data/README.md) requires the original archive.
- `runs/predictions.csv` contains 1,297 test molecules. `graph` is linear ridge on counts of graph environments, not a graph neural network. The `residual_D` column uses graph prediction minus reference. The nearest training neighbor uses Euclidean distance on training-standardized, nonconstant graph features. Ties may affect the identity selected.
- Output bytes can change with plot fonts, library releases, BLAS and last-digit rounding. Tests compare numerical values with tolerances. The checks do not validate experimental accuracy, other chemical families, different quantum methods or new sampling regimes.

## Replaying A04–A06

Run `python tools/replay.py A04 A05 A06` from the checkout. These studies write separate files prefixed with their study identifier under [runs](runs/), or into the Colab working directory when launched independently. Each metrics file has a matching predictions file with the exact same 1,297 test IDs as A03. A05 also records training and validation MAEs for every size, model and seed. Test labels already inspected during A03 are reused for comparison.

The `counts` model in A04 includes all 20 graph counts and matches A03's `graph` and A05's `ridge`. In A06, `elements` uses five elemental counts, `graph` uses all 20 and `per_atom` learns a response divided by heavy-atom count. All saved A06 predictions are reconstructed molecular responses in cubic bohr. The [transfer tests](tests/test_transfer.py) verify the atom lists, the raw coordinate example, the predictions and their derived errors.
