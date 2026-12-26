# Fulvene · Newton-X source record

Part C reuses **Josene Toldo, Mariana do Casal, Max Pinheiro and Mario Barbatti, [Fulvene DC-FSSH, version 1](https://doi.org/10.6084/m9.figshare.14446998.v1) (2021)**, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [article's Data availability section](https://ore.eu/article/view/49) explicitly assigns that license to the underlying data. The repository record's API license fields were empty when checked. The original authors have no implied role in the new analysis. Keep this attribution with redistributed extracts.

## Which simulations?

Only [fulvene_adjnac.tgz](https://ndownloader.figshare.com/files/27635412), file 27635412, 501,785,121 bytes, Figshare MD5 `452be8af54512d92d398d5890ad6c06a`. This is the reference arm with explicit nonadiabatic coupling vectors and velocity adjustment along the coupling direction. The accompanying paper compares other arms. They are excluded here. The electronic structure is two-state averaged CAS(6,6)/6-31G* with COLUMBUS. Newton-X 2.2 build 15 records nuclear steps every 0.1 fs. The 200 starts are treated as independent samples from this protocol. All starting geometries are distinct. Neither that check nor a file name proves statistical independence.

## What changed?

[The converter](../../tools/fulvene.py) streams the original tarball without unpacking paths. It extracts selected printed numbers from `TRAJ*/RESULTS`, checks alignment and orders records by trajectory and nuclear step. [adjnac.npz](adjnac.npz) stores 120,152 rows in non-object arrays. It omits velocities, accelerations, substep probabilities and most logs. The three small text files preserve unedited lines for TRAJ133, steps 92–94 in [dyn.out](dyn.txt) and [en.dat](en.txt), and the corresponding accepted event in [sh.out](sh.txt). Spaces and precision belong to the original files.

| Key | Shape per frame | Meaning |
|---|---|---|
| `traj`, `step` | one integer each | Original trajectory ID and zero-based nuclear step |
| `bohr` | 12 × 3 | Coordinates in original order. Ring C1–C5, exocyclic C6 bonded to C5, H7–H10 on C1–C4, H11 and H12 on C6 |
| `energy` | 5 | `en.dat` time in fs, lower, upper, active potential and total energy in Hartree |
| `coeff` | 2 × 2 | `dyn.out` wave function states 1 and 2, real then imaginary part |
| `pre`, `state` | one integer each | Header state and state after applying `sh.out` cycles, respectively. Source 1 and 2 are relabeled 0 and 1 |
| `counts` | 2 | Header totals of accepted and rejected hops before processing this step |
| `mult` | integer | Number of accepted `sh.out` changes in this cycle. In two states their directions follow from `pre` and alternation |
| `log` | boolean | `nx.log` reports a hopping time. Here it matches a net surface change |
| `partition` | integer | Added split 0/1/2 for training, validation and test. NumPy default generator seed 21 permutes 1–200, assigning 120/40/40 whole trajectories in that order |

Two cycles have two changes each. TRAJ196 at 7.5 fs and TRAJ197 at 6.7 fs return to the same surface. Three records stop early. The files establish the observation window, without identifying a physical cause for missing final frames. C01 and C04 keep both distinctions explicit.

## Rebuild from the published simulation

From the repository root, download the single archive linked above and run

```bash
python tools/fulvene.py /path/to/fulvene_adjnac.tgz --output /tmp/fulvene-check
python - <<'PY'
import numpy as np
from pathlib import Path
a, b = Path('data/fulvene'), Path('/tmp/fulvene-check')
with np.load(a/'adjnac.npz') as x, np.load(b/'adjnac.npz') as y:
    assert set(x.files) == set(y.files)
    for key in x.files:
        np.testing.assert_array_equal(x[key], y[key])
for name in ['dyn.txt', 'en.txt', 'sh.txt']:
    assert (a/name).read_bytes() == (b/name).read_bytes()
PY
```

The distributed NPZ has SHA-256 `30ead3076046c926d6dac35983b25e0e270e3a27caab1e796311ab99453ce95a`. Check the array values when comparing new ZIP implementations. Each study verifies the published file before loading it. [Read the primary paper, especially Tables 1–2 and Figure 7](https://ore.eu/article/view/49).
