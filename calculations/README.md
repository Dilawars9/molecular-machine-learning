# Two rigid ground-state scans

[Coordinate functions](../src/molml/surfaces.py) · [Electronic calculation](scans.py) · [Settings and failures](../data/scans.json) · [Formaldehyde](../data/formaldehyde.csv) · [Ethanol](../data/ethanol.csv)

Each row is a fresh neutral closed-shell PySCF 2.12.1 restricted Hartree–Fock single point. The basis is spherical 6-31G*, the SCF energy threshold is 1e−11 hartree, and the maximum is 100 cycles. The total energy includes nuclear repulsion. No geometry optimization, vibrational zero-point correction or solvent term enters the reference. All 513 calculations converged. SCF convergence alone does not demonstrate wave function stability or experimental accuracy.

| Table | Motion | Fixed coordinates | Energy anchor |
|---|---|---|---|
| Formaldehyde | C–O length from 1.080 to 1.380 Å in 0.015 Å steps. Signed O height from −0.350 to 0.350 Å in 0.035 Å steps. | C at origin. CH₂ in xy with C–H 1.10 Å and H–C–H 116°. O has positive x, zero y and specified z. | 1.200 Å, planar |
| Ethanol | Signed C1–C2–O–H from −180° through 175° in 5° steps | C1–C2 1.52 Å, C2–O 1.43 Å, O–H 0.96 Å, C–H 1.09 Å. Tetrahedral carbon centers with staggered methyl. C2–O–H 108.5°. Only the hydroxyl H moves. | −180° |

Atom order is C, O, H at positive y, H at negative y for formaldehyde. Ethanol starts with methyl C1, methylene C2, O and hydroxyl H, then two methylene and three methyl hydrogens. The central bond points from C2 to O. The second endpoint at +180° would repeat the first geometry.

IDs are zero-based within each table. Coordinates `r` and `h` are in Å and `phi` is in degrees. `E_hartree` is absolute. `E` is the difference from that molecule's anchor multiplied by 627.509474 kcal/mol per hartree. A negative value simply lies below the chosen zero. Do not subtract reference energies across the two species.

## Regenerate the labels

From the repository root in the [reference environment](../REPRODUCING.md), run

```bash
PYTHONPATH=src python calculations/scans.py --workers 2 --out recomputed
```

Choose one worker on small machines. Each process uses one numerical thread. The output directory keeps new results separate from the published inputs. Inspect `scans.json` first. Nonconverged calculations retain a row and a failure ID and the script exits with an error. Treat those labels as unusable until resolved. Compare coordinates and energies numerically as in the following check. SCF cycle counts and last digits can change across platforms.

```python
import numpy as np
import pandas as pd

for name in ["formaldehyde", "ethanol"]:
    a = pd.read_csv(f"data/{name}.csv")
    b = pd.read_csv(f"recomputed/{name}.csv")
    assert b.converged.all()
    assert a.drop(columns=["cycles","E_hartree","E"]).equals(
        b.drop(columns=["cycles","E_hartree","E"]))
    np.testing.assert_allclose(a.E_hartree, b.E_hartree, rtol=0, atol=1e-8)
    np.testing.assert_allclose(a.E, b.E, rtol=0, atol=2e-5)
```

For background see [PySCF's SCF guide](https://pyscf.org/user/scf) and [Sun et al.](https://doi.org/10.1063/5.0006074).
