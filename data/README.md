# Data and provenance

[Foundations](../studies/F-foundations/) · [Part A · QM9](#where-the-dipoles-come-from) · [Part B · Potential surfaces](../calculations/) · [Part C · Newton-X](fulvene/) · [Part D · Energies and gradients](forces/)

## Where the dipoles come from

Ramakrishnan, Dral, Rupp and von Lilienfeld, [Quantum chemistry structures and properties of 134 kilo molecules](https://doi.org/10.1038/sdata.2014.22), Scientific Data 1, 140022 (2014). The authors' [Figshare collection](https://doi.org/10.6084/m9.figshare.c.978904.v5) supplies the [raw records](https://doi.org/10.6084/m9.figshare.978904_D12), [geometry checks](https://doi.org/10.6084/m9.figshare.978904_D10) and [field definitions](https://doi.org/10.6084/m9.figshare.978904_D7) under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Please cite the authors. This repository contributes the extraction, split and analysis.

`record.xyz` is one original training record. `qm9.csv` retains the GDB index, first SMILES field and dipole magnitude in debye. `identity` is a canonical non-isomeric RDKit SMILES, `nitrile` marks the SMARTS `[#6]-[C]#[N]`, and `split` fixes each role. This identity convention ignores stereochemistry and does not merge tautomers. The dipoles are calculated for individual reference geometries at B3LYP/6-31G(2df,p).

### Reproduce the extract

The notebooks need only the small committed files. To reproduce the selection itself, use RDKit 2025.09.3 and run from the repository root.

```bash
mkdir -p /tmp/qm9-source
for id in 3195392 3195404 3195389
do
  curl -fLsS "https://ndownloader.figshare.com/files/$id" -o "/tmp/qm9-source/$id"
done
python tools/subset.py /tmp/qm9-source --out /tmp/qm9-example
python tools/geometry.py /tmp/qm9-source/3195389 --out /tmp/qm9-example/geometry.npz
diff -r -x README.md data /tmp/qm9-example
```

1. Verify all three publisher MD5s. Exclude the union of 3,054 records flagged by the geometry comparison and 11 difficult cases in the notes. Three overlap, leaving 130,823 candidates.
2. Order IDs by the SHA-256 hex digest of `sample1/` followed by the unpadded decimal ID. Read the first 5,400 candidates from the compressed stream, stopping selection at 5,000 eligible distinct connectivities. ID 33017 repeated an earlier connectivity. The manifest lists processing rejections before the cutoff.
3. Reserve all 643 nitriles. Order the remaining 4,357 identities by the digest of `split1/` followed by identity. Cut at rounded 70% and 85%. Both tests use the same training and validation data. No target enters selection.
4. Recheck file digests against [manifest.json](manifest.json). Preserve line endings when transferring files. The subset has its own sampling design. Its numbers should not be compared directly with leaderboard results on other splits.

### Optimized structures and response

A04 and A06 read `geometry.npz` from the same CC0 archive. [The extraction script](../tools/geometry.py) matches each record by GDB ID, first SMILES and dipole before recovering its Cartesian coordinates and field 7, the isotropic polarizability. `ids` follows the exact order in qm9.csv. For row i, take the slice from start[i] up to but excluding start[i+1] from both Z (atomic number) and R (positions in Å). The scalar alpha[i] is in cubic bohr. No electronic charges or orbital energies are used as inputs.

The uncompressed NumPy archive has SHA-256 `259cd2d8cec213ef1ef85178ccc7b3edd560a7ea31c5f0fe689cf9b70f6cfc08`. The original manifest describes the first two files. Use the pinned NumPy version for byte-for-byte archive comparisons.

## Part B · Rigid potential surfaces

[Formaldehyde](formaldehyde.csv) and [ethanol](ethanol.csv) are independent PySCF calculations for this project. Their IDs are local to each scan. They have no relationship to a QM9 row. The [calculation protocol](../calculations/README.md) gives atom ordering, units, definitions of zero energy and instructions to regenerate the files. [Settings and convergence](scans.json) are saved separately.

## Part C · Newton-X fulvene

The [source record and rebuild instructions](fulvene/) cover all 200 h-adjusted fulvene trajectories from [Toldo et al.](https://doi.org/10.6084/m9.figshare.14446998.v1), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive supplies coordinates, energies, electronic coefficients and event metadata alongside a short raw example. The [Part C index](../studies/C-trajectory-analysis/) maps each exported result to its calculation.
