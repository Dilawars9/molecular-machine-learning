# Data, methods and implementations

[Study directory](studies/A-molecular-properties/) · [Reproduction](REPRODUCING.md)

### A01 · Which physical quantity is being learned?

- Ramakrishnan, Dral, Rupp and von Lilienfeld (2014). [Quantum chemistry structures and properties of 134 kilo molecules](https://doi.org/10.1038/sdata.2014.22). The original [Figshare collection](https://doi.org/10.6084/m9.figshare.c.978904.v5) includes the XYZ archive, property ordering and consistency flags. [Extraction details](data/README.md) document our modifications.
- Sun et al. (2020). [Recent developments in the PySCF program package](https://doi.org/10.1063/5.0006074). Compare the density contraction with [PySCF 2.12.1, hf.py](https://github.com/pyscf/pyscf/blob/v2.12.1/pyscf/scf/hf.py). Search for `make_rdm1` and `dip_moment`.
- [RDKit substructure matching](https://www.rdkit.org/docs/GettingStartedInPython.html#substructure-searching) and the [RDKit Book](https://www.rdkit.org/docs/RDKit_Book.html) explain SMILES parsing, SMARTS and implicit hydrogen handling.

### A02 · What does a regularizer do?

- Hoerl and Kennard (1970). [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634). Use the duplicate fluorine columns to study the role of regularization in a rank-deficient fit.
- [NumPy solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) and [least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) implement the two linear-algebra paths.
- Compare [the scikit-learn objective](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html) with the [1.7.2 solver source](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/linear_model/_ridge.py). Follow `_solve_svd` and inspect [feature standardization](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.StandardScaler.html).

### A03 · What would count as transfer?

- Wu et al. (2018). [MoleculeNet](https://doi.org/10.1039/C7SC02664A). Context for molecular benchmarks and the effect of splitting protocols.
- Kapoor and Narayanan (2023). [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804). Background for the duplicated-identity demonstration.
- Efron and Tibshirani (1993). [An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593). The unit of resampling here is a held-out molecule and its matched predictions.
