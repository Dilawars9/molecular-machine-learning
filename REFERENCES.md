# Data, methods and implementations

[Part A](studies/A-molecular-properties/) · [Part B](studies/B-potential-surfaces/) · [Reproduction](REPRODUCING.md)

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

### A04 · Graph and geometry representations

- [RDKit fingerprint generation](https://rdkit.org/docs/GettingStartedInPython.html) provides the circular fingerprint baseline. The radial descriptor is implemented directly in [A04](studies/A-molecular-properties/A04-geometry.md).
- [High-throughput electronic property prediction of cyclic molecules with 3D-enhanced machine learning](https://doi.org/10.1039/D5SC04079E). This provides context for the cost of conformational information across electronic properties.

### A05 · Trees and ensembles

- Breiman (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324).
- Friedman (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451).
- [Ensemble methods](https://scikit-learn.org/1.7/modules/ensemble.html) and [correlated permutation importance](https://scikit-learn.org/1.7/auto_examples/inspection/plot_permutation_importance_multicollinear.html) accompany the hand-built examples.

### A06 · Static response

- Compare the [QM9 property ordering](https://doi.org/10.6084/m9.figshare.978904_D7) to [the extraction code](tools/geometry.py). For the independent derivative check see [PySCF core Hamiltonian and dipole routines](https://pyscf.org/_modules/pyscf/scf/hf.html).

### B01 · Geometry, symmetry and electronic calculations

- [IUPAC Gold Book, torsion angle](https://goldbook.iupac.org/terms/view/T06406). Compare the atom order and orientation with the projection formula used for ethanol.
- Kabsch (1976). [A solution for the best rotation to relate two sets of vectors](https://doi.org/10.1107/S0567739476001873). Basis of the least-squares alignment in B01.
- [PySCF SCF methods](https://pyscf.org/user/scf) and [the precise input generator](calculations/scans.py) document how this repository obtained its reference labels.

### B02 · Kernel regression

- [Scikit-learn RBF definition](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html) and [KernelRidge source](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/kernel_ridge.py). Match the Gaussian length scale and the sum-loss penalty before comparing solvers.
- Unke et al. (2021). [Machine Learning Force Fields](https://doi.org/10.1021/acs.chemrev.0c01111). Context for extending energy interpolation to molecular forces.

### B03 · Testing molecular surfaces

- [Δ-machine learning for ethanol potentials](https://doi.org/10.1021/acs.jctc.4c00977). Compare the observables in a full-dimensional ethanol study with the rigid scan here.
- Fu et al. [Forces are not Enough](https://arxiv.org/abs/2210.07237). Why a static prediction benchmark leaves dynamical behavior unresolved.

### B04 · Uncertainty and acquisition

- Rasmussen and Williams (2006). [Gaussian Processes for Machine Learning, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf). Conditional Gaussian distributions and regression.
- [Active learning in Gaussian process interpolation of potential energy surfaces](https://doi.org/10.1063/1.5051772). An application of adaptive design to molecular interaction energies.
- [GaussianProcessRegressor source](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/sklearn/gaussian_process/_gpr.py). Compare the covariance units of the diagonal term and the two triangular solves.
