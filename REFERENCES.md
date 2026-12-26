# Data, methods and implementations

[Part A](studies/A-molecular-properties/) · [Part B](studies/B-potential-surfaces/) · [Part C](studies/C-trajectory-analysis/) · [Reproduction](REPRODUCING.md)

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

## Part C · Nonadiabatic trajectories

### C01 · Newton-X and the source calculation

- Toldo, do Casal, Pinheiro and Barbatti (2021), [Fulvene DC-FSSH, v1](https://doi.org/10.6084/m9.figshare.14446998.v1). The [local data record](data/fulvene/) documents the h-adjusted archive, attribution, CC BY 4.0 declaration and conversion.
- do Casal et al., [Fewest switches surface hopping with Baeck-An couplings](https://ore.eu/article/view/49). See the computational details for the Wigner selection and electronic time steps, Tables 1 and 2 for the population and transition counts, and Eq. 19 and Figure 7 for fulvene geometry.
- Tully (1990), [Molecular dynamics with electronic transitions](https://doi.org/10.1063/1.459170). Barbatti et al., [Newton-X Platform](https://doi.org/10.1021/acs.jctc.2c00804). The archived text records determine the exact indexing in [our converter](tools/fulvene.py).

### C02 · Geometry and projection

- Kabsch (1978), [A discussion of the solution for the best rotation to relate two sets of vectors](https://doi.org/10.1107/S0567739478001680). See also [Principal component analysis](https://doi.org/10.1038/s43586-022-00184-w), Nature Reviews Methods Primers (2022).
- [ULaMDyn article](https://doi.org/10.1039/D4DD00374H) and [worked fulvene analysis](https://ulamdyn.com/ulamdyn_walking-through.html). C02 checks the first three pair distances. C03 uses alternative descriptors and the full set of trajectories.

### C03 · Clusters and comparisons

- Lloyd (1982), [Least squares quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489). Ester et al. (1996), [the DBSCAN paper](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf). Hubert and Arabie (1985), [Comparing partitions](https://doi.org/10.1007/BF01908075).
- [scikit-learn DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) checks training core membership. Extending labels to new frames by distance to a fixed training core is a separate decision made in C03.

### C04 · Hopping statistics and uncertainty

- [do Casal et al., Figure 7](https://ore.eu/article/view/49) defines the geometric regions. Read the caption for the direction of the inequalities. The analysis here also compares all switches with the first switch on each path.
- Efron (1979), [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552). C04 resamples trajectory IDs jointly over all times, treating each trajectory as the independent unit.

### C05 · Forecast evaluation

- Hastie, Tibshirani and Friedman, [The Elements of Statistical Learning](https://doi.org/10.1007/978-0-387-84858-7), chapter 4. Compare the penalized likelihood with [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
- Gneiting and Raftery (2007), [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). Saito and Rehmsmeier (2015), [precision–recall evaluation on imbalanced datasets](https://doi.org/10.1371/journal.pone.0118432). C05 separates the accuracy of probabilities from their ability to rank trajectories.
