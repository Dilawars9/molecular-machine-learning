# Data, methods and implementations

[Foundations](studies/F-foundations/) · [Part A](studies/A-molecular-properties/) · [Part B](studies/B-potential-surfaces/) · [Part C](studies/C-trajectory-analysis/) · [Part D](studies/D-neural-potentials/) · [Reproduction](REPRODUCING.md)

## Foundations · Sources alongside the calculations

### F01 · Learning tasks in computational chemistry

[Butler et al., Machine learning for molecular and materials science](https://doi.org/10.1038/s41586-018-0337-2) introduces the range of scientific tasks. F01 puts three examples side by side, calculated properties from [QM9](https://doi.org/10.1038/sdata.2014.22), a [PySCF ethanol scan](calculations/) and [Toldo et al.'s fulvene trajectories](https://doi.org/10.6084/m9.figshare.14446998.v1). [Ahneman et al.](https://pubmed.ncbi.nlm.nih.gov/29449509/) supply the experimental counterpart in C–N coupling.

- [Δ-learning](https://doi.org/10.1021/acs.jctc.5b00099) targets a correction to a cheaper method. [ANI-1ccx](https://doi.org/10.1038/s41467-019-10827-4) shows transfer to a different level of electronic structure. [Active sampling](https://doi.org/10.1063/1.5023802) changes which labels are requested.
- [MolCLR](https://doi.org/10.1038/s42256-022-00447-x) illustrates self-supervision, [MolE](https://doi.org/10.1038/s41467-024-53751-y) illustrates graph pretraining, and [REINVENT 4](https://doi.org/10.1186/s13321-024-00812-5) illustrates generative design and reward-driven optimization.
- [Machine learning and excited-state molecular dynamics](https://doi.org/10.1088/2632-2153/ab9c3e) provides the broader context for [SchNarc with SHARC](https://doi.org/10.1021/acs.jpclett.0c00527) and [MELTS with Newton-X](https://doi.org/10.1021/acs.jctc.5c01454). [The Newton-X MELTS tutorial](https://light-and-molecules.gitlab.io/newton-x-package/tutorial/active_learning_melts/) shows the simulation workflow. The notebook uses existing dynamics for analysis.

### F02 · From a periodic coordinate to a derivative

Compare the role of torsional harmonics in [OPLS-AA](https://doi.org/10.1021/ja9621760) with the complete rigid energy cut fitted in F02. [Discrete Fourier and cosine transforms](https://www.d.umn.edu/~mhampton/NA/DFT/) explain the sampling identities. [PySCF gradients](https://pyscf.org/pyscf_api_docs/pyscf.grad.html) provide a reference at a new angle. [Chmiela et al.](https://doi.org/10.1126/sciadv.1603015) and [Unke et al.](https://doi.org/10.1021/acs.chemrev.0c01111) connect the derivative test to force learning.

### F03 · Mathematical tools

[Boyd and Vandenberghe, Introduction to Applied Linear Algebra](https://stanford.edu/~boyd/vmls/) develops vector spaces and least squares. [Strang's lecture on singular value decomposition](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/) explains the projection argument. [Conditional expectation and variance](https://www.probabilitycourse.com/chapter5/5_1_5_conditional_expectation.php) gives the statistical interpretation of averaging over missing displacements.

### F04 · Learning by optimization

[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) develops the quadratic objective and descent methods. [Hoerl and Kennard](https://doi.org/10.1080/00401706.1970.10488634) introduce ridge shrinkage. [The scikit-learn objective](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) uses a sum of squares. F04 converts the penalty from a mean-loss convention before comparing solutions.

### F05 · Descriptors and transformation laws

[Rogers and Hahn](https://doi.org/10.1021/ci100050t) describe extended-connectivity fingerprints. The explicitly enumerated local tags in F05 are a teaching implementation. Compare them with [RDKit’s Morgan implementation](https://www.rdkit.org/docs/cppapi/namespaceRDKit_1_1MorganFingerprints.html). [Behler's symmetry functions](https://doi.org/10.1063/1.3553717) motivate radial features. [PhysNet](https://arxiv.org/abs/1902.08408) and [PaiNN](https://proceedings.mlr.press/v139/schutt21a.html) illustrate how molecular networks handle different observables.

### F06 · Comparing learners

The implementations connect [regression tree splitting](https://scikit-learn.org/stable/modules/tree.html), [PCA](https://doi.org/10.1038/s43586-022-00184-w), [Lloyd's algorithm](https://doi.org/10.1109/TIT.1982.1056489), [radial basis networks](https://www.complex-systems.com/abstracts/v02_i03_a05/) and [backpropagation](https://doi.org/10.1038/323533a0). [An Introduction to Statistical Learning](https://doi.org/10.1007/978-1-0716-1418-1) is a useful companion for model comparison.

### F07 · Uncertainty on an unfamiliar chemical family

[Rupp et al.](https://doi.org/10.1103/PhysRevLett.108.058301) introduce Coulomb-matrix representations in molecular learning. [Sheridan](https://doi.org/10.1021/ci400084k) examines prospective prediction using time splits. F07 changes the chemical family instead. [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) explain the split conformal rank and the exchangeability condition behind a coverage guarantee.

### F08 · Reproducible screening

[Finite-field response theory](https://manual.q-chem.com/5.2/Ch11.S14.html) connects derivatives and units. [Atomic polarizability tensors](https://doi.org/10.1021/jp011135%2B) motivate examining additive hypotheses. The fitted graph coefficients are statistical increments. [The RDKit Book](https://rdkit.org/docs/RDKit_Book.html) defines the graph processing conventions. [Model cards](https://arxiv.org/abs/1810.03993) motivate reporting intended use, failures and abstentions alongside performance.

## Part A · Molecular properties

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

## Part B · Potential surfaces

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

## Part D · Learning forces and propagating nuclei

The new [formaldehyde and ethanol records](data/forces/) come from the [PySCF calculation script](calculations/forces.py). Compare the [analytic RHF gradient](https://pyscf.org/_modules/pyscf/grad/rhf.html) with the [mass weighting and projection in harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html). The same electronic reference is used throughout Part D.

### D01 · One neural update

[Rumelhart, Hinton and Williams (1986)](https://doi.org/10.1038/323533a0) explain the reverse propagation of error. [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html) motivate the scale of the initial weights. Compare the moment recurrences in [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980) with the [optimizer implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/optim/adam.py) and the storage convention of [PyTorch linear layers](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/modules/linear.py).

### D02 · Cartesian and generalized forces

[Pulay (1969)](https://doi.org/10.1080/00268976900100941) explains derivatives with moving basis functions. [Chmiela et al. (2017)](https://doi.org/10.1126/sciadv.1603015) develop an energy-conserving force field through gradient-domain learning. Compare that strategy with the use of [automatic differentiation](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) on the energy in D02. The [ethanol path](src/molml/surfaces.py) also appears in [F02](studies/F-foundations/F02-functions.md).

### D03 · Joint supervision

[Schütt et al. (2018)](https://doi.org/10.1063/1.5019779) discuss joint prediction of energies and forces by an atomistic network. D03 uses its own well-specific architecture to isolate the force contribution. [Liu and Nocedal (1989)](https://doi.org/10.1007/BF01589116) explain limited-memory BFGS. Follow the line search and repeated closure calls in the [optimizer source](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/optim/lbfgs.py).

### D04 · Equivariant messages

[SchNet](https://arxiv.org/abs/1706.08566) constructs filters from continuous distances. [PaiNN](https://proceedings.mlr.press/v139/schutt21a.html) carries scalar and vector channels. [MACE](https://arxiv.org/abs/2206.07697) generalizes these ideas through higher-order equivariant messages. D04 links its contractions to the [MACE interaction blocks](https://github.com/ACEsuit/mace/blob/v0.3.13/mace/modules/blocks.py). [MACE-OFF](https://doi.org/10.1021/jacs.4c07099) illustrates how the electronic reference and chemical coverage enter a transferable model.

### D05 · Trajectories and numerical checks

[Swope et al. (1982)](https://doi.org/10.1063/1.442716) give the velocity form of Verlet integration. [Hairer, Lubich and Wanner (2003)](https://doi.org/10.1017/S0962492902000144) treat its geometric and long-time behavior. Check the [ASE implementation](https://docs.ase-lib.org/_modules/ase/md/verlet.html) together with [ASE units](https://docs.ase-lib.org/ase/units.html). [Fu et al.](https://arxiv.org/abs/2210.07237) compare force errors with observables and stability in simulation.
