# Molecular Machine Learning

Explore machine learning through electronic structure, molecular properties and nonadiabatic dynamics. The 28 chapters pair derivations with Python implementations, computed results and interactive notebooks. Each runs independently on a CPU.

[Start here · Foundations](studies/F-foundations/) · [Part A · Molecular properties](studies/A-molecular-properties/) · [Part B · Potential surfaces](studies/B-potential-surfaces/) · [Part C · Newton-X trajectories](studies/C-trajectory-analysis/) · [Part D · Neural potentials](studies/D-neural-potentials/) · [Reproduce](REPRODUCING.md) · [References](REFERENCES.md)

## Foundations · From a chemical measurement to an ML model

A model can reproduce every energy it saw during training and still give the wrong force between those geometries. The foundations follow examples like this from the electronic calculation to the fitted equation, the code and the experiment that exposes its limitations. They assume familiarity with molecular structure and electronic energies. The machine learning and its mathematics are developed along the way.

[Begin with F01](studies/F-foundations/F01-landscape.md) · [Open F01 in Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.ipynb) · [All foundation notebooks and data](studies/F-foundations/)

![Two periodic energy models coincide at the twelve training geometries but predict different torques between them](studies/F-foundations/figures/F02-functions-2.png)

*The same 12 ethanol training angles constrain both curves. At 37°, the teal model gives 1.829 kcal/mol per radian, nearly identical to the PySCF gradient projection. The orange model gives 0.397. [Explore the extra ripple in F02](studies/F-foundations/F02-functions.md).*

| Read on GitHub | Exploration | Run interactively |
|---|---|---|
| [F01 · ML in computational chemistry](studies/F-foundations/F01-landscape.md) | Start with two dipoles, fit a conditional mean, then change the unit of observation from a molecule to a geometry and a trajectory. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.ipynb) |
| [F02 · Physical and learned functions](studies/F-foundations/F02-functions.md) | Fit a periodic ethanol potential to 12 energies. Test its torque against a new PySCF analytic gradient at 37°. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.ipynb) |
| [F03 · Mathematics of molecular learning](studies/F-foundations/F03-mathematics.md) | Use formaldehyde to derive conditional variance, the geometry of least squares, singular vectors and gradients. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.ipynb) |
| [F04 · Training and regularization](studies/F-foundations/F04-optimization.md) | Watch gradient descent move through the energy fit. Explore step size, feature scaling, early stopping and ridge shrinkage. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.ipynb) |
| [F05 · Molecular representations](studies/F-foundations/F05-representations.md) | Construct fingerprints, inspect collisions, and rotate and reflect a molecule to separate invariant scalars from equivariant vectors. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.ipynb) |
| [F06 · Learning algorithms](studies/F-foundations/F06-algorithms.md) | Predict one electronic response using ridge, a regression tree, a radial basis and a neural network. Derive backpropagation and compare the fits. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.ipynb) |
| [F07 · Validation and uncertainty](studies/F-foundations/F07-validation.md) | Measure leakage caused by rotated copies. Calibrate a dipole interval and track what happens when a chemical family changes. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.ipynb) |
| [F08 · A complete molecular workflow](studies/F-foundations/F08-workflow.md) | Define a screening target from field derivatives, learn graph increments and save a reusable predictor that can decline an estimate. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F08-workflow.ipynb) |

### Three paths through the calculations

- **Molecular properties.** F01 and F05 establish how information enters the model. Follow [Part A](studies/A-molecular-properties/) from an electronic density to a predicted response. [F08](studies/F-foundations/F08-workflow.md) packages a screening model that accepts a SMILES string.
- **Potential energy surfaces.** F02–F04 connect physical coordinates, derivatives and optimization. [Part B](studies/B-potential-surfaces/) then compares interpolation, extrapolation and the selection of new electronic calculations. Continue with [Part D](studies/D-neural-potentials/) to fit Cartesian forces and propagate nuclei.
- **Excited states and dynamics.** F01, F05 and F07 establish the differences between structures, states and independent samples. [Part C](studies/C-trajectory-analysis/) follows 200 published Newton-X trajectories from the original output through hopping analysis and an early forecast.

## Part A · Molecular properties across chemical space

**How much can a molecular graph tell us about a permanent dipole?**

Two molecules below have exactly the same atom counts. Their computed dipole magnitudes differ by **20.74 D**. A model that sees only the formula must return the same prediction for both. What should we give it instead, and how can we tell whether the added information will help on a new family of molecules?

![QM9 isomers 118182 and 101807 with identical compositions, distinct formal charge patterns and different dipoles](studies/A-molecular-properties/figures/A01-data-2.png)

*This is the largest within-formula training contrast in our sample. Bars use the same colors as the molecule headings. The structures are 2D drawings. Reference dipoles come from electronic-structure calculations.*

[Start with a wave function](studies/A-molecular-properties/A01-data.md) · [Read the results](studies/A-molecular-properties/A03-errors.md) · [Reproduce locally](REPRODUCING.md) · [Download predictions](runs/predictions.csv)

## Follow the calculation

The six Part A notebooks form one investigation. Work from the density matrix to a tested model, or open any notebook independently. The Markdown copies contain the complete code, derivations, outputs and figures. In Colab, run all cells on a CPU to activate the controls. No GPU, Drive mount, API key or previous notebook session is required.

| Read on GitHub | What happens in the notebook | Run interactively |
|---|---|---|
| [A01 · Molecular data](studies/A-molecular-properties/A01-data.md) | Reconstruct dipoles with PySCF, read an original QM9 record, audit the split and explore isomer pairs. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.ipynb) |
| [A02 · Ridge regression](studies/A-molecular-properties/A02-ridge.md) | Derive and differentiate the loss, diagnose singularity, solve in NumPy and compare with scikit-learn. Move the penalty along a fitted path. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.ipynb) |
| [A03 · Held-out chemistry](studies/A-molecular-properties/A03-errors.md) | Measure leakage, compare four models, bootstrap differences and trace individual errors to their structures and nearest training neighbors. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.ipynb) |
| [A04 · Geometry and fingerprints](studies/A-molecular-properties/A04-geometry.md) | Rotate a molecule, construct pair-distance histograms and compare four feature sets under the same ridge protocol. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.ipynb) |
| [A05 · Trees and ensembles](studies/A-molecular-properties/A05-trees.md) | Build splits and boosting stages from scratch, then inspect learning curves and permutation importance. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.ipynb) |
| [A06 · Isotropic polarizability](studies/A-molecular-properties/A06-response.md) | Differentiate energies and dipoles in PySCF, then test size baselines and target scaling. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.ipynb) |

## What changed when we added local bonding information?

We selected 5,000 distinct connectivities from [QM9](https://doi.org/10.1038/sdata.2014.22). Each target is a B3LYP/6-31G(2df,p) dipole magnitude in debye for one reference geometry. The models see only graph-derived counts. The PySCF calculations in A01 check the dipole operator independently.

We used 3,050 non-nitriles for fitting and 653 for model selection. We then applied the same fitted models to two untouched test populations. Lower mean absolute error is better.

| Predictor | 654 random non-nitriles · MAE (D) | 643 held-out nitriles · MAE (D) |
|---|---:|---:|
| Training mean | 1.115 | 1.791 |
| Training median | 1.092 | 1.995 |
| Ridge with atom counts | 0.909 | **1.691** |
| Ridge with atom and environment counts | **0.837** | 1.853 |

![Dipole parity and signed residual plots revealing systematic underprediction on held-out nitriles](studies/A-molecular-properties/figures/A03-errors-1.png)

The additional features helped on the random test. On nitriles the model **underpredicted by 1.650 D on average**. The nitrile indicator was always zero during training, so no coefficient could be estimated for it. Other aspects of the chemical distribution changed too. The result limits where we can use this fitted model.

The paired change in MAE was −0.072 D for random non-nitriles and +0.163 D for nitriles. The corresponding 95% molecule bootstrap intervals were [−0.102, −0.041] and [+0.139, +0.185] D. These quantify test sampling variability conditional on the trained models. See [A03](studies/A-molecular-properties/A03-errors.md) for the failure analysis and limitations.

## Do geometry, nonlinear models or a new target change the conclusion?

A04–A06 use the same molecules and splits. The follow-up dipole experiments are exploratory because A03 exposed the test errors. Use the table to compare specific choices within a target. The units change in A06.

| Experiment and model | Random MAE | Nitrile MAE | Evidence |
|---|---:|---:|---|
| A04 · Ridge, graph counts plus 3D distances | 0.760 D | 2.034 D | [Four feature sets](runs/A04-metrics.csv) |
| A05 · Forest, graph counts | 0.732 D | 2.013 D | [Models](runs/A05-metrics.csv) · [Learning curves](runs/A05-learning.csv) |
| A06 · Polarizability, elemental counts | 2.236 bohr³ | 2.778 bohr³ | [Size baselines](runs/A06-metrics.csv) |
| A06 · Polarizability, graph counts | 1.577 bohr³ | 4.302 bohr³ | [Predictions](runs/A06-predictions.csv) |

A forest made more accurate predictions on the random test than ridge with the same inputs. It also made larger errors on the family we withheld. For polarizability, the simpler elemental model did better on nitriles. Both results show why choosing a test population belongs at the beginning of a calculation.

![The first carbonyl split and the forest learning curve across training sizes](studies/A-molecular-properties/figures/A05-trees-1.png)

*The first stump splits at half a carbonyl, separating zero from one or more. The shaded region shows the range across three seeds at each training size.*

## Part B · Learning ground-state potential surfaces

**If two models reproduce the minimum, can they both predict a barrier?**

We ran 441 rigid formaldehyde geometries and 72 rigid ethanol geometries at RHF/6-31G*. All 513 calculations converged. The formaldehyde scan combines C–O stretch with oxygen displacement out of the CH₂ plane. The ethanol scan rotates the hydroxyl group. [Inspect the geometries and reference protocol](calculations/).

| Read on GitHub | What happens in the notebook | Run interactively |
|---|---|---|
| [B01 · Coordinates and symmetry](studies/B-potential-surfaces/B01-coordinates.md) | Build signed coordinates, align structures, cross the torsion seam and reproduce two PySCF energies. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B01-coordinates.ipynb) |
| [B02 · Kernel ridge regression](studies/B-potential-surfaces/B02-kernels.md) | Derive the kernel system, implement Cholesky prediction and change length scale, penalty and sampling density. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.ipynb) |
| [B03 · Honest extrapolation](studies/B-potential-surfaces/B03-extrapolation.md) | Move a withheld region and check errors, minima, curvature and ethanol torsional barriers. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.ipynb) |
| [B04 · Gaussian processes](studies/B-potential-surfaces/B04-acquisition.md) | Derive the posterior and compare variance, distance and random sampling with equal electronic budgets. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.ipynb) |

![A planar formaldehyde cut and two predictions of the rigid ethanol torsional profile](studies/B-potential-surfaces/figures/B03-extrapolation-2.png)

*Both ethanol fits use eleven energies. The reference rises by 2.158 kcal/mol from anti to 0°. Spreading the calculations around the circle gives 2.082 kcal/mol. Leaving a wide arc around 0° unsampled gives just 0.985 kcal/mol.*

### Where the prediction breaks down

- **Interpolation.** A 36-point kernel fit reached 0.00317 kcal/mol mean absolute error on 85 held-out geometries. Choosing its length and penalty used 80 additional validation energies. [Inspect all candidate fits](runs/B02-search.csv).
- **Extrapolation.** For the same 22 geometries and 187 fitting energies, the error rose from 0.0267 to 0.0622 kcal/mol when the fit had to extend beyond the last sampled bond length. [Compare the masked regions](runs/B03-metrics.csv).
- **Uncertainty.** With 40 selected energies, Gaussian process variance sampling gave 0.078 kcal/mol validation MAE and 2.655 kcal/mol MAE on the stretched-bond test strip, averaged over 12 starts. Nominal 95% intervals covered 95.5% and 68.9% respectively. [Inspect the acquisition decisions](runs/B04-paths.csv).

Each experiment tests a specific choice on the same reference calculations. The errors measure agreement with a rigid electronic energy scan. They do not establish the accuracy of the underlying electronic method, a fully relaxed barrier or a trajectory. [Open the complete Part B index](studies/B-potential-surfaces/) for the matching predictions and interactive controls.

## Part C · Learning from nonadiabatic trajectories

**Can the first 10 fs of motion tell us whether fulvene will twist 30–40 fs later?**

Start with a harder measurement problem. TRAJ133 reports two apparently different active surfaces at 9.3 fs. By the end of C01 you can reconstruct exactly what happened. Follow the same molecules into a map of motion, test whether three clusters represent different pathways, then make an early prediction without using the answer in the inputs.

The source is [Toldo et al., *Fulvene DC-FSSH*](https://doi.org/10.6084/m9.figshare.14446998.v1), the coupling-vector reference ensemble in [do Casal et al.](https://ore.eu/article/view/49). All five studies use the same **200 Newton-X trajectories and 120,152 saved frames**. A CPU runtime downloads a [39 MB extract](data/fulvene/) with energies, complex coefficients, coordinates and event records. No Newton-X installation or Colab Pro subscription is needed.

![Fulvene hopping geometries showing 199 first switches and 273 total net downward switches colored by time](studies/C-trajectory-analysis/figures/C04-hopping-2.png)

*Left, one first net downward switch per trajectory that switches. Right, every net downward switch. Selecting just the first event removes many of the later twisted structures. Dashed lines mark the paper’s 30° and 1.55 Å boundaries.*

| Investigation | Calculation | Notebook |
|---|---|---|
| [C01 · Reading Newton-X](studies/C-trajectory-analysis/C01-newton-x.md) | Reconcile raw output, electronic amplitudes, incoming and outgoing states, energy conservation and missing frames. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.ipynb) |
| [C02 · Coordinates and motion](studies/C-trajectory-analysis/C02-motion.md) | Align the ring, calculate torsions and derive PCA by SVD. Measure the error in the reconstructed C5–C6 length. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.ipynb) |
| [C03 · Structural motifs](studies/C-trajectory-analysis/C03-motifs.md) | Implement k-means and density clustering. Change the metric, refit on fewer paths and locate switches at the original time resolution. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.ipynb) |
| [C04 · Surface hopping](studies/C-trajectory-analysis/C04-hopping.md) | Separate active and electronic populations. Align 273 downward switches and bootstrap whole trajectories. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.ipynb) |
| [C05 · Forecasting a twist](studies/C-trajectory-analysis/C05-forecast.md) | Fit a regularized logistic model from scratch. Assess probability calibration, ranking and uncertainty on 40 unseen paths. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.ipynb) |

### What the trajectories show

- **A saved state can hide events.** The accepted-event log contains 359 changes. Two cycles each contain a downward and an upward change, leaving 355 net switches. The net counts match the paper's Table 2. [Inspect the cycles](runs/C01-cycles.csv).
- **A return to S₁ changes the meaning of population decay.** At 20 fs, 48 of the 77 trajectories on S₁ previously occupied S₀ at a saved frame. Our active fractions at 20 and 60 fs differ from the paper's Table 1 central estimates. [C04](studies/C-trajectory-analysis/C04-hopping.md) gives both comparisons, the observed denominators and the effect of early endings.
- **Early prediction is uncertain.** On the 40 test trajectories, 11 reach the twist threshold during 40–50 fs. Logistic regression reduces mean log loss from 0.609 to 0.573 relative to training prevalence. The paired 95% bootstrap interval for the difference spans zero. [Inspect individual predictions](runs/C05-forecasts.csv) or [compare scores](runs/C05-scores.csv).

[Part C reading order and controls](studies/C-trajectory-analysis/) · [Original output and license](data/fulvene/) · [Rebuild the data](tools/fulvene.py) · [Run the checks](tests/test_trajectories.py)

## Part D · From a learned energy to molecular motion

Follow a ground-state formaldehyde calculation from a single set of nuclear coordinates to an 80 fs trajectory. The [reference data](data/forces/) contain 512 geometries displaced along all six vibrational modes, an analytic gradient at each geometry and 24 displaced energies for a finite-difference check. A second experiment turns the forces on ethanol into a torsional torque.

| Read on GitHub | Calculation | Run |
|---|---|---|
| [D01 · Learning an energy](studies/D-neural-potentials/D01-backpropagation.md) | Trace a formaldehyde geometry through a network. Derive and check 385 gradients in NumPy, transfer the weights to PyTorch and select an Adam checkpoint. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.ipynb) |
| [D02 · Forces and torques](studies/D-neural-potentials/D02-forces.md) | Differentiate distances, scaling and the network by hand. Compare with autograd, displaced quantum calculations and an ethanol torque. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.ipynb) |
| [D03 · Fitting energies and forces](studies/D-neural-potentials/D03-joint-training.md) | Differentiate a force loss with respect to a weight. Fit 18 matched models, compare learning curves and project a learned Hessian onto six RHF modes. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.ipynb) |
| [D04 · Molecular graphs](studies/D-neural-potentials/D04-messages.md) | Construct scalar and vector messages. Fit four graph models, bend formaldehyde and trace the corresponding operations in MACE source code. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.ipynb) |
| [D05 · Short molecular dynamics](studies/D-neural-potentials/D05-dynamics.md) | Implement velocity Verlet, cross-check against ASE and compare a joint fit and a softened control with direct PySCF propagation. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.ipynb) |

![Direct RHF checks on a learned trajectory and the C–H bond length from three independent propagations](studies/D-neural-potentials/figures/D05-dynamics-2.png)

*The orange trajectory uses a deliberately softened potential. At a 0.25 fs step it conserves its own total energy more closely than the teal model over 80 fs. After just 6 fs its C–H distance misses the direct RHF calculation by 0.055 Å, compared with 0.00041 Å for the joint fit. The first two panels use nine snapshots of the joint trajectory. The right panel compares separately propagated trajectories over the first 6 fs.*

All five chapters run independently on CPU. They use a compact network fitted to one molecule. D04 follows MACE in the source code without requiring its pretrained weights. D05 propagates a single ground-state surface. [Part C](studies/C-trajectory-analysis/) covers the separate problem of analyzing nonadiabatic trajectories.

[Part D reading order and controls](studies/D-neural-potentials/) · [Reference calculations](calculations/forces.py) · [Reusable potential](src/molml/well.py) · [Frozen model](runs/D03-well.npz) · [Checks](tests/test_neural_potentials.py)

## Work with the evidence

| Resource | Contents |
|---|---|
| [Foundations](studies/F-foundations/) · [Properties](studies/A-molecular-properties/) · [Surfaces](studies/B-potential-surfaces/) · [Newton-X](studies/C-trajectory-analysis/) · [Neural potentials](studies/D-neural-potentials/) | Direct notebook downloads and interactive controls |
| [Data provenance](data/) | Original record, source checksums, sampling decisions and exact split labels |
| [Reusable Python](src/molml/dipole.py) | Feature queries, training-only scaling, ridge fit, prediction and tuning |
| [Screening code](src/molml/screening.py) · [Fitted model](runs/F08-model.json) | Apply a graph-based polarizability model and inspect its reasons for abstention |
| [Molecular coordinates](src/molml/surfaces.py) | Reusable formaldehyde, ethanol and dihedral functions |
| [Results](runs/) | Each held-out prediction, signed residual, nearest training identity and summary metrics |
| [Reproduction](REPRODUCING.md) | Reference environment, execution commands and validation boundaries |
| [Tests](tests/) · [Foundations checks](tests/test_foundations.py) | Numerical comparisons, invariance checks, held-out label isolation and artifact checks |
| [References](REFERENCES.md) | Primary data, methods and links to library implementations |

For a new system, start by specifying which information will actually be available at prediction time. The entire investigation changes if the input is a geometry, a trajectory or an electronic state. The key decision is which observations must stay together when testing transfer.

## Reuse and attribution

Original code, including notebook code, uses the [MIT License](LICENSE-MIT). Original explanations, derivations and teaching figures use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [how to credit a chapter and reuse the QM9 and Newton-X data](LICENSE.md).
