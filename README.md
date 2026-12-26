# Molecular Machine Learning

Ten executable investigations follow molecular calculations from electronic structure to tested predictions. Each includes the full derivation, Python code, computed results and an interactive Colab notebook. Start with a CPU and run the cells in order.

[Part A · Molecular properties](studies/A-molecular-properties/) · [Part B · Potential surfaces](studies/B-potential-surfaces/) · [Reproduce](REPRODUCING.md) · [References](REFERENCES.md)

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

## Work with the evidence

| Resource | Contents |
|---|---|
| [Properties](studies/A-molecular-properties/) · [Surfaces](studies/B-potential-surfaces/) | Direct notebook downloads and interactive controls |
| [Data provenance](data/) | Original record, source checksums, sampling decisions and exact split labels |
| [Reusable Python](src/molml/dipole.py) | Feature queries, training-only scaling, ridge fit, prediction and tuning |
| [Molecular coordinates](src/molml/surfaces.py) | Reusable formaldehyde, ethanol and dihedral functions |
| [Results](runs/) | Each held-out prediction, signed residual, nearest training identity and summary metrics |
| [Reproduction](REPRODUCING.md) | Reference environment, execution commands and validation boundaries |
| [Tests](tests/test_study.py) | Numerical comparisons, invariance checks, held-out label isolation and artifact checks |
| [References](REFERENCES.md) | Primary data, methods and links to library implementations |

For a new system, start by specifying which information will actually be available at prediction time. The entire investigation changes if the input is a geometry, a trajectory or an electronic state. The key decision is which observations must stay together when testing transfer.
