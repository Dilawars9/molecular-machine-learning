# Foundations of molecular machine learning

[Project home](../../README.md) · [Data sources](../../data/) · [Local setup](../../REPRODUCING.md) · [Literature](../../REFERENCES.md) · [Validation code](../../tests/test_foundations.py)

The starting point is a computational chemistry calculation. Its output might become a label for a model, a feature for a more expensive calculation or an observation along a trajectory. Each change of role changes what the model is allowed to see and what constitutes a fair test.

The chapters develop the ML from the beginning. Each Markdown chapter contains every cell and its computed output. The notebook includes the same narrative plus live controls. In Colab choose a CPU runtime and **Runtime → Run all**. A local checkout works offline after installing the environment.

| Chapter | Full text | Notebook | Colab |
|---|---|---|---|
| F01 · ML in computational chemistry | [Read](F01-landscape.md) | [Open](F01-landscape.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F01-landscape.ipynb) |
| F02 · Physical and learned functions | [Read](F02-functions.md) | [Open](F02-functions.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F02-functions.ipynb) |
| F03 · Mathematics of molecular learning | [Read](F03-mathematics.md) | [Open](F03-mathematics.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F03-mathematics.ipynb) |
| F04 · Training and regularization | [Read](F04-optimization.md) | [Open](F04-optimization.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F04-optimization.ipynb) |
| F05 · Molecular representations | [Read](F05-representations.md) | [Open](F05-representations.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F05-representations.ipynb) |
| F06 · Learning algorithms | [Read](F06-algorithms.md) | [Open](F06-algorithms.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F06-algorithms.ipynb) |
| F07 · Validation and uncertainty | [Read](F07-validation.md) | [Open](F07-validation.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F07-validation.ipynb) |
| F08 · A complete molecular workflow | [Read](F08-workflow.md) | [Open](F08-workflow.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/F-foundations/F08-workflow.ipynb) |

## The progression

### From calculations to training data · F01 and F02

The first predictor assigns the same dipole to every structure with the same count of N, O and F atoms. The two molecules below are indistinguishable under that rule. Their different charge distributions matter.

![Neutral methyl ester with a hydroxyl group and a zwitterion, each represented by the same count of three heteroatoms](figures/F01-landscape-1.png)

Move the trial prediction in F01 and watch the unavoidable error that remains at the minimum. In F02 the ambiguity takes another form. Even after supplying a useful torsion, a sparse energy grid can leave completely different torques consistent with training. The analytic gradient at 37° offers a direct check.

### From coordinates to fitted coefficients · F03 and F04

Both chapters use the same formaldehyde scan. Follow a training error back to a missing structural coordinate, change the retained singular directions, then change how the optimizer travels through the same coefficient space. Scaling and regularization have different effects. The first can speed convergence while preserving the optimum. The second changes the objective and can improve validation error yet worsen the test result.

### From structural information to algorithms · F05 and F06

Rotate the pair of molecules with indistinguishable local descriptions. A radial feature should stay fixed while the centroid displacement rotates. F06 then holds the input and split fixed and varies the rule used to learn polarizability. One learner partitions the feature space, another constructs a basis from clusters, and the neural network moves its features in response to the target.

### From performance to use · F07 and F08

F07 trains a dipole predictor and uses a separate set of molecules to choose an interval radius. At a nominal 90%, empirical coverage is 585/654 on random non-nitriles and 371/643 on nitriles. F08 moves to a different target and asks the predictor to return a reason whenever it withholds an estimate. A large error remains possible even for accepted molecules.

![Coverage versus nominal level and signed dipole errors for non-nitriles and nitriles](figures/F07-validation-2.png)

## Explore the archived outputs

| Chapter | Numerical records | Interpretation |
|---|---|---|
| F01 | [Molecular predictions](../../runs/F01-dipoles.csv) · [Error summaries](../../runs/F01-scores.csv) · [S₁ occupancy](../../runs/F01-occupancy.csv) | The same operation of averaging estimates a different physical quantity in each population. |
| F02 | [Order selection](../../runs/F02-orders.csv) · [Predicted curve](../../runs/F02-curve.csv) · [37° check](../../runs/F02-offgrid.csv) | Compare the fit to an independent analytic gradient projection. |
| F03 | [Conditional variance](../../runs/F03-conditional.csv) · [Rank projections](../../runs/F03-projections.csv) | Only training geometries enter these decompositions. |
| F04 | [Penalties](../../runs/F04-penalties.csv) · [Predictions](../../runs/F04-predictions.csv) | Keep all displacements at the same C–O length together. |
| F05 | [Paired molecules](../../runs/F05-pair.csv) · [Fingerprint folding](../../runs/F05-folding.csv) | A compact code can distort similarities without duplicating a whole fingerprint. |
| F06 | [Model search](../../runs/F06-search.csv) · [Predictions](../../runs/F06-predictions.csv) · [Scores](../../runs/F06-scores.csv) | Compare four models and a constant on identical test molecules. |
| F07 | [Contaminated split](../../runs/F07-leakage.csv) · [Intervals](../../runs/F07-intervals.csv) | Keep the intentional leakage experiment separate from calibration. |
| F08 | [Selection](../../runs/F08-selection.csv) · [Audit](../../runs/F08-predictions.csv) · [Saved model](../../runs/F08-model.json) | The audit includes raw estimates for declined molecules so failures remain visible. |

## Reuse the final model

After the [local setup](../../REPRODUCING.md), install the project with `python -m pip install -e .`. Run this from the checkout root using the recorded RDKit version.

```python
from pathlib import Path
from molml.screening import restore

screen = restore(Path("runs/F08-model.json"))
print(screen("COC1CC1(O)C(C)O"))
print(screen("NC1C2(N)COC12C#N"))
```

The first input gives about 75.109 bohr³, against 75.19 in QM9. The second receives no value because its nitrile count is outside the training range. The [inference code](../../src/molml/screening.py) validates the graph and checks the training domain. The result is an educational estimate of a QM9-protocol static electronic polarizability. The screen does not establish an error bound or suitability for an experimental decision.

## Further exploration

[Part A](../A-molecular-properties/) develops properties, [Part B](../B-potential-surfaces/) develops potential surfaces, and [Part C](../C-trajectory-analysis/) develops nonadiabatic dynamics. The chapters reuse some molecules, tests and scans to make ideas comparable. Treat comparisons across the series as exploratory. A prospective research claim needs a fresh evaluation on independent data.
