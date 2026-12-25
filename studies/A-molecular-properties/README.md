# A · Predicting dipoles and polarizabilities

[Project home](../../README.md) · [Source data](../../data/) · [Local setup](../../REPRODUCING.md) · [Results](../../runs/metrics.csv)

| Investigation | Full text | Notebook | Colab |
|---|---|---|---|
| A01 · From electron density to a graph | [Read](A01-data.md) | [Open](A01-data.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.ipynb) |
| A02 · Fitting a regularized model | [Read](A02-ridge.md) | [Open](A02-ridge.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.ipynb) |
| A03 · Evaluating chemical transfer | [Read](A03-errors.md) | [Open](A03-errors.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.ipynb) |
| A04 · Geometry and fingerprints | [Read](A04-geometry.md) | [Open](A04-geometry.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A04-geometry.ipynb) |
| A05 · Trees and ensembles | [Read](A05-trees.md) | [Open](A05-trees.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A05-trees.ipynb) |
| A06 · Isotropic polarizability | [Read](A06-response.md) | [Open](A06-response.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A06-response.ipynb) |

## Reading the interactive figures

In **A01**, the rank slider selects a pair of training structures sharing a formula. The bars become identical when the selector switches to composition. Moving to connectivity reveals which parts of the molecular graph the chosen queries can see.

In **A02**, each slider position selects one regularization strength. The vertical lines connect the validation criterion and coefficient paths. Strong shrinkage eventually returns nearly the same prediction for every molecule.

In **A03**, the first control switches models. The second lets you inspect either test set and move from the largest absolute error toward smaller errors. The neighbor is chosen in the standardized training feature space. It remains the same for different models at a fixed molecular ID. Changing the model can reorder the error ranks.

![A held-out nitrile and its closest training structure](figures/A03-errors-2.png)

*At the largest nitrile miss, the reference magnitude exceeds the prediction by about 7.21 D. Compare the charge pattern and functional groups in the two structures.*

In **A04**, change the training molecule and rotate it. Compare the moving xy projection with the unchanged pair-distance features.

In **A05**, select a molecular feature to inspect the first candidate splits. Switch between forest and boosting validation curves as the number of training molecules grows.

In **A06**, compare two test populations at fixed model or change the model at fixed population. The group counts under each tick help distinguish a rare example from a pattern supported by hundreds of molecules.
