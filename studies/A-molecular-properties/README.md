# A · Predicting molecular dipoles

[Project home](../../README.md) · [Source data](../../data/) · [Local setup](../../REPRODUCING.md) · [Results](../../runs/metrics.csv)

| Investigation | Full text | Notebook | Colab |
|---|---|---|---|
| A01 · From electron density to a graph | [Read](A01-data.md) | [Open](A01-data.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A01-data.ipynb) |
| A02 · Fitting a regularized model | [Read](A02-ridge.md) | [Open](A02-ridge.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A02-ridge.ipynb) |
| A03 · Evaluating chemical transfer | [Read](A03-errors.md) | [Open](A03-errors.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/A-molecular-properties/A03-errors.ipynb) |

## Reading the interactive figures

In **A01**, the rank slider selects a pair of training structures sharing a formula. The bars become identical when the selector switches to composition. Moving to connectivity reveals which parts of the molecular graph the chosen queries can see.

In **A02**, each slider position selects one regularization strength. The vertical lines connect the validation criterion and coefficient paths. Strong shrinkage eventually returns nearly the same prediction for every molecule.

In **A03**, the first control switches models. The second lets you inspect either test set and move from the largest absolute error toward smaller errors. The neighbor is chosen in the standardized training feature space. It remains the same for different models at a fixed molecular ID. Changing the model can reorder the error ranks.

![A held-out nitrile and its closest training structure](figures/A03-errors-2.png)

*At the largest nitrile miss, the reference magnitude exceeds the prediction by about 7.21 D. Compare the charge pattern and functional groups in the two structures.*
