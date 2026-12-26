# B · Learning ground-state potential surfaces

[Project home](../../README.md) · [Calculation inputs](../../calculations/) · [Local replay](../../REPRODUCING.md) · [Results](../../runs/) · [References](../../REFERENCES.md)

How many electronic calculations do we need to recover the shape of a molecular potential? The answer depends on where the new geometries lie and which observable matters. Follow two rigid scans from nuclear coordinates to predictions, then choose where to request new calculations.

| Investigation | Full text | Notebook | Colab |
|---|---|---|---|
| B01 · Molecular coordinates and symmetry | [Read](B01-coordinates.md) | [Open](B01-coordinates.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B01-coordinates.ipynb) |
| B02 · Kernel ridge interpolation | [Read](B02-kernels.md) | [Open](B02-kernels.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B02-kernels.ipynb) |
| B03 · Interpolation and extrapolation | [Read](B03-extrapolation.md) | [Open](B03-extrapolation.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B03-extrapolation.ipynb) |
| B04 · Gaussian processes and active learning | [Read](B04-acquisition.md) | [Open](B04-acquisition.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/B-potential-surfaces/B04-acquisition.ipynb) |

## From one point to a surface

**B01** lets you rotate the view independently of the geometry. Follow the oxygen out of the CH₂ plane or switch to ethanol and move the hydroxyl H. The orange point locates the corresponding energy. Every scan point comes from a separate RHF/6-31G* calculation. Only the specified coordinates change.

**B02** fits 9, 36 or 66 points and uses another 80 for validation. Vary the kernel length and penalty with the training locations fixed. In the plot below the reference and model share a color scale. The signed error has a much smaller range. White points mark fitting geometries. Reflection supplies the other half of the surface.

![RHF surface, 36-site ridge prediction and signed errors on formaldehyde](figures/B02-kernels-1.png)

**B03** moves a missing region from the interior to the end of the stretch. Switch between the three splits. On the ethanol scan, compare two equal budgets of eleven calculations. A periodic kernel still struggles to recover a high-energy region without nearby examples.

**B04** chooses each new calculation based on an assumed covariance, distance from existing samples, or random selection. Adjust the budget, starting seed and policy. The orange cross marks the next candidate, the white points are observations and the dashed boundary marks the reserved stretch interval. Compare absolute error with interval half-width using the shared scale on the bottom row.

![Reference, prediction, error and Gaussian process interval half-width at budget 24](figures/B04-acquisition-2.png)

## What counts as evidence?

| Study | Records | What can be checked |
|---|---|---|
| B01 | [Formaldehyde](../../data/formaldehyde.csv) · [Ethanol](../../data/ethanol.csv) · [Protocol](../../data/scans.json) | Absolute and relative energies, symmetry, SCF cycles and convergence |
| B02 | [Search](../../runs/B02-search.csv) · [Predictions](../../runs/B02-predictions.csv) · [Scores](../../runs/B02-metrics.csv) | Which fits won on validation and how they compared on the same 85 audit points |
| B03 | [Formaldehyde](../../runs/B03-surface.csv) · [Ethanol](../../runs/B03-ethanol.csv) · [Scores](../../runs/B03-metrics.csv) | Which points were hidden, which were shared and how much of the torsional energy rise was recovered |
| B04 | [Selections](../../runs/B04-paths.csv) · [Scores](../../runs/B04-metrics.csv) · [Final predictions](../../runs/B04-final.csv) | Whether paths are paired across policies and whether each withheld reference falls in its nominal interval |

B02–B04 answer different questions using different sampling protocols and kernels. Their headline errors cannot rank the methods. The same electronic grid is reused throughout. The held-out cases evaluate specific reconstruction experiments on these scans. None tests transfer to a new molecule or establishes accuracy in molecular dynamics.

[Continue to Part C · Learning from Newton-X trajectories](../C-trajectory-analysis/)
