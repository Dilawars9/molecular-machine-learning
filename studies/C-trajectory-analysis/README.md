# C · Learning from Newton-X trajectories

[Project home](../../README.md) · [Source and license](../../data/fulvene/) · [Reproduction](../../REPRODUCING.md) · [References](../../REFERENCES.md) · [Validation](../../tests/test_trajectories.py)

Fulvene returns to the ground state rapidly after excitation. Some trajectories switch back, and a smaller group develops a pronounced methylene twist. Follow the observations from the original Newton-X lines to a model of the later motion. Each notebook runs independently on CPU. The full text includes the derivations, runnable cells, outputs and static figures. In Colab choose **Runtime → Run all** to activate the controls.

| Investigation | Full text | Notebook | Colab |
|---|---|---|---|
| C01 · Reading Newton-X | [Read](C01-newton-x.md) | [Open](C01-newton-x.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C01-newton-x.ipynb) |
| C02 · Coordinates and motion | [Read](C02-motion.md) | [Open](C02-motion.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C02-motion.ipynb) |
| C03 · Structural motifs | [Read](C03-motifs.md) | [Open](C03-motifs.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C03-motifs.ipynb) |
| C04 · Surface hopping | [Read](C04-hopping.md) | [Open](C04-hopping.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C04-hopping.ipynb) |
| C05 · Forecasting a twist | [Read](C05-forecast.md) | [Open](C05-forecast.ipynb) | [Run](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/C-trajectory-analysis/C05-forecast.ipynb) |

## Where to start

- **Analyzing your own surface hopping outputs?** Begin with C01, then C04. Build a frame table for each initial condition. Match events against the engine's own log and keep incoming states distinct from outgoing states. Recheck units, print stride, restart behavior and the basis of any electronic amplitudes.
- **Choosing an ML representation?** Use C02 and C03. Compare a visually compelling projection with its reconstruction error. Then change the clustering metric and see which conclusions survive. C03 connects geometry labels to switches at the original time resolution.
- **Making a prospective prediction?** Read C05. Freeze the observation and label windows, fit a prevalence baseline, derive a Newton update for logistic regression and compare held-out probabilities. The retrospective plots from C04 must stay out of the inputs.

## Explore the figures

| Study | Move the control | Evidence to inspect |
|---|---|---|
| C01 | TRAJ133 at step 93, then TRAJ196 at step 75 | [Per-path audit](../../runs/C01-audit.csv) · [Event cycles](../../runs/C01-cycles.csv) |
| C02 | Change time and the number of retained axes on a held-out trajectory | [Scores and geometry](../../runs/C02-projection.csv) · [Reconstruction errors](../../runs/C02-variance.csv) |
| C03 | Compare the closest structures from different training runs, then rotate them | [Assignments](../../runs/C03-motifs.csv) · [Stability](../../runs/C03-stability.csv) · [Event exposure](../../runs/C03-exposure.csv) |
| C04 | Choose a net downward switch and move ±4 fs around it | [Events](../../runs/C04-events.csv) · [Population histories](../../runs/C04-populations.csv) · [Aligned averages](../../runs/C04-profiles.csv) |
| C05 | Pick a test trajectory and move from the observation to the outcome window | [Probabilities](../../runs/C05-forecasts.csv) · [Penalty selection](../../runs/C05-penalties.csv) · [Scores](../../runs/C05-scores.csv) |

![A trajectory with the observation window and future scoring window alongside the molecule viewed along the exocyclic bond](figures/C05-forecast-2.png)

## Keep the experimental units straight

The [published ensemble](https://doi.org/10.6084/m9.figshare.14446998.v1) uses 200 initial conditions, sampled in the 4.00 ± 0.34 eV excitation window. The identities stay together in a fixed 120/40/40 split. C02–C03 learn transformations on training paths. C04 describes the full ensemble, retaining all paths while observed. C05 trains on 120, chooses the penalty on 40 and reports performance on 40. The later test is exploratory because the ensemble is public and has been examined in earlier analyses. Replication requires a fresh independent sample.

The **C03 twist** is an unsigned sine between projected ring and methylene edges. The **C04–C05 twist** is the paper's mean deviation from the initial cis and trans arrangements of four labeled dihedrals. The former is dimensionless, the latter in degrees. Substituting one for the other silently changes the meaning of a 30° threshold.

All coordinates come from archived calculations. The tasks analyze dynamics and forecast a structural event. They do not estimate a photoproduct quantum yield or train an electronic Hamiltonian for new trajectories.
