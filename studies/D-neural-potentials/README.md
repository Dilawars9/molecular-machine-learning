# Part D · From a learned energy to molecular motion

[All investigations](../../README.md) · [Quantum calculations](../../data/forces/) · [Reproduction](../../REPRODUCING.md) · [References](../../REFERENCES.md)

Stretch one C–H bond of formaldehyde and watch how quickly it returns. The prediction depends on the model’s slope, the local curvature, the units of the gradient and the time step. These five chapters separate those effects. They begin with a single forward pass and end with a direct electronic structure comparison on the moving molecule.

Start at [D01](D01-backpropagation.md) to build the entire calculation. For the connection to electronic structure, [F02](../F-foundations/F02-functions.md) derives a torque and [B01](../B-potential-surfaces/B01-coordinates.md) constructs the earlier rigid scans. Each notebook loads its own inputs and runs on CPU. The Markdown chapters retain the derivations, runnable code, output tables and static versions of the controls.

| Read on GitHub | Interactive controls | Run |
|---|---|---|
| [D01 · Learning an energy](D01-backpropagation.md) | Change the distortion pair, epoch and validation geometry. Look for errors concealed by an average. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D01-backpropagation.ipynb) · [Notebook](D01-backpropagation.ipynb) |
| [D02 · Forces and torques](D02-forces.md) | Select a nucleus, axis and displacement window. Rotate the ethanol hydroxyl group to project forces onto a path. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D02-forces.ipynb) · [Notebook](D02-forces.ipynb) |
| [D03 · Fitting energies and forces](D03-joint-training.md) | Change the training size and normal mode. Compare the direction and magnitude of the restoring force. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D03-joint-training.ipynb) · [Notebook](D03-joint-training.ipynb) |
| [D04 · Molecular graphs](D04-messages.md) | Open the H–C–H angle. Change the graph radius while watching which neighbors enter and how the energy and torque respond. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D04-messages.ipynb) · [Notebook](D04-messages.ipynb) |
| [D05 · Short molecular dynamics](D05-dynamics.md) | Move through 80 fs, change the time step and switch bonds. Relate energy excursions to turning points and sampled distances. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-machine-learning/blob/main/studies/D-neural-potentials/D05-dynamics.ipynb) · [Notebook](D05-dynamics.ipynb) |

## One graph can miss an entire motion

![A short graph sees only three C-centered bonds and its scalar messages give zero energy change for a rigid bend](figures/D04-messages-1.png)

In [D04](D04-messages.md) a cutoff of 1.65 Å leaves the carbon bonds but excludes every edge between the outer atoms on this bend. Each retained distance stays fixed. Scalar radial messages then predict the orange horizontal line. Giving each message a direction permits the teal response. At +8° RHF predicts a change of 1.335 kcal/mol. Compare the short graph with the [wider graph](figures/D04-messages-2.png), where even a scalar network can see changing distances. This separates two ways to recover information about angles.

## Follow the data through the experiments

| Chapter | Evidence to inspect | What stays fixed |
|---|---|---|
| D01 | [Learning history](../../runs/D01-learning.csv) · [All predictions](../../runs/D01-energies.csv) | Both hydrogen orderings contribute to a single prediction. Validation determines the epoch. |
| D02 | [All force components](../../runs/D02-forces.csv) · [Ethanol torques](../../runs/D02-torque.csv) | The energy-only model is independently reconstructed. A derivative can agree with autograd and still disagree with the quantum force. |
| D03 | [Learning curves](../../runs/D03-learning.csv) · [Test errors](../../runs/D03-test.csv) · [Curvatures](../../runs/D03-curvature.csv) | Both arms use the same architecture and paired initializations. Only this within-chapter comparison isolates the extra force loss. |
| D04 | [Validation](../../runs/D04-validation.csv) · [Bend scan](../../runs/D04-bend.csv) · [Symmetries](../../runs/D04-symmetry.csv) · [Predictions](../../runs/D04-predictions.csv) | Only the message content and radius vary between the four model families. Each selects its own penalty. |
| D05 | [Step study](../../runs/D05-steps.csv) · [Motions](../../runs/D05-motion.csv) · [RHF snapshots](../../runs/D05-audit.csv) · [Direct trajectory](../../runs/D05-direct.csv) | Matched launches separate time discretization from errors in the potential. |

## Where the conclusions stop

Formaldehyde supplies one local ground-state well at a single level of theory. The split protects sampling batches, including pairs of opposite distortions. It tests interpolation under the same sampling rule. A new conformer, molecule, electronic state or dissociation path needs separate evidence. The ethanol projection probes one prescribed torsion. It cannot validate all 21 internal degrees of freedom.

To use the joint model outside the notebook, load the [frozen numerical weights](../../runs/D03-well.npz) with the [Python implementation](../../src/molml/well.py). The [reproduction example](../../REPRODUCING.md) specifies atom order, shape and units. For questions about state populations and hopping, return to the published [Newton-X trajectories in Part C](../C-trajectory-analysis/).
