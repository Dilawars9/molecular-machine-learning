# Energy and gradient records for Part D

[Part D](../../studies/D-neural-potentials/) · [Generate the records](../../calculations/forces.py) · [Rigid paths in Part B](../../calculations/README.md)

These are original gas-phase, neutral, closed-shell calculations with PySCF 2.12.1. We use RHF/6-31G* with spherical functions, nuclear repulsion included, `conv_tol=1e-11` and at most 100 SCF cycles. Each label requires a converged wavefunction. This modest reference level makes a full regeneration affordable. Its agreement with experiment is a different question from how well a network learns that reference.

## Formaldehyde

At equilibrium carbon is at the coordinate origin. In the symmetry plane set oxygen at $(r,0,0)$ and the two hydrogens at $(x,\pm y,0)$. Solve for zero derivatives along $r,x,y$ and check every Cartesian component of the analytic gradient. The optimized energy is −113.8656852629 Hartree. The largest residual gradient is below $10^{-7}$ Hartree/bohr. The [analytic Hessian and vibrational analysis](https://pyscf.org/pyscf_api_docs/pyscf.hessian.html) give six positive vibrational wavenumbers near 1335, 1383, 1680, 2030, 3157 and 3230 inverse centimetres. They are unscaled harmonic calculations.

In the space orthogonal to rigid translations and rotations diagonalize $M^{-1/2}HM^{-1/2}$. The unit eigenvectors $u_j$ and eigenvalues $k_j$ give the quadratic energy in Hartree as $\sum_j k_j q_j^2/2$. Use masses in u and displacements in bohr. For independent standard normal numbers $a_j$ set

$$
q_j=\frac{a_j}{\sqrt{627.509474 k_j}},
\qquad
R_i=R_i^0+\frac{0.52917721092}{\sqrt{m_i}}\sum_j q_j u_{ji}.
$$

This chooses a mean quadratic energy of 0.5 kcal/mol per mode. We recalculate the energy and gradient at every displaced geometry. The harmonic expression is only a sampling rule. This sample represents a local neighbourhood of the minimum. It has no time order or assigned physical temperature.

Seed 20261226 spawns 16 streams. Each generates 16 six-dimensional draws. Keep both signs of each draw side by side. Neighbouring rows in a pair are correlated. Treat them as one unit for splitting or resampling. Batches 0–11 train, 12–13 validate and 14–15 test, giving 384, 64 and 64 geometries. The test measures interpolation in this sampling law. The same benchmark is revisited across chapters, so it cannot serve as a blind final assessment of a method developed by reading all five chapters.

| Key in [formaldehyde.npz](formaldehyde.npz) | Contents |
|---|---|
| `R0`, `E0`, `G0` | Equilibrium coordinates in Å, absolute energy in Hartree and Cartesian gradient in Hartree/bohr |
| `mass`, `hessian` | Four isotope-averaged masses in u and the Hessian in Hartree/bohr² indexed by atom, atom, axis, axis |
| `modes`, `k`, `freq` | Six mass-weighted unit modes of shape (6, 4, 3), curvature in Hartree/(bohr² u) and wavenumber in cm⁻¹ |
| `R`, `Eh`, `G`, `cycles` | (512, 4, 3) coordinates in Å, Hartree energies, Hartree/bohr gradients and SCF cycle counts. Atom order C, O, H, H |
| `q`, `batch`, `split` | Signed mode amplitudes in bohr √u, sampling batch, split name |
| `step`, `fdEh` | Step in Å and 24 new single-point energies in Hartree at row 0, indexed by atom, axis and sign (minus then plus) |

## Ethanol

[ethanol.npz](ethanol.npz) contains 24 points at 15° spacing on the [same rigid C–C–O–H path](../../src/molml/surfaces.py) as Part B. `phi` is in degrees. `R`, `Eh`, `G` and `cycles` use the conventions above. Atom indices 0, 1, 2 and 3 define the torsion, with H(O) at index 3. Multiplying the Cartesian force by the path tangent gives a generalized force per radian. The rest of the molecule is frozen. An unconstrained dynamics calculation need not stay on that path.

## Rebuild and compare

From the repository root with [the reference environment](../../REPRODUCING.md) active, run

```bash
PYTHONPATH=src python calculations/forces.py --workers 4 --out recomputed/forces
```

The example run took about 30 seconds on four local CPU workers with one numerical thread each. Timings depend on hardware. The notebooks use the archived inputs. Their SHA-256 checks guard downloads. Across different machines compare regenerated values numerically, since electronic convergence histories and the last digits of the normal modes can change.

| File | SHA-256 |
|---|---|
| `formaldehyde.npz` | `a14e640c214369ef37dd804794ce8ebcd3378d24a0a36798a001796ef6bcf680` |
| `ethanol.npz` | `cfaabd820cfa126c135f156b84d8197a3a5600cd922c41c7ea2b3548bcdffa27` |
