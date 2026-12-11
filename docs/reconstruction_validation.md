# Reconstruction adapter checks

A copy of the candidate was built and installed with pip into a separate Python 3.10 virtual environment. The numerical dependencies were provided by the host installation at the versions recorded in `requirements-tested.txt`. The checks ran on CPU from outside the research working tree.

All four original training bundles loaded strictly into the corresponding branch encoder, latent expansion network, geometry prior and local field decoder. For each capacity, the exported tensors were taken from a matched pair of surface and readout checkpoints. Neither patient-specific inputs nor trained weights are distributed in this candidate.

| Test on the same procedurally generated three-branch object | Code width | Mask Dice |
|---|---:|---:|
| B2 original research weights | 2 | 0.8834 |
| B4 original research weights | 4 | 0.9118 |
| B8 original research weights | 8 | 0.9422 |
| B16 original research weights | 16 | 0.9567 |
| B4 fitted from scratch on this synthetic object, 500 steps | 4 | 0.8324 |

These figures are implementation checks on a 48 × 40 × 40 synthetic grid. The final row is an in-sample fit. All five runs used the same geometry and a single encoder pass at inference. The paper reports cohort-level reconstruction under its specified refinement and evaluation protocol. The random-initialization example was tested separately and returns three four-dimensional codes without reporting an accuracy score.

A second install from the final ZIP produced 0.8262 Dice after fitting the same synthetic example from scratch. Treat these CPU demonstration values as observed runs, not fixed acceptance thresholds.
