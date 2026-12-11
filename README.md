# HiBranch

**Hierarchical Implicit Representations for Anatomical Tree Modeling**

HiBranch assigns a common branch index to tree connectivity, centerline geometry and a short surface code. A learned decoder expands the branch codes and blends local implicit fields into a continuous surface. This release candidate includes a CPU example that starts from a binary mask and saves the fitted branch geometry, surface codes and reconstructed mask.

## Run a reconstruction

From the repository root, use Python 3.10 or later in a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/fit_synthetic.py --out demo/synthetic_b4.pt
python examples/reconstruct.py --weights demo/synthetic_b4.pt --out demo/reconstruction
```

The first command after installation spends 500 optimizer steps fitting the B4 architecture on a single procedurally defined Y-shaped tube. The second reconstructs the same tube. No download, GPU, medical image or research checkpoint is required. The Dice value in this example measures fit to this one synthetic training object. The paper’s results use separately trained networks and independent evaluation cases.

For a quick architecture check, run `python examples/reconstruct.py --out demo/untrained`. This uses random weights and suppresses the accuracy metric. To use a different mask and a compatible trained surface model:

```bash
python examples/reconstruct.py --mask binary_mask.npy --spacing 0.8 0.5 0.5 \
    --weights surface_b4.pt --out demo/my_case
```

The input must be a three-dimensional binary NumPy array. Supply physical voxel spacings in the order of the array axes (for example z, y, x). The spacing is used for centerline fitting, field queries and the radial observations. Supply a cropped volume with sufficient background around the tree.

## What the surface example returns

`result.npz` contains the reference and predicted masks, voxel spacing, per-branch surface codes, standardized geometry offsets, branch scales, parent indices, and the root pose. The demo uses unit statistics to express the relative geometry offsets. When reproducing a trained generative model, use its matching training-set statistics. `summary.json` records the branch count, code width, grid size and, with supplied weights, mask Dice.

The demo skeletonizes a binary mask, fits cubic branch curves, enforces shared attachment points and uses fitted branch radii to place the supports. It samples the signed-distance observations, passes them through the trained architecture, and queries the implicit field in chunks on the input grid. It uses the encoder’s initial surface code, one portable cubic-fitting preset and a fixed foreground convention. The individual code refinement, data-specific preprocessing, and evaluation protocol used for the paper are distinct from this demonstration.

To compute all four reconstruction measures for one example, run `python examples/score_reconstruction.py --result demo/reconstruction/result.npz`. The output uses the study units (DSC, TD and BD in percent, clDice as a fraction). [Scoring details](docs/reconstruction_metrics.md) describe branch parsing, empty inputs and optional frozen reference sidecars.

## Match the paper configurations

| Configuration | Surface scalars per branch | Role |
|---|---:|---|
| B2 | 2 | Smallest reconstruction setting |
| B4 | 4 | Main setting for generation |
| B8 | 8 | Intermediate reconstruction setting |
| B16 | 16 | Best reconstruction setting selected on validation |

See `configs/surface.json` for shared-network training settings extracted from the individual B2/B4/B8/B16 configurations. Use [paper_results](paper_results/README.md) for the reported aggregates and their split labels.

## Code and resources

- `hibranch/geometry.py` contains skeleton graph construction, cubic fitting, branch-relative coding, support placement and spatial queries.
- `hibranch/observations.py` and `hibranch/surface.py` contain radial observations, the shared encoder, branch-code expansion, the geometry prior, local field network and field blending.
- `python -m examples.condition_tree` demonstrates class-conditioned topology sampling, attachment at known interfaces and geometric attribute control. [Topology and conditioning](docs/conditioning.md) describes its inputs.
- `python -m examples.sample_content` exercises the topology-conditioned content diffusion model with synthetic inputs. See [input conventions and reference checks](docs/content_diffusion.md).
- `SOURCE_MAP.json` identifies the originating research files and symbols for the surface and geometry modules. The public adapter and synthetic data are contained in `hibranch/reconstruct.py` and `examples/`.
- `tools/export_surface_weights.py` reads a **trusted** original training directory containing the matching `final.pt` and `shape_joint.pt` and exports a tensor-only inference bundle. Run `python tools/export_surface_weights.py --trusted-training-dir TRAIN_DIR --out surface_b4.pt`. The loader used by the example uses restricted weight-only deserialization. Keep original training states private because they can contain training arguments and other internal metadata.

Clinical images, per-patient masks, subject splits, third-party implementations and trained paper weights are outside this candidate. Dataset access and checkpoint distribution terms require separate author approval. The original HiBranch software is licensed under [Apache-2.0](LICENSE). The paper and its supplementary material are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The synthetic example and parameter documentation are sufficient for exercising the included reconstruction path; reproducing the full tables also requires the authorized data, model states and study evaluation pipeline.
