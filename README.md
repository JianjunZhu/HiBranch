# HiBranch

**Hierarchical Implicit Representations for Anatomical Tree Modeling**

A thin side branch can occupy few voxels yet determine which parts of an anatomical tree are connected. HiBranch represents each branch by its parent, a fitted centerline and a short surface code. All three share the same branch index within a tree. This lets the decoder place surface detail along the corresponding centerline and lets a user specify which parts of a tree to preserve when sampling the rest.

**Paper:** Submitted to arXiv.

**Authors:** Ruochong Lin, Ruizhi Liu, Yihao Qiu, Jiaming Peng, Tao Han, Zhanchuan Cai, and Jianjun Zhu.

![Three rows of HiBranch reconstructions, controlled samples and subtree completions across seven anatomies](docs/figures/teaser.png)

**Figure 1.** Each column follows one anatomy across all three tasks. In reconstruction, gray shows agreement, red false positives and blue false negatives. In generation, fixing topology, endpoints and scales allows local geometry and surface variation. In completion, orange marks the predicted additions.

[Model code and weights](#model-code-and-weights) · [Run the CPU example](#run-a-reconstruction) · [Data sources](#data-used-in-the-paper) · [Comparison methods](#comparison-methods) · [Paper figures](#paper-figures) · [Results as CSV](paper_results/README.md)

## Research highlights

- **Preserving thin branches with short codes.** With four surface scalars per branch (B4, the generation setting), HiBranch reaches 98.64% centerline Dice on 1,349 test structures. Increasing the code width to 16 in the validation-selected reconstruction setting raises volumetric Dice from 90.20% to 93.13%, with 98.98% centerline Dice. [Reconstruction results](paper_results/reconstruction_test.csv)
- **Choosing what varies in a generated tree.** Keeping centerline geometry fixed lets HiBranch sample different surfaces on the same branches. Keeping only the branching topology fixed lets both branch geometry and surface vary. Figure 1 illustrates locally constrained generation across all seven anatomies. The quantitative control experiment covers airway, pulmonary, coronary and hepatic trees. [Hierarchical control results](paper_results/hierarchical_control.csv)
- **Growing a missing subtree from a known cut.** Given the observed branches and the cut interface, HiBranch samples continuations whose missing topology is unknown. On the full test completion cohort, HiBranch improves mean missing-centerline F1 from 8.50% for nearest-neighbor retrieval to 10.65%, while observed-region Dice rises from 82.80% to 85.72%. The HiBranch scores average four candidates per input. [Completion results](paper_results/subtree_completion_test.csv)

## Data used in the paper

HiBranch was evaluated on **6,558 segmented structure records from 14 sources** across seven anatomy types. The frozen split contains **4,505 training, 704 validation and 1,349 test records**. Counts refer to curated structures. A subject can contribute more than one record, for example an artery and a vein. Paired structures and paired imaging modalities from one subject share a partition.

| Anatomy | Records | Sources used in HiBranch |
| --- | ---: | --- |
| Airway | 1,287 | CrossAir-1K (988 records), [ATM′22](https://atm22.grand-challenge.org/homepage/) |
| Pulmonary vessels | 2,706 | [Lung3D](https://github.com/HINTLab/ImPulSe), [AirRC](https://doi.org/10.6084/m9.figshare.26878867), [HiPaS](https://zenodo.org/records/14879605), [PARSE 2022](https://parse2022.grand-challenge.org/Dataset/) |
| Coronary arteries | 971 | [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) |
| Hepatic vessels | 683 | [HVM](https://zenodo.org/records/19885789), [HVA-CT](https://zenodo.org/records/19850108) |
| Cerebral vessels | 403 | [COSTA](https://zenodo.org/records/11025761), [TopBrain](https://zenodo.org/records/21972006) |
| Aorta | 399 | [TotalSegmentator](https://zenodo.org/records/22688904), [AVT](https://doi.org/10.6084/m9.figshare.14806362.v1) |
| Mesenteric vessels | 109 | [ColonVessels](https://zenodo.org/records/17407158) |

The links lead to the original providers, who specify the access terms for each dataset. The [cohort counts](paper_results/dataset_counts.csv) give the split for each anatomy. See also the [source publications and records](paper_results/DATA_SOURCES.md).

## Model code and weights

**Release scope.** The public [HiBranch package](hibranch/) contains the model components below, runnable synthetic examples and reconstruction metrics. The full study training and evaluation pipeline, cohort preprocessing, baseline adaptations and experiment drivers remain unreleased. The [published tables](paper_results/README.md) contain aggregate results.

**Trained weights.** The HiBranch checkpoints used for the paper are **unreleased**, including the B2/B4/B8/B16 surface models, the topology prior and the content diffusion model. The fitted completion classifier and cohort normalization statistics are also unreleased. The [CPU fitting example](examples/fit_synthetic.py) creates a B4 checkpoint locally on a synthetic Y-shaped tube. The [weight exporter](tools/export_surface_weights.py) requires an existing trained model. Neither supplies the paper weights.

| HiBranch component | Model source | Entry point or documentation |
| --- | --- | --- |
| Mask to branch geometry and surface | [Curve fitting and supports](hibranch/geometry.py), [radial observations](hibranch/observations.py), [surface encoder and implicit decoder](hibranch/surface.py) | [Reconstruction](examples/reconstruct.py) and [B2/B4/B8/B16 settings](configs/surface.json) |
| Anatomy-conditioned tree and branch content sampling | [Topology prior](hibranch/topology.py), [content diffusion network and sampler](hibranch/content_diffusion.py) | [Topology example](examples/condition_tree.py), [content sampling example](examples/sample_content.py) |
| Hierarchical and attribute control | [Content denoising](hibranch/content_diffusion.py), [geometric attributes and guidance](hibranch/attributes.py) | [Conditioning protocol](docs/conditioning.md) |
| Known-interface subtree completion | [Conditional topology sampler](hibranch/topology.py), [interface features and subtree attachment](hibranch/conditioning.py) | [Completion inputs and fitted components](docs/conditioning.md#known-interface-subtree-completion) |
| Reconstruction scoring | [DSC, clDice, tree-length and branch detection](hibranch/metrics.py) | [Score a reconstruction](examples/score_reconstruction.py) |

## Comparison methods

| Experiment | Methods evaluated alongside HiBranch |
| --- | --- |
| Reconstruction | [VAEsselSparse](https://arxiv.org/abs/2605.01382), [COIN](https://github.com/EmilienDupont/coin), [TrIND](https://github.com/sinashish/TreeDiffusion), [DeepSDF](https://github.com/facebookresearch/DeepSDF), [Occupancy Networks (OccNet)](https://github.com/autonomousvision/occupancy_networks), [VesselTok](https://github.com/chinmay5/vessel_tok), [DGCI](https://github.com/EndoluminalSurgicalVision-IMR/DGCI), and [MedVAE](https://github.com/StanfordMIMI/MedVAE). Two project references fit a separate implicit network to each case or reconstruct tubes directly from centerlines and radii. |
| Anatomy-class-conditioned generation | OccNet, TrIND, and VesselTok on airway, pulmonary, coronary, and hepatic trees. [VesselGPT](https://github.com/LIA-DiTella/VesselGPT-MICCAI) uses a supplied root and is compared separately on coronary and aortic trees. |
| Attribute control | VesselTok and HiBranch each produce eight candidates per target. Both are scored on the selected rendered mask. The paper separately evaluates direct guidance in HiBranch's code space. |
| Subtree completion | Nearest-neighbor retrieval, [PoinTr and AdaPoinTr](https://github.com/yuxumin/PoinTr), [IF-Net](https://github.com/jchibane/if-net), and DeepSDF on the full completion cohort. DGCI is compared on a matched subset of 210 test inputs. |

The reconstruction experiments distinguish official and project implementations of DeepSDF and OccNet. VAEsselSparse was reimplemented for this study. The VesselTok capacity curve uses its pseudo-radius representation, while the qualitative reconstruction comparison uses the true-radius adaptation.

### Baseline model code and checkpoints

The links below identify the upstream implementations. HiBranch does not distribute the baseline checkpoints used in its experiments. Upstream checkpoints, where available, follow the original authors’ terms and training protocols.

| Method in the paper | Where to find the model code |
| --- | --- |
| VAEsselSparse | [Original paper](https://arxiv.org/abs/2605.01382). The study used an in-house reimplementation. That implementation and its adapted variant are unreleased. |
| COIN | [Author repository](https://github.com/EmilienDupont/coin). The representation is fitted per instance. |
| TrIND | [TreeDiffusion](https://github.com/sinashish/TreeDiffusion). The results distinguish the paper setting and the project adaptation. |
| DeepSDF | [DeepSDF](https://github.com/facebookresearch/DeepSDF). The project-specific implementation reported separately in the results is unreleased. |
| Occupancy Networks | [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks). The project-specific implementation reported separately in the results is unreleased. |
| VesselTok | [VesselTok](https://github.com/chinmay5/vessel_tok). The project’s radius adaptations are unreleased. |
| DGCI | [DGCI](https://github.com/EndoluminalSurgicalVision-IMR/DGCI). |
| MedVAE | [MedVAE code](https://github.com/StanfordMIMI/MedVAE) and [upstream model weights](https://huggingface.co/stanfordmimi/MedVAE). |
| VesselGPT | [VesselGPT](https://github.com/LIA-DiTella/VesselGPT-MICCAI). |
| PoinTr and AdaPoinTr | Both architectures are in the [PoinTr repository](https://github.com/yuxumin/PoinTr). |
| IF-Net | [Implicit Feature Networks](https://github.com/jchibane/if-net). |
| Per-case INR, centerline + radius, nearest-neighbor retrieval | These are study-specific references. Their experiment scripts are unreleased. The INR is fitted per case. The geometric and retrieval references have no trained network weights. |

## Paper figures

![HiBranch model diagram showing branch-indexed topology, geometry and surface codes](docs/figures/method.png)

**Figure 2.** A common branch index ties each surface code to its centerline and its place in the tree. The decoder evaluates local fields along those branches and blends them into one continuous surface.

![Four reconstruction accuracy curves plotted against the number of scalars stored per instance](docs/figures/accuracy.png)

**Figure 3.** Reconstruction accuracy on 1,349 test structures. The horizontal axis counts the scalars stored for each instance and excludes shared model weights. B4 is the generation setting. B16 was selected on validation for reconstruction. [Full reconstruction results](paper_results/reconstruction_test.csv)

<details>
<summary>Figure 4 · Where do the reconstruction methods disagree with the reference?</summary>

![Reference and method reconstructions with color-coded errors for one validation case per anatomy](docs/figures/reconstruction.png)

One selected validation case per anatomy. Red marks extra surface regions and blue marks missed regions. Each method uses its setting selected by validation Dice.

</details>

<details>
<summary>Figure 5 · Which properties can be varied while keeping the rest of the tree fixed?</summary>

![Hierarchical controls, paired local views and target-versus-attained attribute plots](docs/figures/control.png)

Fixing geometry isolates surface variation. Fixing topology allows geometry and surface to vary together. The attribute panels show code-space responses, and the [attribute results](paper_results/attribute_control.csv) score the rendered masks.

</details>

<details>
<summary>Figure 6 · How well are missing branches recovered at known cut interfaces?</summary>

![Test subtree completions and matching close-ups of the missing regions](docs/figures/completion.png)

Gray identifies observed neighborhoods. Orange shows the removed branches in the reference or the branches added by a method. The [completion results](paper_results/subtree_completion_test.csv) report missing-centerline recovery and overlap in the observed region.

</details>

<details>
<summary>Supplementary figure · Anatomy-class-conditioned generation</summary>

![Real references, independent generated trees and morphology distributions](docs/figures/generation.png)

The real trees are unpaired references. The distributions compare branch count, total centerline length and median branch radius in real and generated trees. [Generation results](paper_results/class_conditioned_generation.csv)

</details>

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

Clinical images, per-patient masks, subject splits, third-party implementations and trained paper weights are outside this release. Dataset access and checkpoint distribution terms require separate author approval. The original HiBranch software is licensed under [Apache-2.0](LICENSE). The paper, its figures and its supplementary material are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The synthetic example and parameter documentation are sufficient for exercising the included reconstruction path; reproducing the full tables also requires the authorized data, model states and study evaluation pipeline.
