# Topology sampling, subtree completion and attribute control

Run the self-contained CPU example from the package root with `python -m examples.condition_tree`. It uses generated inputs and an untrained network. It checks the posterior against teacher-forced event scores, grafts sampled branches at a specified interface, and changes a geometric target in a small token tensor. These examples exercise the algorithms; the numerical outputs are not evaluations of anatomical quality.

## Class-conditioned topology

`hibranch.topology.PriorV3` contains the learned event model. Class and source indices enter its feature vector. `sample_all3` draws a leaf budget from the source distribution, then samples unary continuation, branch degree and leaf-budget allocation in breadth-first order. It accepts jobs with keys `an`, `ai`, `di` and `i` (anatomy key, anatomy index in `ANATOMIES`, dataset index, sample number). Each returned tree stores the per-node child counts and parent positions, including a virtual root at position zero. A caller supplies a compatible model, branch-count caps and source-specific log probabilities. The example constructs synthetic values.

## Known-interface subtree completion

Pass the observed breadth-first child counts, cut-leaf positions, anatomy and dataset to `complete`. Only the cut location is observed. The sampler infers a posterior over leaf budgets and generates missing child branches conditioned on the observed topology. Three conditional sweeps are the paper setting. The `obs_pos` return value maps the observed positions into the augmented tree. Use this map to copy and pin observed geometry/surface tokens in a conditional denoiser. Grafting is available separately as `conditioning.merge`, and `conditioning.remap_junc` updates junction indices. A reference-derived missing subtree is not an input to this sampler.

In the reported run the posterior also receives a likelihood from a fitted stub classifier. `conditioning.interface_features` measures the six input features on observed branches. `stub_log_likelihood` converts the classifier's predicted bin probabilities and training prior into log weights for each candidate leaf count. Pass per-stub callables that return these weights using the `logw` argument of `complete`. Fitted coefficients and cohort statistics are not distributed here. The standalone example exercises the topology prior without the fitted classifier. To replicate the full protocol requires the fitted models, surface decoder, matching normalizations, and the assessment of four independently generated candidates per input.

## Code-space attribute control

`attributes.attrs_geom` measures size, root radius, centerline length, tortuosity and main bifurcation angle on decoded cubic geometry. Length and size use 16 samples per branch. A missing bifurcation yields an undefined angle. `attributes.attribute_step` receives an estimate of clean standardized tokens, a valid/update mask, an attribute target and its training standard deviation, and a differentiable decoder exposing cubic control points and scales. The update uses a damped least-squares step in the first 13 geometric/scale slots; it leaves the surface code untouched. Apply clean/noisy pinning for known entries in the denoiser as described in the paper. The attribute step changes a code-space objective. Evaluation on the final volumetric mask and post-render candidate selection are separate stages.

The standalone modules use the algorithmic functions listed in `SOURCE_MAP_conditioning.json`. They avoid experiment-specific absolute paths, file loading at import time and command-line changes to the caller's GPU environment.

## Verification of the portable extraction

On synthetic inputs, four class-conditioned topology draws (with a fixed leaf budget) and four three-sweep completion draws were compared to the archived implementations using the same internal trained topology checkpoint and random seeds. Child counts, observed-branch mappings and completion sampling traces matched. The five geometric attributes on two synthetic cubic trees and one joint guidance update were also compared against the source implementation in float64. The largest absolute difference in the updated token tensor was 4.5 × 10⁻¹⁶ or less. These are implementation checks; no clinical cases or checkpoint files are included in the example.
