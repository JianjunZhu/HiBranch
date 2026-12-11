# Branch-content diffusion

Once the branching topology is supplied, the denoiser samples continuous content at the branch positions. Position zero is a virtual root. Each B4 branch has 17 content slots: 12 geometric offsets, one log scale, and four surface-code coefficients. Three offsets that encode the root displacement are masked out on child branches. Parent indices, child counts, anatomy and source indices enter the network separately. A feature computed from the estimated cubic curves conditions the next denoising step.

Run the standalone exercise from the installed package's source checkout:

    python -m examples.sample_content

The example builds a three-branch tree, runs DDIM on the CPU, and checks that the output is finite, padded slots are zero and a known root log scale survives denoising exactly. It prints a tensor-level result. It uses synthetic normalization and random network initialization; this exercise does not generate a paper figure. Readers with an authorized tensor-only EMA state dictionary can also supply its architecture using the example's optional arguments. The demonstration's synthetic normalization still applies.

The frozen content network in the paper uses the TA03′ EMA at training step 10,000. For an implementation check, the portable network strictly loaded its state dictionary and ran 50 DDIM steps on a synthetic tree with an identical initial noise tensor and an identical pinned root value. The standardized output tensor matched the original CPU implementation exactly. This verifies the extracted sampling kernel on that input. Reproducing the generation cohorts also needs training-set normalization, a topology and pose draw, the surface decoder and the task-specific sampling and selection rules.

## Implementation origins

The portable module preserves the inference math and state-dictionary names from these source components. It omits cluster launchers, file discovery and training-bank loaders.

| Research source | Components |
| --- | --- |
| g1_model.py, g1_common.py | Token embeddings, attention blocks, tree traversal and positional features |
| tree_codec_net2.py, geo_bitstream.py, g12_common.py | Topological addresses |
| g12_geo.py, g4_diff.py, g5_diff.py | Topology encoder, content denoiser, conditioning and DDIM updates |
| g13_diff.py | Cosine diffusion schedule and sampling time indices |
| g5_torch.py | Cubic geometry, structural features and geometric self-conditioning |
