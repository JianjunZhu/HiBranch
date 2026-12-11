# Paper training and evaluation code

Run the study scripts from this directory. Install the portable package from the repository root with `python -m pip install .`. The study adds imaging, training and baseline-specific dependencies; choose the environment for the workflow you are running.

1. [Surface reconstruction](../docs/surface_workflow.md) describes how to build the case bank from masks, train the branch encoder and decoder, refine surface codes and render a volume.
2. [Generation, control and completion](../docs/generative_workflows.md) covers topology and geometry/surface modeling, sampling, conditional inputs and evaluation.
3. [Baseline workflows](../docs/baseline_workflows.md) identify the implementation and entry points used for each comparison.
4. [Held-out reconstruction](../docs/test_reconstruction.md) explains how to freeze a local evaluation recipe and score the resulting masks.

### Third-party source

Choose the upstream dependencies required for your experiment. For example, from this directory:

```bash
python prepare_upstream.py coin trind
```

The [manifest](upstream.json) records the commit used for each project. The command fetches those revisions under `third_party/` and applies the relevant [compatibility edits](upstream_changes/). For DGCI it also builds the study’s local overlay from your upstream checkout. Build compiled operators and install method-specific dependencies following the upstream instructions. PoinTr, MinkowskiEngine and the official DeepSDF preprocessor in particular require compiled components. The optional entropy coding routines use `constriction==0.5.0`. Install methods with conflicting PyTorch/CUDA requirements in separate environments.

The Apache-2.0 license covers the original HiBranch code. Upstream checkouts retain their original licenses; license texts and notices for adapted material accompany the [baseline sources](experiments/baselines/licenses/) and [patches](upstream_changes/). VesselTok has non-commercial terms. Model checkpoints will be linked from the [main README](../README.md#model-code-and-weights) as they are released. Acquire the clinical datasets from their [original providers](../README.md#data-used-in-the-paper).
