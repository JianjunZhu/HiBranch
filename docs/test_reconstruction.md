# Held-out reconstruction

Run these commands from `research/`. Supply a split manifest at `configs/experiments/splits_v2.json` with a `datasets` object. Each dataset entry has lists named `Train`, `Val` and `Test`. The case bank uses filenames of the form `<dataset>__<case>.npz`, with slashes in case keys replaced by tildes. Keep paired targets or modalities from the same subject in the same partition. The [surface workflow](surface_workflow.md) describes how to prepare the bank.

The study selected settings on validation and froze the inputs before evaluating on test. The [published CSV](../paper_results/reconstruction_test.csv) identifies the 44 configurations. For a new evaluation, write a new freeze manifest using the installed scripts, your split, your fitted models and their validation-selected settings. The freeze records SHA-256 hashes of the supplied files. Keep the case roster, manifests and checkpoints locally.

| Test path | Methods | How to inspect or run |
| --- | --- | --- |
| [Per-case and geometric adapters](../research/scripts/e1_test_legacy_20261112.py) | COIN, TrIND, per-case INR, centerline + radius, DGCI | Use `--method METHOD --describe` to list required files. |
| [Latent reconstruction](../research/scripts/e1_test_latent_20261112.py) | Official and custom DeepSDF / OccNet | With the selected trained checkpoint in place, `--method METHOD --tier TIER --dependencies` prints the files to freeze. Use `--native-bank` and `--supervised-bank` to specify your volumes and supervision. |
| [Sparse reconstruction](../research/scripts/e1_test_sparse_20261112.py) and [capacity settings](../research/scripts/e1_test_capacity_sparse_20261114.py) | VAEsselSparse, VesselTok | The capacity adapter's `--arm ARM --describe` lists the recipe. Set `HIBRANCH_VESSELTOK_RUNS` to the directory of trained VesselTok runs. |
| [Additional capacity settings](../research/scripts/e1_test_legacy_capacity_20261114.py) | TrIND, DGCI | Use `--method METHOD --tier TIER --describe`. Record the same method and tier when generating the freeze manifest. |
| [Volumetric autoencoder](../research/scripts/score_medvae_test.py) | MedVAE | Run `enc`, then `dec` on the same roster and posterior settings. Both accept the upstream adapter's model and window options. |

For example, evaluate the explicit centerline-and-radius reference after preparing the bank and per-branch representations. The following commands freeze the required files and run a local list of test cases stored one per line as `<dataset>__<case>`.

```bash
mkdir -p outputs/freezes
python scripts/e1_test_legacy_20261112.py --describe --method explicit
python scripts/freeze_reconstruction.py --out outputs/freezes/explicit.json --arm b5_explicit_nokc \
  scripts/e1_test_legacy_20261112.py experiments/mixed/common.py experiments/mixed/build_bank.py \
  experiments/baselines/cap_masks.py experiments/mixed/evaluate.py experiments/data_prep/probe_datasets.py
python scripts/e1_test_legacy_20261112.py --method explicit \
  --freeze outputs/freezes/explicit.json --uids-file test_ids.txt
python experiments/baselines/eval_masks.py \
  --arm-dir outputs/e1_test_resume_20261112/arms/b5_explicit_nokc --no-inner-kc
```

For the official DeepSDF adapter, build the pinned upstream C++ mesh preprocessor with its documented dependencies. On an EGL system the study adapter also uses a small device-selection shim. After preparing DeepSDF, build it with `cc -shared -fPIC third_party/shim/egl_device_shim.c -o third_party/shim/egl_device_shim.so -lEGL -ldl`. The other upstream environments and model-specific preprocessing are described in the [baseline workflows](baseline_workflows.md).

### Cohort preparation

The [mask curation script](../research/experiments/data_prep/curate_v1.py) applies the study’s foreground and connected-component rules. The [split script](../research/experiments/data_prep/make_splits.py) reads the curated inventory, the locally supplied source-specific holdout reservations and the provider splits. It groups paired anatomy targets and imaging modalities before assigning train, validation and test. For the corresponding sources, set `CROSSAIR_SPLIT_CSV` and `LUNG3D_SPLIT_CSV` to the locally authorized metadata. The [cohort table](../paper_results/dataset_counts.csv) gives the published counts. A newly assembled inventory may yield different cases.
