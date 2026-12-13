# DeepSDF, OccNet and DGCI on a local cohort

Run the commands from `research/` in a fresh checkout for each cohort. Follow the [input preparation guide](surface_workflow.md) and [Test protocol](test_reconstruction.md). Bind the native bank and the split locally. Set `ARBOR_BANK` to the absolute native bank path, and `HIBRANCH_TEST_BANK` to the bank containing Test supervision. Keep the split identical for preparation, training, validation and the Test freeze.

## DeepSDF and OccNet

Prepare the [upstream dependencies](baseline_workflows.md) with `python prepare_upstream.py DeepSDF occupancy_networks`. Compile the DeepSDF mesh preprocessor and OccNet extensions in the corresponding upstream environments. For the official adapters, the default source root is `research/third_party`. If you maintain a separate checkout, point standalone decoders to its parent with `HIBRANCH_OFFICIAL_ROOT` and pass that same parent as `--official-root` to the Test adapter.

Use `off_lists.py` with a tag and a positive `--onet-val-even-in-train N` no larger than the training set for the upstream training loop. Use `preprocess.sh TAG` as described in [baseline workflows](baseline_workflows.md). The upstream training loop's internal sample stays in Train. Use the actual validation set for model selection.

Pass the validation-selected training directory directly to the Test adapter. No separate resume pack is required.

| Method | Arguments to `scripts/e1_test_latent_20261112.py` | Expected local inputs |
|---|---|---|
| Official DeepSDF | `--method deepsdf_official --experiment-dir DIR` | The upstream experiment containing `specs.json` and `ModelParameters/latest.pth`. For completion, set `HIBRANCH_DEEPSDF_EXP` to this directory. |
| Official OccNet | `--method occnet_official --experiment-dir DIR` | The `--out` directory from `train_occnet.py` containing `model.pt`. |
| Custom DeepSDF or OccNet | `--method deepsdf_custom --tier z256 --validation-arm DIR` or `--method occnet_custom --tier z256 --validation-arm DIR` | The `fit --uids val --arm-dir DIR` output with consistent `fit_config_*.json` files. The tier must match the code dimension. Keep the selected checkpoint at the path recorded by the validation run. |

For example, after validation, freeze the OccNet inputs in Bash. Use a separate output directory for each freeze. Set `MODEL_DIR` to the trained model directory first.

```bash
mkdir -p outputs/freezes
adapter=scripts/e1_test_latent_20261112.py
args=(--method occnet_official --experiment-dir "$MODEL_DIR" --output-root outputs/test_occnet)
python "$adapter" "${args[@]}" --dependencies > outputs/freezes/occnet-files.json
mapfile -t deps < <(python -c 'import json; print(*json.load(open("outputs/freezes/occnet-files.json")), sep="\n")')
python scripts/freeze_reconstruction.py --out outputs/freezes/occnet.json --arm occnet_official "${deps[@]}"
python "$adapter" "${args[@]}" --freeze outputs/freezes/occnet.json --uids-file test_ids.txt
```

For OccNet generation, use `onu_lists.py --split outputs/repr/g1/split.json --out lists` in the [OccNet adapter directory](../research/experiments/baselines/occnet_uncond/). The script checks training membership, excludes reference and Test IDs, and skips empty anatomies. Add `--paper-cohort` to require seven anatomies and 3,561 training records. Point `onu_layout.py --lists lists --work "$OFF_WORK/unconditional" --repo third_party/occupancy_networks` to the same absolute `OFF_WORK` as preprocessing. Use only anatomies in the generated manifest. Upstream training still requires enough cases for the configured minibatch.

## DGCI

Prepare the pinned model with `python prepare_upstream.py dgci`. Install its dependencies. Prepare far and box samples before running the DGCI conversion. The following example trains the airway model at dimension 128. Repeat the training and fitting commands for every anatomy present in your cohort.

```bash
dg=experiments/dgci
python experiments/mixed/build_far.py
python experiments/baselines/deepsdf_global.py prep --workers 4
python "$dg/scripts/prep_mix_dgci.py" --split Train
python "$dg/scripts/prep_mix_dgci.py" --split Val
python "$dg/scripts/link_anat_split.py" --bank "$ARBOR_BANK"
python "$dg/scripts/gen_anat_configs.py" --dims 128
python "$dg/patched/train.py" --config data/dgci_mix/configs/configs_anat_airway128.yml
python "$dg/scripts/fit_anat_orchestrator.py" --anatomy airway --dim 128
```

The linker checks both training files for each case. Its optional `--paper-cohort` flag requires the original per-anatomy counts. The generator writes local configurations under `data/dgci_mix/configs` and preserves the study templates. Validation and Test use the checkpoint embedding shape and the same 5,000-step latent fit. Add `--dry-run` to the fitting command to inspect the inputs without fitting. Once every validation anatomy has been fitted, run `python experiments/baselines/closeout/dgci_hv0.py --dims 128` and repeat with `--manifest-only` to check coverage.

The Test adapter expects all seven trained checkpoints by default. For a smaller cohort, export `HIBRANCH_DGCI_ANATOMIES=airway,coronary` or the relevant comma-separated names before both freezing and evaluation. Run `python scripts/e1_test_legacy_20261112.py --method dgci --tier 128 --describe` and freeze every listed path. Use the [capacity adapter](test_reconstruction.md) for the additional tiers. A case outside the selected anatomies cannot use an unfrozen checkpoint.
