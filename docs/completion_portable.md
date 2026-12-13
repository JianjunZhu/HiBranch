# Reproducing subtree completion

Run commands from `research/` on Linux. Use the [surface workflow](surface_workflow.md) to prepare your manifest, subject splits, native bank and fitted models. Keep `HIBRANCH_MANIFEST` and `HIBRANCH_SPLITS` set. The scripts consume local input masks and trained checkpoints. Neither is distributed here.

## Prepare both branch orders

The cut planner and the IF-Net and PoinTr training pairs use original branch indices. The corrected encoder, generator and nearest-neighbor retrieval use the corrected view. Keep these banks separate. The example assumes the two bank directories from the surface workflow are under `work/`. The linker accepts existing paths if they point to the same inputs.

```bash
python scripts/link_inputs.py --splits "$HIBRANCH_SPLITS" --native work/mixed_bank_v1 --corrected work/mixed_bank_v1_fix
R=experiments/repfix
T="$R/rf_test.py"
P=experiments/repr
export R12N_VARIANT=r12ns
python "$T" e3 native --workers 4
```

The [native builder](../research/experiments/repfix/rf_test.py) reads only Train and Val. It extracts parent indices and median branch scales from native `.rep_os2s2.npz` files into `outputs/gen4/bank_R12s_B4/{Train,Val}`. It validates existing records without overwriting learned codes. These two fields suffice for cut planning and training pairs. For retrieval, build the **full corrected** B4 banks with the [generation workflow](generative_workflows.md) and use `rf_e3.py nn`. Its training pool needs the additional geometry and surface codes. Check the corrected view manifest for missing replacements.

## Fit and validate

After fitting the generation models, fit the interface classifier on the training pool. It requires enough trees and leaf-count classes per anatomy to fit the groupwise classifier. The commands below prepare validation cuts and encode them. The sidecar builder verifies the observed and missing masks against the original plan and recomputes the interface indices in corrected order.

```bash
python "$R/rf_e3.py" topo_fix fit
python "$P/e3_cut.py" plan --split val
python "$P/e3_cut.py" build --split val
python "$R/rf_e3_side.py" --split val
find outputs/repfix/e3/cut/val/cases -name '*.npz' -printf '%f\n' | sed 's/\.npz$//' | sort > work/val-cuts.txt
python "$R/rf_e3_encode.py" --gpu 0 --list work/val-cuts.txt --split val
```

Check the cut and encoding logs for errors, then run the validation commands in the generation workflow starting at `complete bank`. The reference skeleton cache is generated on demand. The geometry sampler reads [sampling.json](../research/configs/generation/sampling.json).

## Frozen evaluation

Before reading Test, freeze all fitted models, normalization files, protocol inputs and baseline checkpoints using [freeze_generation.py](../research/scripts/freeze_generation.py). Pass the actual files as positional arguments after `completion-test`. The driver checks the recorded hashes on every Test call.

```bash
python "$T" e3 gate
python "$T" e3 parsb
python "$T" e3 bankf
python "$T" e3 mod "$P/e3_cut.py" plan --split test
python "$T" e3 mod "$P/e3_cut.py" build --split test
python "$T" e3 mod "$R/rf_e3_side.py" --split test
find outputs/repfix/e3/cut/test/cases -name '*.npz' -printf '%f\n' | sed 's/\.npz$//' | sort > work/test-cuts.txt
python "$R/rf_e3_encode.py" --gpu 0 --list work/test-cuts.txt --split test
python "$T" e3 rf_e3 complete bank --split test
python "$T" e3 rf_e3 complete topo --split test --topo-variant tf --K 4
python "$T" e3 rf_e3 nn --split test
for arm in ours nn oracle; do
  python "$T" e3 rf_e3 complete geo --gpu 0 --split test --arm "$arm" --topo-variant tf --K 4
done
```

The oracle uses the missing topology as a diagnostic. HiBranch and NN receive the observed structure and known cut interfaces. NN uses one candidate. Generate the external masks with the [baseline adapters](baseline_workflows.md). For scripts that expose only development splits, use `python "$T" e3 mod path/to/script.py` followed by the original arguments with `--split test`. The expected files are `outputs/e3/runs/test/<arm>/masks/<cid>_k0.npz` with packed `bits` and `shape`.

DGCI uses the active Python interpreter for fitting. Set `HIBRANCH_DGCI_PYTHON` to an absolute interpreter path if needed. Install PyYAML and match each anatomy's `num_instances` in the 128-dimensional YAML configuration to its trained embedding table. DGCI reads local configurations in `data/dgci_mix/configs/` first and falls back to the study templates. The study used the first 210 cut IDs in the seeded, stratified DGCI order.

```bash
export CUDA_VISIBLE_DEVICES=0
python "$T" e3 mod "$P/e3_ad_dgci.py" order --split test
python "$T" e3 mod "$P/e3_ad_dgci.py" run --split test --limit 210
python "$T" e3 rf_e3 cl_all run --split test
python "$T" e3 cl_ext --tag ifnet --arms ifnet
python "$T" e3 cl_ext --tag ptr --arms pointr,adapointr
python "$T" e3 cl_ext --tag ad --arms deepsdf,dgci
python "$T" e3 table --matched 210
```

## Interpret coverage

The [table builder](../research/experiments/repfix/completion_table.py) writes `outputs/repfix/e3/table/test/{coverage.json,subtree_completion_test.csv}`. The full cohort includes all feasible cuts in the plan. The matched cohort applies the same DGCI IDs to every method. For an independent cohort change both `--limit` and `--matched` to the same positive count covering all three severity tiers.

The raw external scorer reports DGCI coverage against the full roster. Partial DGCI coverage is expected there. The table requires every candidate within each method's intended cohort. If files arrive late, rerun the affected scorer, then rebuild the table. Missing candidates block a new table. Use fresh output directories when changing models or data.

Scores are averaged over candidates within input, then over inputs within tier, then equally over the three tiers. Missing-region F1 uses a 2 mm tolerance and excludes cases with no target centerline. Observed Dice excludes the missing mask dilated twice with a 26-neighborhood. The coverage report records the number of finite F1 inputs per method.
