# Preparing TrIND, VesselTok and VesselGPT on a new cohort

Run the commands in `research/` with the relevant upstream dependencies installed. Set `ARBOR_BANK` to your native case bank and `HIBRANCH_SPLITS` to the split JSON described in the [baseline guide](baseline_workflows.md). Use a separate working tree for each cohort to keep derived files apart. No trained model is included.

For generation, first build the [grouped split](generative_workflows.md). All three adapters use `outputs/repr/g1/split.json`. The training IDs exclude the selection cases and their subject groups. Use only anatomies represented in your training data.

## TrIND

```bash
python prepare_upstream.py trind
T=experiments/baselines/trind
R=outputs/gen6/ext/trind
python "$T/train_lists.py"
python "$T/trind_fit.py" --tiers L5D128 --uids "@$R/train_airway.txt" \
    --arm-template "$R/stage1/{tier}"
python "$T/trind_stage2.py" train --anat airway --stage1 "$R/stage1/L5D128" \
    --run "$R/stage2/airway"
python "$T/trind_gen.py" --anat airway --run "$R/stage2/airway" --out "$R/samples"
```

The list exporter and stage two read the same split directly. For a saved training manifest with a `train` mapping, pass the same `--split PATH` to both. Keep one UID per line, including spaces. Stage two requires a matching stage-one weight file for each UID. Record failed fits explicitly in `--exclude-file`. If the stage-one directory moves, pass its new path with `--stage1` when sampling. Run the upstream preparation command again for older checkouts. It defers the optional FID metric so the training and sampling adapters can start without downloading Inception weights.

## VesselTok

```bash
python prepare_upstream.py vessel_tok
V=experiments/baselines/vesseltok
export VT_DATA="$PWD/data/vesseltok_mix"
python "$V/vt_prep.py" lists
python "$V/vt_prep.py" lists_paper
python "$V/vt_prep.py" vtp
python "$V/vt_train.py" --target paper --arm main_paper --gpu 0
python "$V/vt_recon.py" --arm main_paper --tier l4 --paper
```

The `paper` target uses the upstream pseudo-radius supervision. For the real-mask variant, prepare `cache` and `gt` with `vt_prep.py`, then use `--target real --band b05` with a separate arm. Before using `vt_train.py --mini N`, run `python "$V/vt_prep.py" anchors` to count native anchors.

Train and Val must be nonempty and disjoint. The selection lists contain up to 32 cases from the relevant pool. The historical `val704.txt` filename denotes the full validation split at any size. To check the study counts, append `--paper-counts` to `lists` and `lists_paper` (4,505/704), or to EDM training (3,561/704). These checks verify counts only.

For EDM, set `VT_AE_SHA256` to the digest of your selected autoencoder. Check the path against the checkpoint printed at training time.

```bash
AE="$VT_DATA/runs/main_paper/ckpt/occupancy/kl_d256_m512_l4_vessel_tok/mixbank/no_aug/best_model.pth"
export VT_AE_SHA256="$(sha256sum "$AE" | cut -d' ' -f1)"
python "$V/vt_edm.py" train --gpu 0
```

## VesselGPT

```bash
python prepare_upstream.py vesselgpt
python experiments/repr/train_limits.py
G=experiments/baselines/vesselgpt
R=outputs/gen6/ext/vesselgpt
python "$G/vg_prep.py" --anat coronary
python "$G/train_pipeline.py" --gpu 0 --list "$R/prep/train_coronary.txt" \
    --run "$R/runs/coronary" --vq-epochs 47 --gpt-epochs 496
python "$G/vg_gen.py" --gpu 0 --anat coronary --run "$R/runs/coronary" \
    --e1 47 --e2 496 --out "$R/samples"
```

Preparation records component outcomes in `samples.jsonl` and writes one list per anatomy. Lists contain the original array and rotations for successful components in this run, with paths relative to `research/`. Check the outcome counts before training. The [baseline guide](baseline_workflows.md) covers the aortic budget and coronary component assembly. Regenerate the Train limits whenever the case bank or split changes.
