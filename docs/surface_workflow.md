# Training and evaluating the surface representation

The research entry points here cover mask preprocessing, readout pretraining, joint training of the encoder and decoder, and per-instance inference with code refinement. Commands run from [research/](../research/) after installing HiBranch. The main paper uses B4 for generation and reports B2/B4/B8/B16 for reconstruction. See the [four training configurations](../configs/surface.json).

## Inputs and environment

Use Python 3.10, NumPy, SciPy, scikit-image, PyTorch, SimpleITK, nibabel, connected-components-3d, kimimaro and constriction. The bank builder uses the native voxel spacing. CUDA is used by the full refinement path. Use a writable results directory and allocate a new output location for each experiment.

Provide two JSON files for datasets you are authorized to process. Set `HIBRANCH_MANIFEST` to a JSON array of records. For example, a mask from an independently prepared ATM22 case can be described as `{"ds":"ATM22","case":"demo","subject":"subject_a","reader":"sitk","rule":"bin","path":"data/masks/demo.nii.gz"}`. The case and subject names here are illustrative. The [reader](../research/experiments/data_prep/probe_datasets.py) supports binary masks, label selection (`eq:N`) and inclusive integer ranges (`range:N-M`). HiPaS NPZ readers require per-case xyz spacings in `configs/experiments/data_probe_2026-09-24/hipas_spacing_xyz.json`. Set `HIBRANCH_SPLITS` to an object such as `{"datasets":{"ATM22":{"Train":["demo"],"Val":[],"Test":[]}}}`. For a training run supply nonempty independent training and validation partitions, with paired observations grouped by subject. The recognized source names are in [build_bank.py](../research/experiments/mixed/build_bank.py). Only locally prepared input manifests contain case identifiers.

## Prepare the native representation bank

```bash
export HIBRANCH_MANIFEST="$PWD/data/manifest.json"
export HIBRANCH_SPLITS="$PWD/data/splits.json"
export ARBOR_BANK="$PWD/work/mixed_bank_v1"
export R12N_VARIANT=r12ns
M=experiments/mixed
S=$M/surf_enc
N=$M/norad

python "$M/build_bank.py"
python "$M/reencode_rep.py" --version os2
python "$M/reencode_rep.py" --version os2s --choice configs/surface_split.json
python "$M/reencode_rep.py" --version os2s2 --choice configs/surface_split.json configs/surface_split_airway.json
python "$N/r12n_step0.py"
```

The bank stores the cropped reference, spacing, branch tree and supervision for each case. The sidecars apply the paper’s curve-fitting rules without replacing the initial bank. Geometry normalization uses training cases only. Bank-building jobs log exceptions per record. Check for `FAILED_*` files or error records before training.

## Pretrain the readout and train each code width

The research pipeline uses two geometry models to construct the training targets. The mixed codec supplies the structural header and the centerline-only model supplies the geometry for readout pretraining. Fit these on your authorized training data, or provide compatible local checkpoints.

```bash
G=outputs/mixed/geo
MC=outputs/mixed/codec_os2s2/codec_l1e-3
NR=outputs/mixed/norad
TRAIN=outputs/mixed/surf_bfinal/train
CACHE=work/surface_cache

python "$M/mixed_codec.py" --out "$MC" --rep os2s2 --rate-lambda 1e-3 --steps 300000 --eval-every 10000 --device cuda:0
python "$M/geo_bitstream.py" anatg --codec "$MC/ckpt_300000.pt" --out "$G/anatomy_gain.json" --device cuda:0
python "$M/geo_bitstream.py" stats --codec "$MC/ckpt_300000.pt" --split Train --anat-g "$G/anatomy_gain.json" --out "$G/train_stats.pkl" --device cuda:0
python "$M/geo_bitstream.py" select --stats "$G/train_stats.pkl" --out "$G/geo_cfg.json"
python "$N/nr_codec.py" --out "$NR/codec24" --groups 6 --group-dim 4 --device cuda:0
python "$N/nr_cache.py" --nr-codec "$NR/codec24/ckpt_300000.pt" --cache work/readout_cache
python "$N/nr_readout.py" --cache work/readout_cache --out "$NR/readout" --device cuda:0

SH="$NR/readout/shape_150000.pt"
python "$S/r12_cache.py" --nr-shape "$SH" --out "$CACHE" --split Train
for k in 2 4 8 16; do
  python "$S/sb_train.py" --arm "R12s_B$k" --cache "$CACHE" --shape "$SH" \
    --out "$TRAIN/R12s_B$k" --steps 150000
done
```

Readout pretraining optimizes shared weights and training-instance coefficients. In the next stage, each code width has its own encoder, expansion network and jointly fine-tuned readout. The [training loop](../research/experiments/mixed/surf_enc/sb_train.py) writes `final.pt`, `shape_joint.pt` and a resumable `last.pt`. The public surface cache omits entropy-context sidecars unused by these four continuous-code models.

## Reconstruct and evaluate

For the corrected evaluation view, rebuild the branch ordering for your evaluation records and then construct the view. Use separate source and destination directories. The commands below illustrate validation. Test records also need the surface observation targets, because the evaluation encodes each input mask before decoding it.

```bash
python "$M/rebuild_anchor_fix.py" --split Train
python "$M/rebuild_anchor_fix.py" --split Val
python "$M/rebuild_anchor_fix.py" --split Test
python "$M/make_bank_view_fix.py" --src "$ARBOR_BANK" --out work/mixed_bank_v1_fix
python scripts/link_inputs.py --splits "$HIBRANCH_SPLITS" --native "$ARBOR_BANK" --corrected work/mixed_bank_v1_fix
export ARBOR_BANK="$PWD/work/mixed_bank_v1_fix"

python "$S/r12_encode.py" --sb-ckpts "$TRAIN" --sb-arms R12s_B2,R12s_B4,R12s_B8,R12s_B16 \
  --arm-root work/val/arms --sb-skip-R --sb-skip-S --arms shape_codec --q 0 \
  --shape "$SH" --codec "$MC/ckpt_300000.pt" --geo-cfg "$G/geo_cfg.json" \
  --fit-steps 1500 --sched cos --dense-band 400000 --dense-far 200000 --mine 2 \
  --support-cache --workers 2 --batch 4 --deg-cap --deg-code 3 \
  --split Val --out work/val/rows.jsonl --device cuda:0
for k in 2 4 8 16; do
  python experiments/baselines/eval_masks.py --arm-dir "work/val/arms/sbneck_R12s_B${k}_c_nq" --no-inner-kc
done
```

Check `view_manifest.json` for any uncorrected records before encoding. The [input linker](../research/scripts/link_inputs.py) makes the local banks and split accessible under the relative paths used by the baseline and freeze scripts. It rejects duplicate case keys and refuses to replace a different cohort. Keep the linked inputs in place. Use a fresh checkout if you change cohorts.

The `b_nq` directories contain the encoder predictions. The `c_nq` directories contain the reconstructions after two rounds of 275 Adam steps optimizing only the instance code. The reported B2/B4/B8/B16 reconstructions use the latter. Batched fitting splits groups on out-of-memory errors. Inspect the JSONL for individual failures and verify cohort coverage.

To evaluate Test, first run [rf_test_supervision.py](../research/experiments/repfix/rf_test_supervision.py), then rerun it with `--link`. It creates a separate bank view and preserves the source masks. Set `HIBRANCH_FIXED_BANK` and `HIBRANCH_TEST_BANK` before both commands to override the default input and output locations. Set `ARBOR_BANK` to that output. Run the inference command with `--split Test` and fresh Test output paths. Before accessing Test, freeze the selected checkpoints and configuration files. The Test entry point reads the path in `ARBOR_TEST_FREEZE` to a local JSON object with a `sha256` map from each frozen file path to its SHA-256 digest. The four primary metrics are DSC, clDice, detected tree length and detected branches. See the [scoring conventions](reconstruction_metrics.md).

For release verification, a synthetic Y-shaped mask passed the native bank builder, all three curve-fitting stages and the corrected-order builder. The B4 training entry point completed three CPU minibatch updates and wrote both checkpoint files. A single held-out coronary case was then encoded, refined on GPU and scored using locally available paper checkpoints. Its four scores matched the archived corrected-validation row at the stored precision (89.63% DSC, 0.9983 clDice, 99.87% tree-length detection and 100% branch detection). The refined mask differed from that archive at 812 of 17,100,720 voxels. In a separate comparison on the same case, the released and original implementations used identical checkpoints, seed, batch size and deterministic CUDA settings. Their masks matched voxel for voxel both before and after the 550 refinement steps. This check covers one case; it does not establish full-cohort or bitwise reproduction. Trained paper checkpoints are planned for staged release.
