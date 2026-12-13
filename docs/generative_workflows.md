# Training and sampling anatomical trees

Run the commands below from [research/](../research) after installing HiBranch and preparing your authorized cohort as described in the [surface workflow](surface_workflow.md). The research scripts use PyTorch, NumPy, SciPy and scikit-learn. Volumetric measurements additionally use scikit-image, trimesh, connected-components-3d and kimimaro. Training and rendering large trees require adequate GPU memory. For a CPU example with synthetic inputs, see the [content sampling example](../examples/sample_content.py).

## Inputs and model training

The structure bank supplies tree topology, attached cubic curves, branch scales, mask spacing and root pose. Its paired modalities and targets share subject-level partitions. In the commands below, `ARBOR_BANK` names the corrected structure-bank view. Surface codes are the per-case **B4** encodings from the trained surface model, organized by split under `sbneck_R12s_B4_c_nq/rep/<uid>.npz`. Access to the raw data and the local roster determines which example IDs can be processed.

```bash
export ARBOR_BANK="$PWD/data/mixed_bank_v1_fix"
export R12N_VARIANT=r12ns
export CUDA_VISIBLE_DEVICES=0
N=outputs/repfix/gen
R=experiments/repfix
mkdir -p outputs/repr/g0 "$N"
python experiments/repr/train_limits.py
python experiments/repr/gen_eval.py subsets
python experiments/repr/g1_symbols.py split
python experiments/repr/gen_eval.py blocks
# Use the same TRAIN, SH, MC, G and S as in the surface workflow.
# Val was encoded there. Produce the corresponding Train codes with the same model.
python "$S/r12_encode.py" --sb-ckpts "$TRAIN" --sb-arms R12s_B4 \
  --arm-root "$N/bank_arms_B4" --sb-skip-R --sb-skip-S --arms shape_codec --q 0 \
  --shape "$SH" --codec "$MC/ckpt_300000.pt" --geo-cfg "$G/geo_cfg.json" \
  --fit-steps 1500 --sched cos --dense-band 400000 --dense-far 200000 --mine 2 \
  --support-cache --workers 2 --batch 4 --deg-cap --deg-code 3 \
  --split Train --out "$N/train_rows.jsonl" --device cuda:0
python "$R/g4_bank_nog1.py" --arm R12s_B4 --split Train --code-root "$N/bank_arms_B4" --out "$N" --stats
python "$R/g4_bank_nog1.py" --arm R12s_B4 --split Val --code-root work/val/arms --out "$N"
python "$R/rf_cap.py"
python experiments/repr/g5_pose_bank.py --out "$N/pose"
python experiments/repr/g5_pose_model.py fit
python "$R/rf_topo.py" v3 fit
python "$R/rf_diff.py" train --gpu 0 --run "$N/train/TA03" \
  --bank "$N/bank_R12s_B4" --pose-cond --struct-feats --self-cond \
  --geo-drop 0.1 --global-arm A0 --lambda-abs 0.03 --seed 0 \
  --max-steps 40000 --max-tokens 24000 --eval-every 2000 --patience 5
```

[Training limits](../research/experiments/repr/train_limits.py) uses only Train masks. It writes per-anatomy crop volumes, foreground counts and axis-wise physical extents under `outputs/repr/g0/`. Rendering uses twice the maximum crop volume and 1.5 times the maximum extents. Morphology measurement uses twice the maximum foreground count. Recompute these files after changing preprocessing. The base sampler needs no coronary layout file. For guided coronary sampling, calculate layout statistics before freezing and include the resulting file in the freeze.

The availability of validation cases determines the size of the training-internal selection pool. The split builder excludes other records from a selected subject from the fitting pool. The topology model learns branch events on the fitting pool. The pose model fits source-specific root positions and orientations. The diffusion model learns a velocity objective over the geometric offsets, log scale and four surface coefficients of each branch. The paper selected the EMA checkpoint at step 10,000. For a new cohort, use the matching fitted statistics and checkpoint selected on its internal holdout. [Content training parameters](../research/configs/generation/content_training.json)

## Class-conditioned generation

A validation draw first samples tree topology for the anatomy and source, then draws root pose and branch content. The `--K 1` below produces one candidate stream.

```bash
python scripts/freeze_generation.py generation-val "$N/topo_prior_v3/best.pt" \
  "$N/train/TA03/best.pt" "$N/pose_model/pose_model.pkl" "$N/bank_R12s_B4/stats.json" \
  "$N/cap.json" "$HIBRANCH_SPLITS" outputs/repr/g0/train_{crop,vox,ext}.json
V="$N/val"
python "$R/rf_topo.py" val --s 200 --out "$V/topo/s200"
python "$R/rf_run.py" g10_val chain --gpu 0 --stage val --s 200 \
  --topo-dir "$V/topo/s200" --ckpt "$N/train/TA03/best.pt" \
  --pose-model "$N/pose_model/pose_model.pkl" --K 1 \
  --knobs-map "$(cat configs/generation/sampling.json)" --out "$V/base_s200"
```

The supplementary comparison uses four streams for airway, pulmonary and hepatic trees and sixteen for coronary trees. For the coronary streams, first estimate the training layout reference with `python "$R/rf_layout.py" stats --anat coronary`. Use `--gen gen12_gen` and the [coronary sampling parameters](../research/configs/generation/coronary_sampling.json). Validation streams start at 200 and test streams at 300. Cerebral, aortic and mesenteric illustrations use the base sampler. Candidate scoring uses the training code distributions from [g11_audit.py](../research/experiments/repr/g11_audit.py). [g11_select.py](../research/experiments/repr/g11_select.py) applies the training quantile rule; [g11_render.py](../research/experiments/repr/g11_render.py) accepts its `select.json` to render the chosen codes. Run both through [rf_run.py](../research/experiments/repfix/rf_run.py) to select the corrected bank and pose model. [g11_compose.py](../research/experiments/repr/g11_compose.py) combines the selected streams. [gen_eval.py](../research/experiments/repr/gen_eval.py) measures centerlines and morphology; [g5_val_eval.py](../research/experiments/repr/g5_val_eval.py) aggregates the cohort comparisons.

## Hierarchical and attribute control

For a validation reference, the three arguments to [rf_e4c_val_ladder.py](../research/experiments/repfix/rf_e4c_val_ladder.py) are `--known real` (L0: all codes supplied), `--known geo` (L1: sample surface codes) and `--known none` (L2: sample geometry and surface on the supplied topology). They retain the source root pose. Each run needs a fitted content model, surface decoder and the split's B4 code bank.

```bash
python scripts/freeze_generation.py control-val "$N/train/TA03/best.pt" "$N/bank_R12s_B4/stats.json"
python "$R/rf_e4c_val_ladder.py" --gpu 0 --known geo --out outputs/repfix/e4/val/L1
```

[Code-space guidance](../research/experiments/repr/e4_attr.py) takes a target for size, root radius, length, tortuosity or bifurcation angle. [e4_chain.py](../research/experiments/repr/e4_chain.py) applies the update during denoising through the [corrected control driver](../research/experiments/repfix/rf_e4.py). The [selection parameters](../research/configs/generation/attribute_control.json) give the attribute-specific guidance strengths. Eight-candidate selection scores the rendered masks separately. The [test driver](../research/experiments/repfix/rf_e4_test.py) evaluates control on the held-out roster. The additional [seven-anatomy qualitative control](../research/scripts/local_geometry.py) takes a local JSON object mapping anatomy names to case keys. It fixes endpoints and scales and bounds interior control-point displacements per branch. That constrained illustration has a different condition from L2.

## Known-interface subtree completion

First [prepare native-order metadata and the completion inputs](completion_portable.md). [Generate cuts](../research/experiments/repr/e3_cut.py) on a designated split to produce the observation, removed-region target and observed truncation interfaces. The [sidecar builder](../research/experiments/repfix/rf_e3_side.py) and [surface encoder](../research/experiments/repfix/rf_e3_encode.py) encode the resulting observations in the corrected branch order. Preserve the study directory convention: `data/mixed_bank_v1` and `data/mixed_bank_v1_fix` contain full trees, and `data/e3_bank` and `data/e3_bank_fix` hold the observed structures and their corrected view. The validation workflow requires the prepared cut plan and the matching full-tree training and validation banks.

```bash
python "$R/rf_e3.py" topo_fix fit
python "$R/rf_e3.py" complete bank --split val
python "$R/rf_e3.py" complete topo --split val --topo-variant tf --K 4
python "$R/rf_e3.py" complete geo --gpu 0 --split val --arm ours --topo-variant tf --K 4
python "$R/rf_e3.py" eval --split val --arms ours_tf --tag main
python "$R/rf_e3.py" cl_all run --split val
```

The [interface classifier](../research/experiments/repr/e3_topo_fix.py) fits leaf-budget likelihood ratios on training subtrees. The [topology sampler](../research/experiments/repr/g5_topo_subtree.py) draws a continuation from the observed branches and known cut positions. [Completion inference](../research/experiments/repr/e3_complete.py) samples content while pinning observed branch codes. The reference missing topology is supplied only to the separate oracle diagnostic. [Centerline scoring](../research/experiments/repr/e3_cl_all.py) evaluates each candidate and averages the four scores per input.

For held-out evaluation, [freeze_generation.py](../research/scripts/freeze_generation.py) records SHA-256 digests of the public drivers and your local artifacts before evaluation. Supply the fitted models, normalization files and protocol inputs you intend to hold fixed. The [completion test driver](../research/experiments/repfix/rf_test.py) verifies that manifest. These local manifests refer to your reproduction; historical paper hashes differ after source-path adaptation. The released source contains no clinical rosters, fitted models or per-case bank files.
