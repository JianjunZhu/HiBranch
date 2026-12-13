# Running the comparison methods

The [research directory](../research/) contains the adapters used to fit, sample and score the comparison methods. Start each workflow in `research/`. The [upstream manifest](../research/upstream.json) pins third-party source revisions. For example, `python prepare_upstream.py trind` prepares the TrIND checkout under `research/third_party/`. Install each model in its own environment using its upstream requirements. Some models require CUDA, compiled extensions or a headless OpenGL context.

For cohort preparation and checkpoint paths, see [DeepSDF, OccNet and DGCI](implicit_portable.md), [TrIND, VesselTok and VesselGPT](vessel_portable.md) and [completion scoring and matched cohorts](completion_portable.md).

## Inputs

Provide the authorized case bank at `data/mixed_bank_v1/` and a split file at `configs/experiments/splits_v2.json` under `research/`. Reconstruction adapters read `<uid>.npz` records (including packed `mask_bits`, `crop_shape` and `spacing`) from the case bank; use the same preprocessing and voxel spacing for all methods. The split JSON contains a `datasets` object with `Train`, `Val` and `Test` lists per dataset. Models that consume cut masks, centerline graphs, signed-distance fields, or fitted branch representations require the corresponding preparation step. The repository excludes private case records and study weights. Follow the [surface workflow](surface_workflow.md) to create local links and set `ARBOR_BANK="$PWD/data/mixed_bank_v1"` for native baseline inputs. Keep `HIBRANCH_SPLITS` consistent with the linked split file.

## Reconstruction

| Model | Training, fitting and inference code |
| --- | --- |
| Per-case INR and COIN | [INR fitting and decoding](../research/experiments/baselines/inr_codec.py); [COIN 3D fitting](../research/experiments/baselines/coin/coin_fit.py) and [FP32 decoding](../research/experiments/baselines/closeout/coin_fp32_decode.py). Both fit each shape separately. |
| VAEsselSparse | [Sparse model](../research/experiments/baselines/vaessel/vs_model.py), [isotropic inputs](../research/experiments/baselines/vaessel/vs_iso05.py), [training](../research/experiments/baselines/vaessel/vs_train.py), [reconstruction](../research/experiments/baselines/vaessel/vs_recon.py) and [mask conversion](../research/experiments/baselines/vaessel/vs_post.py). This is the study's reimplementation and includes the paper-aligned and adapted configurations. |
| DeepSDF and OccNet | [Upstream input preparation](../research/experiments/baselines/official/preprocess.sh), [DeepSDF experiment settings](../research/experiments/baselines/official/ds_make_specs.py), [OccNet training launcher](../research/experiments/baselines/official/train_occnet.py), [DeepSDF decoding](../research/experiments/baselines/official/ds_decode.py) and [OccNet decoding](../research/experiments/baselines/official/on_decode.py). The custom [DeepSDF](../research/experiments/baselines/deepsdf_global.py) and [OccNet](../research/experiments/baselines/occnet_global.py) variants each provide `prep`, `train` and `fit` commands. |
| TrIND | [Per-shape fitting and decoding](../research/experiments/baselines/trind/trind_fit.py). The label sampler and network width/depth select the reconstruction setting. |
| VesselTok | [Centerline preparation](../research/experiments/baselines/vesseltok/vt_prep.py), [surface model training](../research/experiments/baselines/vesseltok/vt_train.py) and [reconstruction](../research/experiments/baselines/vesseltok/vt_recon.py). The training target and radius handling distinguish the reported settings. |
| MedVAE | [Encode/decode](../research/experiments/baselines/medvae/mv_run.py), [training CSV creation](../research/experiments/baselines/medvae/mv_ft_csv.py), [fine-tuning data transform](../research/experiments/baselines/medvae/mv_ft_data.py), [training launcher](../research/experiments/baselines/medvae/mv_ft_launch.py), [Hydra settings](../research/experiments/baselines/medvae/ft_configs/) and [fine-tuned model export](../research/experiments/baselines/medvae/mv_ft_export.py). Download the matching upstream pretrained weights separately. |
| DGCI | [Training inputs](../research/experiments/dgci/scripts/prep_mix_dgci.py), [per-anatomy configuration files](../research/experiments/dgci/), [held-out latent fitting](../research/experiments/dgci/scripts/heldout_latent.py) and [decoding](../research/experiments/dgci/scripts/dgci_to_masks.py). The network and trainer come from the pinned DGCI checkout. |

For example, to fit the custom DeepSDF decoder, set `MODEL_DIR` to a new output directory and `DECODER` to the selected training checkpoint for inference. The same subcommands are available in the custom OccNet driver. The [held-out reconstruction guide](test_reconstruction.md) covers frozen Test settings and the explicit centerline/radius reference.

```bash
python experiments/baselines/deepsdf_global.py prep
python experiments/baselines/deepsdf_global.py train --dim 256 --out "$MODEL_DIR"
python experiments/baselines/deepsdf_global.py fit --ckpt "$DECODER" --uids val --arm-dir outputs/deepsdf_val
python experiments/baselines/eval_masks.py --arm-dir outputs/deepsdf_val --no-inner-kc
```

For the upstream DeepSDF and OccNet pipelines, first use [off_lists.py](../research/experiments/baselines/official/off_lists.py) to write a named split and then run `bash experiments/baselines/official/preprocess.sh TAG` with that split tag. DeepSDF's official `preprocess_data.py` needs the compiled mesh preprocessor; the point-cloud OccNet expects its native extensions. Use absolute paths for `OFF_BANK` and `OFF_WORK` when running upstream commands from a different working directory. Supply a compatible `DEEPSDF_PYTHON` and `OCCNET_PYTHON` to use separate environments for the preparation steps. The official DeepSDF `train_deep_sdf.py` and `reconstruct.py` accept the settings exported by `ds_make_specs.py`.

## Generation and control

| Method | Training and inference |
| --- | --- |
| TrIND | The [stage-two adapter](../research/experiments/baselines/trind/trind_stage2.py) trains a diffusion model on the stage-one per-tree INR weights. [trind_gen.py](../research/experiments/baselines/trind/trind_gen.py) generates and rasterizes sampled INRs by anatomy. |
| OccNet | [onu_lists.py](../research/experiments/baselines/occnet_uncond/onu_lists.py) and [onu_layout.py](../research/experiments/baselines/occnet_uncond/onu_layout.py) prepare anatomy-specific training data and YAML files. Use upstream `train.py` with each generated config. [onu_gen.py](../research/experiments/baselines/occnet_uncond/onu_gen.py) samples the latent prior and creates the output masks. |
| VesselTok | [EDM training and sampling](../research/experiments/baselines/vesseltok/vt_edm.py), [generation](../research/experiments/baselines/vesseltok/vt_edm_gen.py) and [control candidates](../research/experiments/baselines/vesseltok/vt_edm_e4_gen.py). For an independently trained autoencoder, set `VT_AE_SHA256` to the selected surface checkpoint's digest before running stage two. The [attribute selection script](../research/experiments/repr/e4_vt_rej.py) handles rendered candidates. |
| VesselGPT | [Prepare individual training trees](../research/experiments/baselines/vesselgpt/vg_prep.py), [train quantizer, tokenize and train GPT](../research/experiments/baselines/vesselgpt/train_pipeline.py), [sample with a root prefix](../research/experiments/baselines/vesselgpt/vg_gen.py), [combine coronary components](../research/experiments/baselines/vesselgpt/vg_combine.py) and [rasterize](../research/experiments/baselines/vesselgpt/vg_tomask.py). The public training entry implements the fixed-epoch study protocol against the upstream VQ modules. |

To train VesselGPT, use the list of normalized training tree arrays from preparation. Set `TRAIN_LIST` to the corresponding list and `RUN_DIR` to an empty directory. The coronary experiment used 47 quantizer epochs and 496 GPT epochs. The aortic experiment used 251 and 2,681 respectively. The resulting `stage1/`, `tok/` and `gpt2/` directories are read by the sampling adapter.

```bash
python experiments/baselines/vesselgpt/train_pipeline.py --gpu 0 --list "$TRAIN_LIST" \
    --run "$RUN_DIR" --vq-epochs 47 --gpt-epochs 496
```

The [external generation Test entry](../research/scripts/external_uncond_test_entry.py) checks a locally frozen split, method source and model artifacts before sampling. Create the freeze with [freeze_reconstruction.py](../research/scripts/freeze_reconstruction.py), supplying the method name as `--arm`, its source (as listed by the Test entry), all checkpoint files and configs. Pass `METHOD --freeze FREEZE.json` followed by that generator's regular sampling arguments. To use [the final Test evaluator](../research/scripts/g11_test_eval_gate.py), freeze `experiments/repr/g0_common.py` and `experiments/repr/g5_val_eval.py` with the split and point `HIBRANCH_EVAL_FREEZE` to that local manifest.

## Subtree completion

| Comparison | Inputs and entry points |
| --- | --- |
| Nearest-neighbor retrieval | [e3_nn.py](../research/experiments/repr/e3_nn.py) retrieves a completion using the observed tree. |
| PoinTr and AdaPoinTr | [Partial/complete point-cloud pair construction](../research/experiments/baselines/pointr/ptr_data.py), [dataset registration and upstream trainer](../research/experiments/baselines/pointr/ptr_main.py), [architecture settings](../research/experiments/baselines/pointr/cfgs/), [inference](../research/experiments/baselines/pointr/ptr_infer.py) and [conversion to masks](../research/experiments/baselines/pointr/ptr_convert.py). |
| IF-Net | [Partial occupancy/target preparation](../research/experiments/baselines/ifnet/ifn_data.py), [model training](../research/experiments/baselines/ifnet/ifn_train.py) and [inference on cut masks](../research/experiments/baselines/ifnet/ifn_infer.py). |
| DeepSDF and DGCI | [Observation-domain construction](../research/experiments/repr/e3_ad_common.py), [DeepSDF fitting](../research/experiments/repr/e3_ad_deepsdf.py), [DGCI fitting](../research/experiments/repr/e3_ad_dgci.py) and [completion evaluation](../research/experiments/repr/e3_ad_eval.py). DGCI uses the matched subset defined in the paper. |

## Licenses and checkpoints

Original HiBranch code uses the repository's Apache-2.0 license. Upstream code retains its own terms. See the [license notices](../research/experiments/baselines/licenses/) for COIN, DeepSDF, MedVAE, Occupancy Networks, PoinTr, TrIND and VesselTok. These notices also apply to portions of adapters and configuration files derived from those sources. VesselTok includes non-commercial terms and file-specific notices. Obtain DGCI, IF-Net and VesselGPT directly from their authors through the pinned source links. The public study adapters require those projects at runtime. HiBranch-trained study checkpoints are planned for staged release. Original third-party checkpoints remain subject to their providers' terms.
