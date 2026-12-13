#!/usr/bin/env bash
# Prepare meshes and the two upstream dataset layouts. Run from research/.
set -euo pipefail
root=$(pwd -P)
adapter="$root/experiments/baselines/official"
export OFF_WORK=${OFF_WORK:-"$root/outputs/official/work"}
export OFF_BANK=${OFF_BANK:-"${ARBOR_BANK:-$root/work/mixed_bank_v1}"}
OFF_WORK=$(realpath -m "$OFF_WORK")
OFF_BANK=$(realpath "$OFF_BANK")
tag=${1:?supply a tag passed to off_lists.py}
jobs=${JOBS:-8}
ds_python=${DEEPSDF_PYTHON:-python}
on_python=${OCCNET_PYTHON:-python}
lists="$OFF_WORK/lists/$tag"
"$ds_python" "$adapter/off_mesh.py" --uids-file "$lists/all.txt" --workers "$jobs"
(
    cd "$root/third_party/DeepSDF"
    for split in train val; do
        options=()
        if [[ "$split" == val ]]; then options=(--test); fi
        "$ds_python" preprocess_data.py --data_dir "$OFF_WORK/deepsdf_data" \
            --source "$OFF_WORK/mesh/obj" --name mixed --split "$lists/deepsdf_${split}.json" \
            --threads "$jobs" --skip "${options[@]}"
    done
)
build="$OFF_WORK/onet_build"
mkdir -p "$build/4_points" "$build/4_pointcloud"
(
    cd "$root/third_party/occupancy_networks/scripts"
    "$on_python" sample_mesh.py "$OFF_WORK/mesh/off" --n_proc "$jobs" --resize --packbits --float16 \
        --pointcloud_folder "$build/4_pointcloud" --points_folder "$build/4_points"
)
"$on_python" "$adapter/on_layout.py" --tag "$tag"
