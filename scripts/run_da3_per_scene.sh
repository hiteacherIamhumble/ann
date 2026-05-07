#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Eval-only per-scene DA3 baseline vs LoRA across all 4 datasets.
#
# This does not train. It reuses existing per-scene LoRA checkpoints and evaluates
# each scene at MAX_FRAMES_LIST="4 8 16" by default.
#
# Seed policy:
# - EVAL_SEEDS defaults to "43", so by default this runs exactly one random frame
#   sampling seed per scene/view-count/model.
# - Set EVAL_SEEDS="43 44 45" to run multiple seeds.
# =============================================================================

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENDPOINT=${HF_HUB_ENDPOINT:-${HF_ENDPOINT}}
export PYTHONUNBUFFERED=1

is_positive_integer() {
    [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

if ! is_positive_integer "${OMP_NUM_THREADS:-}"; then
    export OMP_NUM_THREADS=1
fi
if ! is_positive_integer "${MKL_NUM_THREADS:-}"; then
    export MKL_NUM_THREADS=1
fi
if ! is_positive_integer "${OPENBLAS_NUM_THREADS:-}"; then
    export OPENBLAS_NUM_THREADS=1
fi
if ! is_positive_integer "${NUMEXPR_NUM_THREADS:-}"; then
    export NUMEXPR_NUM_THREADS=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p logs

if [ -d "${REPO_ROOT}/.cache.huggingface" ]; then
    export HF_HOME=${HF_HOME:-"${REPO_ROOT}/.cache.huggingface"}
else
    export HF_HOME=${HF_HOME:-"${REPO_ROOT}/.cache/huggingface"}
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-"${HF_HOME}/hub"}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-"${HF_HUB_CACHE}"}
mkdir -p "${HF_HUB_CACHE}"

PYTHON_BIN=${PYTHON_BIN:-python}
if [ "${PYTHON_BIN}" = "python" ] && [ -x "/root/miniconda3/envs/da3/bin/python" ]; then
    PYTHON_BIN="/root/miniconda3/envs/da3/bin/python"
fi

MODEL_NAME=${MODEL_NAME:-depth-anything/DA3-GIANT-1.1}
DATASETS=${DATASETS:-"7scenes eth3d scannetpp hiroom"}
MAX_FRAMES_LIST=${MAX_FRAMES_LIST:-"4 8 16"}
EVAL_SEEDS=${EVAL_SEEDS:-"43"}

SEVENSCENES_CHECKPOINT_ROOT=${SEVENSCENES_CHECKPOINT_ROOT:-./checkpoints/per_scene_tta_7scenes}
OTHER_CHECKPOINT_ROOT=${OTHER_CHECKPOINT_ROOT:-./checkpoints/per_scene_tta_other_datasets_k10_camtoken}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-./workspace/per_scene_tta_eval_views_all_datasets}
SCENE_LIST_DIR=${SCENE_LIST_DIR:-./workspace/per_scene_tta_other_datasets_k10_camtoken/scene_lists}

LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
USE_FINETUNE=${USE_FINETUNE:-0}

finetune_args=()
if [ "${USE_FINETUNE}" = "1" ]; then
    finetune_args=(--finetune)
fi

checkpoint_root_for_dataset() {
    local dataset=$1
    if [ "${dataset}" = "7scenes" ]; then
        echo "${SEVENSCENES_CHECKPOINT_ROOT}"
    else
        echo "${OTHER_CHECKPOINT_ROOT}"
    fi
}

scene_list_file() {
    local dataset=$1
    if [ "${dataset}" = "7scenes" ]; then
        echo "${BENCHMARK_ROOT}/scene_lists/7scenes.txt"
    else
        echo "${SCENE_LIST_DIR}/${dataset}.txt"
    fi
}

write_7scenes_list() {
    local out_file
    out_file="$(scene_list_file 7scenes)"
    mkdir -p "$(dirname "${out_file}")"
    cat > "${out_file}" <<'EOF'
chess
fire
heads
office
pumpkin
redkitchen
stairs
EOF
}

ensure_scene_list() {
    local dataset=$1
    if [ "${dataset}" = "7scenes" ]; then
        write_7scenes_list
        return
    fi

    local out_file
    out_file="$(scene_list_file "${dataset}")"
    if [ ! -s "${out_file}" ]; then
        echo "Scene list not found: ${out_file}" >&2
        echo "Run ./scripts/run_da3_per_scene_other_datasets.sh scene_lists first, or set SCENE_LIST_DIR." >&2
        exit 1
    fi
}

latest_epoch_for_scene() {
    local dataset=$1
    local scene=$2
    local ckpt_root
    ckpt_root="$(checkpoint_root_for_dataset "${dataset}")"
    local output_dir="${ckpt_root}/${dataset}/${scene}"

    shopt -s nullglob
    local files=( "${output_dir}"/epoch_*_lora.pt "${output_dir}"/epoch_*_lora_peft )
    shopt -u nullglob
    if [ "${#files[@]}" -eq 0 ]; then
        echo "ERROR: No LoRA checkpoint found under ${output_dir}" >&2
        return 1
    fi
    for file in "${files[@]}"; do
        basename "${file}"
    done | sed -nE 's/^epoch_([0-9]+)_lora(\.pt|_peft)$/\1/p' | sort -n | tail -n 1
}

benchmark_lora_scene() {
    local dataset=$1
    local scene=$2
    local max_frames=$3
    local seed=$4
    local epoch
    epoch="$(latest_epoch_for_scene "${dataset}" "${scene}")"
    local ckpt_root
    ckpt_root="$(checkpoint_root_for_dataset "${dataset}")"
    local lora_path="${ckpt_root}/${dataset}/${scene}/epoch_${epoch}_lora.pt"
    local work_dir="${BENCHMARK_ROOT}/lora_latest/frames_${max_frames}/${dataset}/${scene}/seed${seed}"

    echo ""
    echo "============================================================"
    echo "Evaluating LoRA"
    echo "  Dataset:    ${dataset}"
    echo "  Scene:      ${scene}"
    echo "  Epoch:      ${epoch}"
    echo "  Max frames: ${max_frames}"
    echo "  Seed:       ${seed}"
    echo "  Work dir:   ${work_dir}"
    echo "============================================================"

    "${PYTHON_BIN}" -u ./scripts/benchmark_da3.py \
        --lora_path "${lora_path}" \
        --base_model "${MODEL_NAME}" \
        --lora_rank "${LORA_RANK}" \
        --lora_alpha "${LORA_ALPHA}" \
        "${finetune_args[@]}" \
        --datasets "${dataset}" \
        --scenes "${scene}" \
        --modes pose recon_unposed \
        --max_frames "${max_frames}" \
        --seed "${seed}" \
        --work_dir "${work_dir}"
}

benchmark_baseline_scene() {
    local dataset=$1
    local scene=$2
    local max_frames=$3
    local seed=$4
    local work_dir="${BENCHMARK_ROOT}/baseline/frames_${max_frames}/${dataset}/${scene}/seed${seed}"

    echo ""
    echo "============================================================"
    echo "Evaluating baseline"
    echo "  Dataset:    ${dataset}"
    echo "  Scene:      ${scene}"
    echo "  Max frames: ${max_frames}"
    echo "  Seed:       ${seed}"
    echo "  Work dir:   ${work_dir}"
    echo "============================================================"

    SCENE="${scene}" \
    WORK_DIR="${work_dir}" \
    DATASET="${dataset}" \
    MODEL_NAME="${MODEL_NAME}" \
    MAX_FRAMES="${max_frames}" \
    EVAL_SEED="${seed}" \
    "${PYTHON_BIN}" -u - <<'PY'
import json
import os
import sys

import torch

sys.path.insert(0, "src")
from depth_anything_3.api import DepthAnything3
from depth_anything_3.bench.evaluator import Evaluator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
api = DepthAnything3.from_pretrained(os.environ["MODEL_NAME"]).to(device)
work_dir = os.environ["WORK_DIR"]
evaluator = Evaluator(
    work_dir=work_dir,
    datas=[os.environ["DATASET"]],
    modes=["pose", "recon_unposed"],
    scenes=[os.environ["SCENE"]],
    max_frames=int(os.environ["MAX_FRAMES"]),
    seed=int(os.environ["EVAL_SEED"]),
)
evaluator.infer(api)
metrics = evaluator.eval()
evaluator.print_metrics(metrics)
os.makedirs(work_dir, exist_ok=True)
with open(os.path.join(work_dir, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
PY
}

for_each_eval_task() {
    local action=$1
    local dataset
    local max_frames
    local seed
    local scene

    for dataset in ${DATASETS}; do
        ensure_scene_list "${dataset}"
        while IFS= read -r scene; do
            [ -n "${scene}" ] || continue
            for max_frames in ${MAX_FRAMES_LIST}; do
                for seed in ${EVAL_SEEDS}; do
                    "${action}" "${dataset}" "${scene}" "${max_frames}" "${seed}"
                done
            done
        done < "$(scene_list_file "${dataset}")"
    done
}

usage() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  benchmark_lora      - Evaluate per-scene LoRA checkpoints"
    echo "  benchmark_baseline  - Evaluate original DA3 baseline"
    echo "  benchmark_all       - Evaluate LoRA then baseline (default)"
    echo ""
    echo "Defaults:"
    echo "  DATASETS=\"${DATASETS}\""
    echo "  MAX_FRAMES_LIST=\"${MAX_FRAMES_LIST}\""
    echo "  EVAL_SEEDS=\"${EVAL_SEEDS}\""
    echo ""
    echo "Seed policy:"
    echo "  Default is one seed per scene/view/model: EVAL_SEEDS=43."
    echo "  For multiple random frame samples, set EVAL_SEEDS=\"43 44 45\"."
}

command="${1:-benchmark_all}"
case "${command}" in
    benchmark_lora)
        for_each_eval_task benchmark_lora_scene
        ;;
    benchmark_baseline)
        for_each_eval_task benchmark_baseline_scene
        ;;
    benchmark_all)
        for_each_eval_task benchmark_lora_scene
        for_each_eval_task benchmark_baseline_scene
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "Unknown command: ${command}" >&2
        usage
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo "Done"
echo "  Benchmarks: ${BENCHMARK_ROOT}/{lora_latest,baseline}/frames_{4,8,16}/{dataset}/{scene}/seed{seed}/"
echo "============================================================"
