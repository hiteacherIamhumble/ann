#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# VGGT per-scene Free-Geometry TTA.
#
# For each selected scene:
# - train one fresh VGGT LoRA from facebook/vggt-1b
# - train on k=10 sampled 8->4 teacher/student pairs for every dataset
# - evaluate both LoRA and base VGGT on 16-view and 32-view inputs with seeds 43,44,45
# =============================================================================

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENDPOINT=${HF_HUB_ENDPOINT:-${HF_ENDPOINT}}
export PYTHONUNBUFFERED=1

is_positive_integer() {
    [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

if ! is_positive_integer "${OMP_NUM_THREADS:-}"; then export OMP_NUM_THREADS=1; fi
if ! is_positive_integer "${MKL_NUM_THREADS:-}"; then export MKL_NUM_THREADS=1; fi
if ! is_positive_integer "${OPENBLAS_NUM_THREADS:-}"; then export OPENBLAS_NUM_THREADS=1; fi
if ! is_positive_integer "${NUMEXPR_NUM_THREADS:-}"; then export NUMEXPR_NUM_THREADS=1; fi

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
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
mkdir -p "${HF_HUB_CACHE}"

PYTHON_BIN=${PYTHON_BIN:-python}
if [ "${PYTHON_BIN}" = "python" ] && [ -x "/root/miniconda3/envs/da3/bin/python" ]; then
    PYTHON_BIN="/root/miniconda3/envs/da3/bin/python"
fi

MODEL_NAME=${MODEL_NAME:-facebook/vggt-1b}
DATASETS=${DATASETS:-"7scenes eth3d scannetpp hiroom"}
SCENE_LIST_DIR=${SCENE_LIST_DIR:-./workspace/per_scene_tta_other_datasets_k10_camtoken/scene_lists}

EXP_NAME=${EXP_NAME:-per_scene_tta_vggt_all_datasets}
OUTPUT_ROOT=${OUTPUT_ROOT:-./checkpoints/${EXP_NAME}}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-./workspace/${EXP_NAME}}

NUM_VIEWS=${NUM_VIEWS:-8}
TTA_K=${TTA_K:-10}
TTA_SEEDS=${TTA_SEEDS:-"40 41 42 43 44 45 46 47 48 49"}
EVAL_SEEDS=${EVAL_SEEDS:-"43 44 45"}
MAX_FRAMES_LIST=${MAX_FRAMES_LIST:-"16 32"}

EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-2}
NUM_WORKERS=${NUM_WORKERS:-2}
IMAGE_SIZE=${IMAGE_SIZE:-504}
LR=${LR:-1e-5}
ETA_MIN=${ETA_MIN:-1e-8}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_LAYERS_START=${LORA_LAYERS_START:-0}
OUTPUT_LAYERS=${OUTPUT_LAYERS:-"4 11 17 23"}

PATCH_HUBER_WEIGHT=${PATCH_HUBER_WEIGHT:-1.0}
PATCH_HUBER_COS_WEIGHT=${PATCH_HUBER_COS_WEIGHT:-2.0}
PATCH_HUBER_DELTA=${PATCH_HUBER_DELTA:-1.0}
CF_WEIGHT=${CF_WEIGHT:-2.0}
CF_TOPK=${CF_TOPK:-4}
CF_NUM_REF_SAMPLES=${CF_NUM_REF_SAMPLES:-256}
CF_NUM_SHARED_SAMPLES=${CF_NUM_SHARED_SAMPLES:-256}
CF_DIST_WEIGHT=${CF_DIST_WEIGHT:-1.0}
CF_DIST_CHUNK_SIZE=${CF_DIST_CHUNK_SIZE:-16}
CF_DIST_TYPE=${CF_DIST_TYPE:-l2}
CF_DIST_TEMP=${CF_DIST_TEMP:-1.0}
CF_DIST_MODE=${CF_DIST_MODE:-kl}
CF_DIST_HUBER_BETA=${CF_DIST_HUBER_BETA:-0.5}
CF_D1_WEIGHT=${CF_D1_WEIGHT:-1.0}
CF_D2_WEIGHT=${CF_D2_WEIGHT:-1.0}
CF_D3_WEIGHT=${CF_D3_WEIGHT:-0.0}

train_k_for_dataset() {
    echo "${TTA_K}"
}

assert_seed_count() {
    local k=$1
    local seeds=$2
    local seed_count
    seed_count="$(wc -w <<< "${seeds}")"
    if [ "${seed_count}" -ne "${k}" ]; then
        echo "ERROR: k=${k}, but seed list has ${seed_count} values: ${seeds}" >&2
        exit 1
    fi
}

gpu_snapshot() {
    local label=$1
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "[${label}] nvidia-smi"
        nvidia-smi --query-gpu=timestamp,name,index,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw --format=csv,noheader,nounits || true
    else
        echo "[${label}] nvidia-smi not found"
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

train_scene() {
    local dataset=$1
    local scene=$2
    local output_dir="${OUTPUT_ROOT}/${dataset}/${scene}"
    local train_k
    local train_seeds
    local metrics_dir="${BENCHMARK_ROOT}/train_metrics/${dataset}/${scene}"
    local time_log="${metrics_dir}/train_time.log"
    local metrics_json="${metrics_dir}/train_metrics.json"
    local gpu_samples_csv="${metrics_dir}/gpu_samples.csv"
    local gpu_log="${metrics_dir}/gpu_snapshots.log"

    train_k="$(train_k_for_dataset "${dataset}")"
    train_seeds="${TTA_SEEDS}"
    assert_seed_count "${train_k}" "${train_seeds}"
    mkdir -p "${metrics_dir}"

    echo ""
    echo "============================================================"
    echo "Training per-scene VGGT TTA"
    echo "  Dataset:    ${dataset}"
    echo "  Scene:      ${scene}"
    echo "  Base model: ${MODEL_NAME}"
    echo "  8->4 pairs: k=${train_k} seeds=${train_seeds}"
    echo "  Output:     ${output_dir}"
    echo "  Metrics:    ${metrics_dir}"
    echo "============================================================"

    {
        echo "dataset=${dataset}"
        echo "scene=${scene}"
        echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "k=${train_k}"
        echo "seeds=${train_seeds}"
        echo "batch_size=${BATCH_SIZE}"
        echo "epochs=${EPOCHS}"
        echo "python=${PYTHON_BIN}"
        echo "model=${MODEL_NAME}"
    } > "${time_log}"
    gpu_snapshot "before_train" > "${gpu_log}"

    local train_rc=0
    "${PYTHON_BIN}" -u ./scripts/run_command_with_metrics.py \
        --metrics-out "${metrics_json}" \
        --gpu-samples-out "${gpu_samples_csv}" \
        --interval 1.0 \
        -- \
        "${PYTHON_BIN}" -u ./scripts/train_vggt.py \
        --dataset "${dataset}" \
        --scenes "${scene}" \
        --samples_per_scene "${train_k}" \
        --seeds_list ${train_seeds} \
        --model_name "${MODEL_NAME}" \
        --num_views "${NUM_VIEWS}" \
        --image_size "${IMAGE_SIZE}" \
        --output_layers ${OUTPUT_LAYERS} \
        --patch_huber_weight "${PATCH_HUBER_WEIGHT}" \
        --patch_huber_cos_weight "${PATCH_HUBER_COS_WEIGHT}" \
        --patch_huber_delta "${PATCH_HUBER_DELTA}" \
        --cf_weight "${CF_WEIGHT}" \
        --cf_topk "${CF_TOPK}" \
        --cf_num_ref_samples "${CF_NUM_REF_SAMPLES}" \
        --cf_num_shared_samples "${CF_NUM_SHARED_SAMPLES}" \
        --cf_angle1_weight 1.0 \
        --cf_angle2_weight 1.0 \
        --cf_angle3_weight 1.0 \
        --cf_selection_mode mixed \
        --use_cf_distance \
        --cf_distance_weight "${CF_DIST_WEIGHT}" \
        --cf_distance_chunk_size "${CF_DIST_CHUNK_SIZE}" \
        --cf_distance_type "${CF_DIST_TYPE}" \
        --cf_distance_temperature "${CF_DIST_TEMP}" \
        --cf_distance_mode "${CF_DIST_MODE}" \
        --cf_distance_huber_beta "${CF_DIST_HUBER_BETA}" \
        --cf_d1_weight "${CF_D1_WEIGHT}" \
        --cf_d2_weight "${CF_D2_WEIGHT}" \
        --cf_d3_weight "${CF_D3_WEIGHT}" \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --num_workers "${NUM_WORKERS}" \
        --lr "${LR}" \
        --lora_rank "${LORA_RANK}" \
        --lora_alpha "${LORA_ALPHA}" \
        --lora_layers_start "${LORA_LAYERS_START}" \
        --lr_scheduler cosine \
        --warmup_ratio 0.15 \
        --eta_min "${ETA_MIN}" \
        --weight_decay 1e-5 \
        --output_dir "${output_dir}" \
        --log_interval 1 \
        --save_interval 0 || train_rc=$?

    gpu_snapshot "after_train" >> "${gpu_log}"
    {
        "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

path = Path("${metrics_json}")
if path.exists():
    m = json.loads(path.read_text())
    print(f"Command being timed: {' '.join(m.get('command', []))}")
    print(f"Exit status: {m.get('returncode')}")
    print(f"Elapsed wall clock seconds: {m.get('wall_seconds'):.3f}")
    print(f"Maximum resident set size (kbytes): {m.get('cpu_peak_rss_kb')}")
    print(f"Average resident set size (kbytes): {m.get('cpu_avg_rss_kb'):.1f}")
    print(f"GPU samples: {m.get('gpu_samples')}")
    print(f"GPU peak memory used (MiB): {m.get('gpu_peak_memory_used_mb')}")
    print(f"GPU average memory used (MiB): {m.get('gpu_avg_memory_used_mb')}")
    print(f"GPU average utilization (%): {m.get('gpu_avg_util_pct')}")
    print(f"GPU peak utilization (%): {m.get('gpu_peak_util_pct')}")
else:
    print(f"Missing metrics JSON: {path}")
PY
        echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } >> "${time_log}"

    echo "Training metrics saved:"
    echo "  ${time_log}"
    echo "  ${metrics_json}"
    echo "  ${gpu_samples_csv}"
    echo "  ${gpu_log}"

    return "${train_rc}"
}

benchmark_lora_scene() {
    local dataset=$1
    local scene=$2
    local lora_path="${OUTPUT_ROOT}/${dataset}/${scene}/latest_lora.pt"

    if [ ! -f "${lora_path}" ]; then
        echo "ERROR: LoRA checkpoint not found: ${lora_path}" >&2
        return 1
    fi

    local max_frames
    for max_frames in ${MAX_FRAMES_LIST}; do
        local work_dir="${BENCHMARK_ROOT}/lora_latest/frames_${max_frames}/${dataset}/${scene}"

        echo ""
        echo "============================================================"
        echo "Evaluating per-scene VGGT LoRA"
        echo "  Dataset:    ${dataset}"
        echo "  Scene:      ${scene}"
        echo "  Eval views: ${max_frames}"
        echo "  Seeds:      ${EVAL_SEEDS}"
        echo "============================================================"

        "${PYTHON_BIN}" -u ./scripts/benchmark_vggt.py \
            --lora_path "${lora_path}" \
            --base_model "${MODEL_NAME}" \
            --lora_rank "${LORA_RANK}" \
            --lora_alpha "${LORA_ALPHA}" \
            --lora_layers_start "${LORA_LAYERS_START}" \
            --datasets "${dataset}" \
            --scenes "${scene}" \
            --modes pose recon_unposed \
            --max_frames "${max_frames}" \
            --seeds ${EVAL_SEEDS} \
            --image_size "${IMAGE_SIZE}" \
            --work_dir "${work_dir}"
    done
}

benchmark_baseline_scene() {
    local dataset=$1
    local scene=$2

    local max_frames
    for max_frames in ${MAX_FRAMES_LIST}; do
        local work_dir="${BENCHMARK_ROOT}/baseline/frames_${max_frames}/${dataset}/${scene}"

        echo ""
        echo "============================================================"
        echo "Evaluating base VGGT"
        echo "  Dataset:    ${dataset}"
        echo "  Scene:      ${scene}"
        echo "  Eval views: ${max_frames}"
        echo "  Seeds:      ${EVAL_SEEDS}"
        echo "============================================================"

        "${PYTHON_BIN}" -u ./scripts/benchmark_vggt.py \
            --base_model "${MODEL_NAME}" \
            --datasets "${dataset}" \
            --scenes "${scene}" \
            --modes pose recon_unposed \
            --max_frames "${max_frames}" \
            --seeds ${EVAL_SEEDS} \
            --image_size "${IMAGE_SIZE}" \
            --work_dir "${work_dir}"
    done
}

for_each_scene() {
    local action=$1
    local dataset
    local scene
    for dataset in ${DATASETS}; do
        ensure_scene_list "${dataset}"
        while IFS= read -r scene; do
            [ -n "${scene}" ] || continue
            "${action}" "${dataset}" "${scene}"
        done < "$(scene_list_file "${dataset}")"
    done
}

usage() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  train               - train per-scene VGGT LoRAs"
    echo "  benchmark_lora      - eval trained per-scene LoRAs at 16v/32v, seeds 43-45"
    echo "  benchmark_baseline  - eval base VGGT at 16v/32v, seeds 43-45"
    echo "  benchmark_all       - eval LoRA then baseline"
    echo "  all                 - train, eval LoRA, eval baseline (default)"
    echo ""
    echo "Defaults:"
    echo "  DATASETS=\"${DATASETS}\""
    echo "  TTA_K=${TTA_K}, TTA_SEEDS=\"${TTA_SEEDS}\""
    echo "  MAX_FRAMES_LIST=\"${MAX_FRAMES_LIST}\", EVAL_SEEDS=\"${EVAL_SEEDS}\""
    echo "  OUTPUT_ROOT=${OUTPUT_ROOT}"
    echo "  BENCHMARK_ROOT=${BENCHMARK_ROOT}"
    echo "  Train metrics: ${BENCHMARK_ROOT}/train_metrics/{dataset}/{scene}/{train_time.log,train_metrics.json,gpu_samples.csv,gpu_snapshots.log}"
}

command="${1:-all}"
case "${command}" in
    train)
        for_each_scene train_scene
        ;;
    benchmark_lora)
        for_each_scene benchmark_lora_scene
        ;;
    benchmark_baseline)
        for_each_scene benchmark_baseline_scene
        ;;
    benchmark_all)
        for_each_scene benchmark_lora_scene
        for_each_scene benchmark_baseline_scene
        ;;
    all)
        for_each_scene train_scene
        for_each_scene benchmark_lora_scene
        for_each_scene benchmark_baseline_scene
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
echo "  Checkpoints: ${OUTPUT_ROOT}/{dataset}/{scene}/latest_lora.pt"
echo "  Benchmarks:  ${BENCHMARK_ROOT}/{lora_latest,baseline}/frames_{${MAX_FRAMES_LIST// /,}}/{dataset}/{scene}/seed{43,44,45}/"
echo "============================================================"
