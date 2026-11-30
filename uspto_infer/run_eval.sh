#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=""
DATASET="${SCRIPT_DIR}/data/test_50k_class.json"
OUTPUT_ROOT=""
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0}"
NUM_PROCESSES=""
TOP_KS="10"
BATCH_SIZE=8
OOM_SPLIT_FLAG=--oom-split
MAX_NEW_TOKENS=512
DTYPE=bfloat16
TASK_TYPE=Retro
ADD_SPECIAL_TOKENS_FLAG=--no-add-special-tokens
ATTN_IMPLEMENTATION=sdpa
USE_MODEL_DEFAULTS_FLAG=--no-use-model-defaults
DECODE_UNTIL_EOS_FLAG=--decode-until-eos
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
    echo "Usage: bash run_eval.sh --model MODEL_DIR [options]"
    echo
    echo "Options:"
    echo "  --dataset FILE          Default: data/test_50k_class.json"
    echo "  --output-dir DIR        Default: runs/<UTC timestamp>"
    echo "  --gpus IDS              Comma-separated visible GPU IDs (default: 0)"
    echo "  --num-processes N       Default: number of IDs supplied to --gpus"
    echo "  --top-k VALUES          Comma- or space-separated values (default: 10)"
    echo "  --batch-size N          Per-GPU batch size (default: 8)"
    echo "  --[no-]oom-split       Split OOM batches 8 -> 4 -> 2 -> 1 (default: enabled)"
    echo "  --max-new-tokens N      Default: 512"
    echo "  --dtype TYPE            bfloat16, float16, or float32"
    echo "  --task-type TYPE        all, Retro, or forward (default: Retro)"
    echo "  --[no-]add-special-tokens"
    echo "  --attn-implementation X auto, eager, sdpa, or flash_attention_2"
    echo "  --[no-]use-model-defaults"
    echo "  --[no-]decode-until-eos"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --output-dir) OUTPUT_ROOT="$2"; shift 2 ;;
        --gpus) GPU_IDS="$2"; shift 2 ;;
        --num-processes) NUM_PROCESSES="$2"; shift 2 ;;
        --top-k) TOP_KS="${2//,/ }"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --oom-split) OOM_SPLIT_FLAG=--oom-split; shift ;;
        --no-oom-split) OOM_SPLIT_FLAG=--no-oom-split; shift ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --dtype) DTYPE="$2"; shift 2 ;;
        --task-type) TASK_TYPE="$2"; shift 2 ;;
        --add-special-tokens) ADD_SPECIAL_TOKENS_FLAG=--add-special-tokens; shift ;;
        --no-add-special-tokens) ADD_SPECIAL_TOKENS_FLAG=--no-add-special-tokens; shift ;;
        --attn-implementation) ATTN_IMPLEMENTATION="$2"; shift 2 ;;
        --use-model-defaults) USE_MODEL_DEFAULTS_FLAG=--use-model-defaults; shift ;;
        --no-use-model-defaults) USE_MODEL_DEFAULTS_FLAG=--no-use-model-defaults; shift ;;
        --decode-until-eos) DECODE_UNTIL_EOS_FLAG=--decode-until-eos; shift ;;
        --no-decode-until-eos) DECODE_UNTIL_EOS_FLAG=--no-decode-until-eos; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${MODEL}" ]]; then
    echo "--model is required" >&2
    usage >&2
    exit 2
fi
if [[ ! -d "${MODEL}" ]]; then
    echo "Model directory does not exist: ${MODEL}" >&2
    exit 2
fi
if [[ ! -f "${DATASET}" ]]; then
    echo "Dataset does not exist: ${DATASET}" >&2
    exit 2
fi
if [[ -z "${NUM_PROCESSES}" ]]; then
    IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
    NUM_PROCESSES="${#GPU_ARRAY[@]}"
fi
if [[ -z "${OUTPUT_ROOT}" ]]; then
    OUTPUT_ROOT="${SCRIPT_DIR}/runs/$(date -u +%Y%m%dT%H%M%SZ)"
fi

mkdir -p "${OUTPUT_ROOT}"
echo "Model: ${MODEL}"
echo "Dataset: ${DATASET}"
echo "GPUs: ${GPU_IDS}; processes: ${NUM_PROCESSES}"
echo "Task type: ${TASK_TYPE}"
echo "OOM split: ${OOM_SPLIT_FLAG}"
echo "Output: ${OUTPUT_ROOT}"

for TOP_K in ${TOP_KS}; do
    if [[ ! "${TOP_K}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid Top-k value: ${TOP_K}" >&2
        exit 2
    fi
    RUN_DIR="${OUTPUT_ROOT}/top${TOP_K}"
    if [[ -e "${RUN_DIR}" ]]; then
        echo "Refusing to reuse existing run directory: ${RUN_DIR}" >&2
        exit 2
    fi
    mkdir -p "${RUN_DIR}"

    LAUNCH=(accelerate launch --num_processes "${NUM_PROCESSES}")
    if (( NUM_PROCESSES > 1 )); then
        LAUNCH+=(--multi_gpu)
    fi

    echo "Running Top-${TOP_K} inference..."
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${LAUNCH[@]}" \
        "${SCRIPT_DIR}/inference_uspto50k.py" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --output-dir "${RUN_DIR}" \
        --num-samples "${TOP_K}" \
        --batch-size "${BATCH_SIZE}" \
        "${OOM_SPLIT_FLAG}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --dtype "${DTYPE}" \
        --task-type "${TASK_TYPE}" \
        "${ADD_SPECIAL_TOKENS_FLAG}" \
        --attn-implementation "${ATTN_IMPLEMENTATION}" \
        "${USE_MODEL_DEFAULTS_FLAG}" \
        "${DECODE_UNTIL_EOS_FLAG}"

    echo "Scoring Top-${TOP_K} predictions..."
    "${PYTHON_BIN}" "${SCRIPT_DIR}/merge_and_score_uspto50k.py" \
        --predictions-dir "${RUN_DIR}" \
        --dataset "${DATASET}"
done

echo "All requested evaluations completed: ${OUTPUT_ROOT}"
