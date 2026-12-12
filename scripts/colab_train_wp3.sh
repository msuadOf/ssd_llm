#!/usr/bin/env bash
# ==============================================================================
# WP3 预设参数包装入口 (`scripts/colab_train_wp3.sh`)
#
# 仅提供 `olmoe` / `qwen36` 两组模型默认超参，其余所有硬件参数（如 `--batch-size-a`、
# `--batch-size-b`、`--seq-len`、`--dtype`、`--device-map`、`--work-dir`）原样透传给
# `train/run_closed_loop.sh`，换卡只需传 CLI Flag，永不需改脚本。
#
# 示例：
#   bash scripts/colab_train_wp3.sh olmoe --batch-size-a 1 --batch-size-b 1 --seq-len 256 --device-map cuda:0
#   bash scripts/colab_train_wp3.sh qwen36 --device-map balanced --batch-size-a 2
# ==============================================================================
set -euo pipefail

PRESET="olmoe"
if [[ $# -gt 0 && "$1" != --* && "$1" != "-h" ]]; then
    PRESET="$1"
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"

if [[ -d "$(dirname "${DRIVE_ROOT}")" && -w "$(dirname "${DRIVE_ROOT}")" ]]; then
    BASE_OUT="${DRIVE_ROOT}/checkpoints"
else
    BASE_OUT="${REPO_ROOT}/checkpoints"
fi

case "${PRESET}" in
    olmoe)
        DEFAULT_ARGS=(
            --model "allenai/OLMoE-1B-7B-0924-Instruct"
            --rank 128
            --seq-len 512
            --max-seqs 256
            --val-seqs 32
            --batch-size-a 4
            --batch-size-b 2
            --grad-accum-b 2
            --work-dir "${BASE_OUT}/olmoe_1b7b_commit2"
        )
        ;;
    qwen36|qwen35)
        DEFAULT_ARGS=(
            --model "Qwen/Qwen3.5-35B-A3B"
            --rank 256
            --seq-len 1024
            --max-seqs 512
            --val-seqs 64
            --batch-size-a 2
            --batch-size-b 1
            --grad-accum-b 4
            --work-dir "${BASE_OUT}/qwen36_35ba3b_commit2"
        )
        ;;
    *)
        echo "未知预设 '${PRESET}'，支持: olmoe | qwen36 (或直接调用 train/run_closed_loop.sh --help)" >&2
        exit 1
        ;;
esac

python3 "${REPO_ROOT}/train/verify_wp3_pipeline.py"
# 用户在命令行传入的 "$@" 排在后面，自动覆盖 DEFAULT_ARGS 中的同名默认项
bash "${REPO_ROOT}/train/run_closed_loop.sh" "${DEFAULT_ARGS[@]}" "$@"
