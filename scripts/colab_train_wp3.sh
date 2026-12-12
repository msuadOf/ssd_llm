#!/usr/bin/env bash
# ==============================================================================
# WP3 两阶段自蒸馏 + GGUF 无损挂载 + ΔPPL 与流式吞吐验收一键脚本 (`scripts/colab_train_wp3.sh`)
#
# 兼容 Google Colab (L4 / A100) 与 Linux RTX 4090 服务器：
#   - preset=olmoe  : 使用 `allenai/OLMoE-1B-7B-0924` 快速跑通 Stage A + Top-128 Cache + Stage B 闭环
#   - preset=qwen36 : 使用 `Qwen/Qwen3.5-35B-A3B` (或 HF_MODEL 覆写) 训练跨 2 层前瞻头并无损拼入
#                     已有 19 GiB `Qwen3.6-35B-A3B-q4k.les.gguf`，输出 `*-commit2.les.gguf`
#
# 用法：
#   bash scripts/colab_train_wp3.sh olmoe
#   bash scripts/colab_train_wp3.sh qwen36
# ==============================================================================
set -euo pipefail

PRESET="${1:-olmoe}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"
COMMIT_SPAN="${COMMIT_SPAN:-2}"
HEAD_TYPE="${HEAD_TYPE:-mlp}"

if [[ -d "$(dirname "${DRIVE_ROOT}")" && -w "$(dirname "${DRIVE_ROOT}")" ]]; then
    BASE_OUT="${DRIVE_ROOT}/checkpoints"
    MODELS_DIR="${DRIVE_ROOT}/models"
    mkdir -p "${BASE_OUT}" "${MODELS_DIR}"
else
    BASE_OUT="${REPO_ROOT}/checkpoints"
    MODELS_DIR="${REPO_ROOT}/models"
    mkdir -p "${BASE_OUT}"
fi

case "${PRESET}" in
    olmoe)
        HF_MODEL="${HF_MODEL:-allenai/OLMoE-1B-7B-0924}"
        LA_RANK="${LA_RANK:-128}"
        SEQ_LEN="${SEQ_LEN:-512}"
        MAX_SEQS="${MAX_SEQS:-256}"
        VAL_SEQS="${VAL_SEQS:-32}"
        BATCH_SIZE_A="${BATCH_SIZE_A:-4}"
        BATCH_SIZE_B="${BATCH_SIZE_B:-2}"
        GRAD_ACCUM_B="${GRAD_ACCUM_B:-2}"
        WORK_DIR="${WORK_DIR:-${BASE_OUT}/olmoe_1b7b_commit${COMMIT_SPAN}}"
        PACKED_LES_GGUF="${PACKED_LES_GGUF:-}"
        ATTACHED_OUT="${ATTACHED_OUT:-}"
        ;;
    qwen36|qwen35)
        HF_MODEL="${HF_MODEL:-Qwen/Qwen3.5-35B-A3B}"
        LA_RANK="${LA_RANK:-256}"
        SEQ_LEN="${SEQ_LEN:-1024}"
        MAX_SEQS="${MAX_SEQS:-512}"
        VAL_SEQS="${VAL_SEQS:-64}"
        BATCH_SIZE_A="${BATCH_SIZE_A:-2}"
        BATCH_SIZE_B="${BATCH_SIZE_B:-1}"
        GRAD_ACCUM_B="${GRAD_ACCUM_B:-4}"
        WORK_DIR="${WORK_DIR:-${BASE_OUT}/qwen36_35ba3b_commit${COMMIT_SPAN}}"
        if [[ -z "${PACKED_LES_GGUF:-}" ]]; then
            if [[ -f "/content/Qwen3.6-35B-A3B-q4k.les.gguf" ]]; then
                PACKED_LES_GGUF="/content/Qwen3.6-35B-A3B-q4k.les.gguf"
            elif [[ -f "${MODELS_DIR}/Qwen3.6-35B-A3B-q4k.les.gguf" ]]; then
                PACKED_LES_GGUF="${MODELS_DIR}/Qwen3.6-35B-A3B-q4k.les.gguf"
            else
                PACKED_LES_GGUF=""
            fi
        fi
        if [[ -n "${PACKED_LES_GGUF}" && -z "${ATTACHED_OUT:-}" ]]; then
            ATTACHED_OUT="${MODELS_DIR}/Qwen3.6-35B-A3B-q4k-commit${COMMIT_SPAN}.les.gguf"
        else
            ATTACHED_OUT="${ATTACHED_OUT:-}"
        fi
        ;;
    *)
        echo "未知预设 '${PRESET}'，支持: olmoe | qwen36" >&2
        exit 1
        ;;
esac

echo "=== [0/2] 执行 WP3 合成模型全链路自检 (train/verify_wp3_pipeline.py) ==="
python3 "${REPO_ROOT}/train/verify_wp3_pipeline.py"

echo "=== [1/2] 启动 ${PRESET} (${HF_MODEL}) Stage A + Top-128 Cache + Stage B 自蒸馏闭环 ==="
HF_MODEL="${HF_MODEL}" \
COMMIT_SPAN="${COMMIT_SPAN}" \
HEAD_TYPE="${HEAD_TYPE}" \
LA_RANK="${LA_RANK}" \
SEQ_LEN="${SEQ_LEN}" \
MAX_SEQS="${MAX_SEQS}" \
VAL_SEQS="${VAL_SEQS}" \
BATCH_SIZE_A="${BATCH_SIZE_A}" \
BATCH_SIZE_B="${BATCH_SIZE_B}" \
GRAD_ACCUM_B="${GRAD_ACCUM_B}" \
WORK_DIR="${WORK_DIR}" \
PACKED_LES_GGUF="${PACKED_LES_GGUF}" \
ATTACHED_OUT="${ATTACHED_OUT}" \
bash "${REPO_ROOT}/train/run_closed_loop.sh"

echo "=== [2/2] 训练与导出汇总 ==="
cat "${WORK_DIR}/stage_b/stage_b_metrics.json"
echo ""
ls -lh "${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf"
if [[ -n "${ATTACHED_OUT}" && -f "${ATTACHED_OUT}" ]]; then
    ls -lh "${ATTACHED_OUT}"
fi
