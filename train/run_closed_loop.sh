#!/usr/bin/env bash
# ==============================================================================
# WP3 端到端两阶段自蒸馏与 GGUF 无损挂载闭环驱动脚本 (`train/run_closed_loop.sh`)
#
# 支持在远程 Linux GPU 服务器 (/data2 / RTX 4090) 或 Google Colab (L4 / A100) 一键跑通：
#   1) extract_calib.py     : 抽取并打包 WikiText-2 / 自定义语料校准块
#   2) train_stage_a.py     : Stage A 单次前向全层并行路由 KL + Top-k 蒸馏 -> stage_a.pt & la_stage_a.gguf
#   3) cache_teacher_topk.py: 离线缓存冻结原模型输出 Top-128 稀疏概率与基准 Teacher PPL
#   4) train_stage_b.py     : Stage B 承诺路由 (Commit-S) 端到端自蒸馏功能补偿 -> stage_b.pt & la.gguf
#   5) export_la_gguf.py    : (若提供 PACKED_LES_GGUF) 无损 attach 至 .les.gguf 产出 *_commitS.les.gguf
#
# 用法示例：
#   # 1. 先在 OLMoE-1B-7B 上快速跑通全闭环验证：
#   HF_MODEL=allenai/OLMoE-1B-7B-0924 WORK_DIR=/tmp/wp3_olmoe bash train/run_closed_loop.sh
#
#   # 2. 在 4090 / Colab A100 上训练 Qwen3.6-35B-A3B 并直接拼入已有 19GiB .les.gguf：
#   HF_MODEL=Qwen/Qwen3.5-35B-A3B \
#   PACKED_LES_GGUF=/content/Qwen3.6-35B-A3B-q4k.les.gguf \
#   ATTACHED_OUT=/content/drive/MyDrive/ssd_llm/models/Qwen3.6-35B-A3B-q4k-commit2.les.gguf \
#   WORK_DIR=/content/drive/MyDrive/ssd_llm/checkpoints/qwen36_commit2 \
#   bash train/run_closed_loop.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HF_MODEL="${HF_MODEL:-allenai/OLMoE-1B-7B-0924}"
COMMIT_SPAN="${COMMIT_SPAN:-2}"
HEAD_TYPE="${HEAD_TYPE:-mlp}"
LA_RANK="${LA_RANK:-256}"
SEQ_LEN="${SEQ_LEN:-1024}"
MAX_SEQS="${MAX_SEQS:-512}"
VAL_SEQS="${VAL_SEQS:-64}"
STAGE_A_EPOCHS="${STAGE_A_EPOCHS:-3}"
STAGE_B_EPOCHS="${STAGE_B_EPOCHS:-2}"
BATCH_SIZE_A="${BATCH_SIZE_A:-2}"
BATCH_SIZE_B="${BATCH_SIZE_B:-1}"
GRAD_ACCUM_B="${GRAD_ACCUM_B:-4}"
DTYPE="${DTYPE:-bf16}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/checkpoints/wp3_commit${COMMIT_SPAN}}"
PACKED_LES_GGUF="${PACKED_LES_GGUF:-}"
ATTACHED_OUT="${ATTACHED_OUT:-}"
LOCAL_CALIB_FILE="${LOCAL_CALIB_FILE:-}"

mkdir -p "${WORK_DIR}"
CALIB_PT="${WORK_DIR}/calib_seq${SEQ_LEN}.pt"
STAGE_A_DIR="${WORK_DIR}/stage_a"
TEACHER_CACHE_DIR="${WORK_DIR}/teacher_top128"
STAGE_B_DIR="${WORK_DIR}/stage_b"

echo "=== [1/5] 准备校准 Token 序列 (${HF_MODEL}, seq_len=${SEQ_LEN}, max_seqs=${MAX_SEQS}) ==="
if [[ ! -f "${CALIB_PT}" ]]; then
    EXTRA_CALIB=()
    if [[ -n "${LOCAL_CALIB_FILE}" ]]; then
        EXTRA_CALIB+=(--local-file "${LOCAL_CALIB_FILE}")
    fi
    python3 "${REPO_ROOT}/train/extract_calib.py" \
        --model "${HF_MODEL}" \
        --seq-len "${SEQ_LEN}" \
        --max-seqs "${MAX_SEQS}" \
        --val-seqs "${VAL_SEQS}" \
        --trust-remote-code \
        "${EXTRA_CALIB[@]}" \
        --out "${CALIB_PT}"
else
    echo "复用已有校准包: ${CALIB_PT}"
fi

echo "=== [2/5] Stage A：单次前向全层并行路由 KL + Top-k 蒸馏 (span=${COMMIT_SPAN}, head=${HEAD_TYPE}, rank=${LA_RANK}) ==="
python3 "${REPO_ROOT}/train/train_stage_a.py" \
    --model "${HF_MODEL}" \
    --calib "${CALIB_PT}" \
    --out-dir "${STAGE_A_DIR}" \
    --span "${COMMIT_SPAN}" \
    --head-type "${HEAD_TYPE}" \
    --rank "${LA_RANK}" \
    --epochs "${STAGE_A_EPOCHS}" \
    --batch-size "${BATCH_SIZE_A}" \
    --dtype "${DTYPE}" \
    --trust-remote-code

echo "=== [3/5] 离线缓存冻结原模型 Teacher Top-128 稀疏输出分布 ==="
if [[ ! -f "${TEACHER_CACHE_DIR}/manifest.pt" ]]; then
    python3 "${REPO_ROOT}/train/cache_teacher_topk.py" \
        --model "${HF_MODEL}" \
        --calib "${CALIB_PT}" \
        --out-dir "${TEACHER_CACHE_DIR}" \
        --top-k 128 \
        --batch-size "${BATCH_SIZE_A}" \
        --dtype "${DTYPE}" \
        --trust-remote-code
else
    echo "复用已有 Teacher Top-128 稀疏缓存: ${TEACHER_CACHE_DIR}/manifest.pt"
fi

echo "=== [4/5] Stage B：端到端 Commit-${COMMIT_SPAN} 输出分布自蒸馏功能补偿训练 ==="
python3 "${REPO_ROOT}/train/train_stage_b.py" \
    --model "${HF_MODEL}" \
    --stage-a-ckpt "${STAGE_A_DIR}/stage_a.pt" \
    --teacher-cache "${TEACHER_CACHE_DIR}" \
    --out-dir "${STAGE_B_DIR}" \
    --epochs "${STAGE_B_EPOCHS}" \
    --batch-size "${BATCH_SIZE_B}" \
    --grad-accum "${GRAD_ACCUM_B}" \
    --dtype "${DTYPE}" \
    --trust-remote-code

echo "=== [5/5] 导出通用 la.gguf 并可选无损挂载至 .les.gguf ==="
EXPORT_ARGS=(
    --ckpt "${STAGE_B_DIR}/stage_b.pt"
    --out "${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf"
    --dtype f32
)
if [[ -n "${PACKED_LES_GGUF}" && -n "${ATTACHED_OUT}" ]]; then
    EXPORT_ARGS+=(--attach-to "${PACKED_LES_GGUF}" --attached-out "${ATTACHED_OUT}" --replace-predictor)
fi
python3 "${REPO_ROOT}/train/export_la_gguf.py" "${EXPORT_ARGS[@]}"

echo ""
echo "WP3 全闭环完成！核心产物："
echo "  - Stage A 指标: ${STAGE_A_DIR}/stage_a_metrics.json"
echo "  - Stage B 指标: ${STAGE_B_DIR}/stage_b_metrics.json"
echo "  - 通用前瞻头包: ${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf"
if [[ -n "${ATTACHED_OUT}" ]]; then
    echo "  - 已挂载模型  : ${ATTACHED_OUT}"
fi
