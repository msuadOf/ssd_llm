#!/usr/bin/env bash
# ==============================================================================
# WP3 通用参数化两阶段自蒸馏与 GGUF 无损挂载驱动器 (`train/run_closed_loop.sh`)
#
# 硬件无关设计：通过 CLI Flag 自由适配任意单卡 (T4/L4/A100/4090)、多卡 (双 4090) 或本地环境，
# 换机器或调 Batch / 精度 / 显存映射均通过命令行参数传入，无需修改脚本或提交 Git。
#
# 示例：
#   # L4 / 单张 4090:
#   bash train/run_closed_loop.sh --model allenai/OLMoE-1B-7B-0924-Instruct \
#     --batch-size-a 4 --batch-size-b 2 --seq-len 512 --device-map cuda:0
#
#   # 15GB T4:
#   bash train/run_closed_loop.sh --model allenai/OLMoE-1B-7B-0924-Instruct \
#     --batch-size-a 1 --batch-size-b 1 --grad-accum-b 4 --seq-len 256 --dtype fp16 --device-map cuda:0
#
#   # 双卡 4090 (48GB) 训 35B MoE:
#   bash train/run_closed_loop.sh --model Qwen/Qwen3.5-35B-A3B \
#     --device-map balanced --batch-size-a 2 --batch-size-b 1 --grad-accum-b 4 --rank 256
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
LR_A="${LR_A:-2e-3}"
LR_B="${LR_B:-3e-4}"
TOP_K_CACHE="${TOP_K_CACHE:-128}"
DTYPE="${DTYPE:-auto}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-0}"
WORK_DIR="${WORK_DIR:-}"
PACKED_LES_GGUF="${PACKED_LES_GGUF:-}"
ATTACHED_OUT="${ATTACHED_OUT:-}"
LOCAL_CALIB_FILE="${LOCAL_CALIB_FILE:-}"

usage() {
    cat <<'EOF'
用法: bash train/run_closed_loop.sh [选项]

模型与目录选项:
  --model <repo_or_dir>         HuggingFace 模型名或本地目录 (默认: allenai/OLMoE-1B-7B-0924)
  --work-dir <dir>              训练工作目录与检查点输出路径
  --calib-file <path>           可选本地纯文本校准语料路径 (默认自动使用 WikiText-2)
  --attach-to <base.les.gguf>   可选：训练后直接无损挂载进的基础 .les.gguf
  --attached-out <out.les.gguf> 可选：挂载后输出的带前瞻头 .les.gguf 路径

结构与训练超参数 (换卡直接传参，无需改脚本):
  --span <int>                  跨层前瞻承诺跨度 S (默认: 2)
  --head-type <mlp|linear>      前瞻头结构 (默认: mlp)
  --rank <int>                  MLP 瓶颈秩 (默认: 256)
  --seq-len <int>               校准序列长度 (默认: 1024)
  --max-seqs <int>              训练校准序列条数 (默认: 512)
  --val-seqs <int>              验证序列条数 (默认: 64)
  --epochs-a <int>              Stage A 训练轮数 (默认: 3)
  --epochs-b <int>              Stage B 训练轮数 (默认: 2)
  --batch-size-a <int>          Stage A 与 Teacher 缓存批大小 (默认: 2)
  --batch-size-b <int>          Stage B 微批大小 (默认: 1)
  --grad-accum-b <int>          Stage B 梯度累积步数 (默认: 4)
  --lr-a <float>                Stage A 学习率 (默认: 2e-3)
  --lr-b <float>                Stage B 学习率 (默认: 3e-4)
  --top-k-cache <int>           离线稀疏 Teacher 词表 Top-K (默认: 128)

硬件与显存映射选项:
  --dtype <auto|bf16|fp16|fp32> 主干精度；auto 在 SM>=8.0 用 bf16、T4(SM7.5) 用 fp16 (默认: auto)
  --device-map <spec>           HF device_map：单卡传 cuda:0，双 4090 传 balanced 或 auto (默认: auto)
  --no-grad-ckpt                关闭 Stage B 梯度检查点
  -h, --help                    打印本帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          HF_MODEL="$2"; shift 2 ;;
        --work-dir)       WORK_DIR="$2"; shift 2 ;;
        --calib-file)     LOCAL_CALIB_FILE="$2"; shift 2 ;;
        --attach-to)      PACKED_LES_GGUF="$2"; shift 2 ;;
        --attached-out)   ATTACHED_OUT="$2"; shift 2 ;;
        --span)           COMMIT_SPAN="$2"; shift 2 ;;
        --head-type)      HEAD_TYPE="$2"; shift 2 ;;
        --rank)           LA_RANK="$2"; shift 2 ;;
        --seq-len)        SEQ_LEN="$2"; shift 2 ;;
        --max-seqs)       MAX_SEQS="$2"; shift 2 ;;
        --val-seqs)       VAL_SEQS="$2"; shift 2 ;;
        --epochs-a)       STAGE_A_EPOCHS="$2"; shift 2 ;;
        --epochs-b)       STAGE_B_EPOCHS="$2"; shift 2 ;;
        --batch-size-a)   BATCH_SIZE_A="$2"; shift 2 ;;
        --batch-size-b)   BATCH_SIZE_B="$2"; shift 2 ;;
        --grad-accum-b)   GRAD_ACCUM_B="$2"; shift 2 ;;
        --lr-a)           LR_A="$2"; shift 2 ;;
        --lr-b)           LR_B="$2"; shift 2 ;;
        --top-k-cache)    TOP_K_CACHE="$2"; shift 2 ;;
        --dtype)          DTYPE="$2"; shift 2 ;;
        --device-map)     DEVICE_MAP="$2"; shift 2 ;;
        --no-grad-ckpt)   NO_GRAD_CKPT="1"; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)
            echo "未知参数: $1 (使用 --help 查看全部可用选项)" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${WORK_DIR}" ]]; then
    WORK_DIR="${REPO_ROOT}/checkpoints/wp3_commit${COMMIT_SPAN}"
fi

if [[ "${DTYPE}" == "auto" ]]; then
    DTYPE="$(python3 - <<'PY'
try:
    import torch
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        print("bf16" if cc[0] >= 8 else "fp16")
    else:
        print("fp32")
except Exception:
    print("fp32")
PY
)"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${WORK_DIR}"
CALIB_PT="${WORK_DIR}/calib_seq${SEQ_LEN}_n${MAX_SEQS}.pt"
STAGE_A_DIR="${WORK_DIR}/stage_a"
TEACHER_CACHE_DIR="${WORK_DIR}/teacher_top${TOP_K_CACHE}_seq${SEQ_LEN}_n${MAX_SEQS}"
STAGE_B_DIR="${WORK_DIR}/stage_b"

echo "======================================================================"
echo "  WP3 参数化两阶段自蒸馏闭环"
echo "  model=${HF_MODEL} | dtype=${DTYPE} | device_map=${DEVICE_MAP}"
echo "  span=${COMMIT_SPAN} | head=${HEAD_TYPE}(rank=${LA_RANK}) | seq=${SEQ_LEN} (train=${MAX_SEQS}, val=${VAL_SEQS})"
echo "  StageA: ep=${STAGE_A_EPOCHS}, bs=${BATCH_SIZE_A}, lr=${LR_A}"
echo "  StageB: ep=${STAGE_B_EPOCHS}, bs=${BATCH_SIZE_B}, accum=${GRAD_ACCUM_B}, lr=${LR_B}"
echo "======================================================================"

echo "=== [1/5] 准备校准 Token 序列 ==="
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

echo "=== [2/5] Stage A：单次前向全层并行路由蒸馏 ==="
if [[ ! -f "${STAGE_A_DIR}/stage_a.pt" ]]; then
    python3 "${REPO_ROOT}/train/train_stage_a.py" \
        --model "${HF_MODEL}" \
        --calib "${CALIB_PT}" \
        --out-dir "${STAGE_A_DIR}" \
        --span "${COMMIT_SPAN}" \
        --head-type "${HEAD_TYPE}" \
        --rank "${LA_RANK}" \
        --epochs "${STAGE_A_EPOCHS}" \
        --batch-size "${BATCH_SIZE_A}" \
        --lr "${LR_A}" \
        --dtype "${DTYPE}" \
        --device-map "${DEVICE_MAP}" \
        --trust-remote-code
else
    echo "复用已完成 Stage A 检查点: ${STAGE_A_DIR}/stage_a.pt"
fi

echo "=== [3/5] 离线缓存冻结原模型 Teacher Top-${TOP_K_CACHE} 稀疏输出分布 ==="
if [[ ! -f "${TEACHER_CACHE_DIR}/manifest.pt" ]]; then
    python3 "${REPO_ROOT}/train/cache_teacher_topk.py" \
        --model "${HF_MODEL}" \
        --calib "${CALIB_PT}" \
        --out-dir "${TEACHER_CACHE_DIR}" \
        --top-k "${TOP_K_CACHE}" \
        --batch-size "${BATCH_SIZE_A}" \
        --dtype "${DTYPE}" \
        --device-map "${DEVICE_MAP}" \
        --trust-remote-code
else
    echo "复用已有 Teacher 稀疏缓存: ${TEACHER_CACHE_DIR}/manifest.pt"
fi

echo "=== [4/5] Stage B：端到端 Commit-${COMMIT_SPAN} 输出分布自蒸馏 ==="
STAGE_B_EXTRA=()
if [[ "${NO_GRAD_CKPT}" == "1" ]]; then
    STAGE_B_EXTRA+=(--no-grad-ckpt)
fi
python3 "${REPO_ROOT}/train/train_stage_b.py" \
    --model "${HF_MODEL}" \
    --stage-a-ckpt "${STAGE_A_DIR}/stage_a.pt" \
    --teacher-cache "${TEACHER_CACHE_DIR}" \
    --out-dir "${STAGE_B_DIR}" \
    --epochs "${STAGE_B_EPOCHS}" \
    --batch-size "${BATCH_SIZE_B}" \
    --grad-accum "${GRAD_ACCUM_B}" \
    --lr "${LR_B}" \
    --dtype "${DTYPE}" \
    --device-map "${DEVICE_MAP}" \
    --trust-remote-code \
    "${STAGE_B_EXTRA[@]}"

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
