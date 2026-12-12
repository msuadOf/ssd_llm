#!/usr/bin/env bash
# ==============================================================================
# 通用参数化 MoE 端到端闭环验证脚本 (`scripts/poc_olmoe_e2e.sh`)
#
# 硬件与机器无关设计：无论是 Colab T4 / L4 / A100、单卡/双卡 RTX 4090 Linux 服务器还是 macOS Metal，
# 所有硬件差异、训练 Batch、精度、显存映射与评测开关均通过命令行 Flag 传入，无需修改脚本或提交 Git。
#
# 典型用法示例：
#   1) Colab L4 / 单张 4090 (24GB):
#      bash scripts/poc_olmoe_e2e.sh --batch-size-a 4 --batch-size-b 2 --seq-len 512 --device-map cuda:0
#
#   2) Colab T4 高内存版 (15GB 显存):
#      bash scripts/poc_olmoe_e2e.sh --batch-size-a 1 --batch-size-b 1 --grad-accum-b 4 --seq-len 256 --dtype fp16 --device-map cuda:0
#
#   3) 双卡 4090 机械硬盘服务器 (仅跑训练 + 对话 + PPL，跳过本地云盘门禁与 SSD O_DIRECT 测速):
#      bash scripts/poc_olmoe_e2e.sh --no-cloud --skip-speed-bench --device-map balanced --tensor-split 1,1 \
#        --batch-size-a 8 --batch-size-b 4 --build-jobs 16 --work-dir /path/to/workdir
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

POC_MODE="${POC_MODE:-all}"
POC_SYNC_TAG="${POC_SYNC_TAG:-olmoe_1b7b_commit2}"
JOIN_WAIT_SEC="${JOIN_WAIT_SEC:-3600}"

HF_MODEL="${HF_MODEL:-allenai/OLMoE-1B-7B-0924-Instruct}"
COMMIT_SPAN="${COMMIT_SPAN:-2}"
HEAD_TYPE="${HEAD_TYPE:-mlp}"
LA_RANK="${LA_RANK:-128}"
SEQ_LEN="${SEQ_LEN:-512}"
MAX_SEQS="${MAX_SEQS:-256}"
VAL_SEQS="${VAL_SEQS:-32}"
STAGE_A_EPOCHS="${STAGE_A_EPOCHS:-4}"
STAGE_B_EPOCHS="${STAGE_B_EPOCHS:-2}"
BATCH_SIZE_A="${BATCH_SIZE_A:-4}"
BATCH_SIZE_B="${BATCH_SIZE_B:-2}"
GRAD_ACCUM_B="${GRAD_ACCUM_B:-2}"
LR_A="${LR_A:-2e-3}"
LR_B="${LR_B:-3e-4}"

BACKEND="${BACKEND:-auto}"
CUDA_ARCH="${CUDA_ARCH:-native}"
BUILD_DIR="${BUILD_DIR:-}"
BUILD_JOBS="${BUILD_JOBS:-}"
DTYPE="${DTYPE:-auto}"
DEVICE_MAP="${DEVICE_MAP:-cuda:0}"
NGL="${NGL:-999}"
TENSOR_SPLIT="${TENSOR_SPLIT:-}"
MAIN_GPU="${MAIN_GPU:-}"

SLOT_BANK="${SLOT_BANK:-64}"
PASSIVE_WINDOW="${PASSIVE_WINDOW:-24}"
COMMIT_WINDOW="${COMMIT_WINDOW:-16}"
LOOKAHEAD_DEPTH="${LOOKAHEAD_DEPTH:-8}"
SKEW_WINDOWS="${SKEW_WINDOWS:-0:23,1:23}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"

USE_DIRECT_IO=1
RUN_SPEED_BENCH=1
RUN_PPL_CHECK="${RUN_PPL_CHECK:-1}"
RUN_DIALOGUE_CHECK=1
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
ALLOW_LOCAL_ONLY="${ALLOW_LOCAL_ONLY:-0}"

FAST_ROOT="${FAST_ROOT:-}"
RCLONE_REMOTE="${SSD_LLM_RCLONE_REMOTE:-gdrive:ssd_llm}"
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"

usage() {
    cat <<'EOF'
用法: bash scripts/poc_olmoe_e2e.sh [选项]

阶段与路径选项:
  --mode <all|train_only|eval_only|bench_and_join> 运行阶段 (默认: all)
  --hf-model <repo_or_dir>      HuggingFace 模型名或本地目录 (默认: allenai/OLMoE-1B-7B-0924-Instruct)
  --work-dir <dir>              本地工作目录 (Colab 默认 /content/poc_olmoe，其它默认仓库 checkpoints/poc_olmoe)
  --sync-tag <tag>              云盘检查点子目录名 (默认: olmoe_1b7b_commit2)
  --drive-root <dir>            挂载云盘根目录 (默认: /content/drive/MyDrive/ssd_llm)
  --rclone-remote <remote:dir>  rclone 云盘路径 (默认: gdrive:ssd_llm)
  --no-cloud                    跳过云盘强门禁与云盘同步 (在自有持久化 Linux 服务器或本机运行时使用)

硬件、编译与多卡选项 (换 T4 / L4 / 单双 4090 直接传参):
  --backend <auto|cuda|metal|cpu> 计算后端 (默认: auto)
  --cuda-arch <arch>            CMAKE_CUDA_ARCHITECTURES，如 native / 75 / 86 / 89 (默认: native)
  --build-dir <dir>             CMake 构建目录
  --build-jobs <int>            编译并发线程数 (Linux CUDA 默认上限 6 防小内存容器 OOM；大服务器可传 16/32)
  --dtype <auto|bf16|fp16|fp32> 训练主干精度；auto 自动识别 SM>=8.0 用 bf16、T4 用 fp16 (默认: auto)
  --device-map <spec>           PyTorch device_map：单卡 cuda:0，双卡 4090 传 balanced 或 auto (默认: cuda:0)
  --ngl <int>                   llama.cpp GPU 卸载层数 (默认: 999)
  --tensor-split <split>        多卡推理显存切分比例，如双 4090 传 1,1
  --main-gpu <idx>              主 GPU 索引

自蒸馏训练超参数:
  --span <int>                  跨层承诺跨度 S (默认: 2)
  --head-type <mlp|linear>      前瞻头类型 (默认: mlp)
  --rank <int>                  前瞻头 MLP 秩 (默认: 128)
  --seq-len <int>               校准序列长度 (默认: 512；15GB T4 建议传 256)
  --max-seqs <int>              训练序列条数 (默认: 256)
  --val-seqs <int>              验证序列条数 (默认: 32)
  --epochs-a <int>              Stage A 轮数 (默认: 4)
  --epochs-b <int>              Stage B 轮数 (默认: 2)
  --batch-size-a <int>          Stage A / Teacher 缓存批大小 (默认: 4；15GB T4 传 1)
  --batch-size-b <int>          Stage B 微批大小 (默认: 2；15GB T4 传 1)
  --grad-accum-b <int>          Stage B 梯度累积步数 (默认: 2；15GB T4 传 4)
  --lr-a <float>                Stage A 学习率 (默认: 2e-3)
  --lr-b <float>                Stage B 学习率 (默认: 3e-4)
  --force-retrain               忽略云盘已有 la_commitS.gguf 强制重训

推理与流式测速参数:
  --slot-bank <int>             专家槽位池大小 (默认: 64)
  --window <int>                纯被动缓存 B1 每层窗口槽数 (默认: 24)
  --commit-window <int>         前瞻模式 B2/Ours 每层常驻窗口槽数 (默认: 16)
  --lookahead <int>             前瞻预取槽数 (默认: 8)
  --skew-windows <spec>         非均匀首层倾斜窗口配置 (默认: 0:23,1:23)
  --io-threads <int>            SSD 异步预取线程数 (默认: 4)
  --n-predict <int>             测速解码生成 Token 数 (默认: 128)
  --no-direct-io                禁用 --direct-io (在不支持 O_DIRECT 的文件系统上测试时使用)
  --skip-speed-bench            跳过 SSD 流式测速阶段 (例如在机械硬盘 GPU 服务器上仅跑训练+质量验证)
  --skip-ppl                    跳过 WikiText-2 PPL 评测
  --skip-dialogue               跳过 3 题对话盲测
  -h, --help                    显示本帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)             POC_MODE="$2"; shift 2 ;;
        --hf-model)         HF_MODEL="$2"; shift 2 ;;
        --work-dir)         FAST_ROOT="$2"; shift 2 ;;
        --sync-tag)         POC_SYNC_TAG="$2"; shift 2 ;;
        --drive-root)       DRIVE_ROOT="$2"; shift 2 ;;
        --rclone-remote)    RCLONE_REMOTE="$2"; shift 2 ;;
        --no-cloud)         ALLOW_LOCAL_ONLY="1"; shift ;;
        --backend)          BACKEND="$2"; shift 2 ;;
        --cuda-arch)        CUDA_ARCH="$2"; shift 2 ;;
        --build-dir)        BUILD_DIR="$2"; shift 2 ;;
        --build-jobs)       BUILD_JOBS="$2"; shift 2 ;;
        --dtype)            DTYPE="$2"; shift 2 ;;
        --device-map)       DEVICE_MAP="$2"; shift 2 ;;
        --ngl)              NGL="$2"; shift 2 ;;
        --tensor-split)     TENSOR_SPLIT="$2"; shift 2 ;;
        --main-gpu)         MAIN_GPU="$2"; shift 2 ;;
        --span)             COMMIT_SPAN="$2"; shift 2 ;;
        --head-type)        HEAD_TYPE="$2"; shift 2 ;;
        --rank)             LA_RANK="$2"; shift 2 ;;
        --seq-len)          SEQ_LEN="$2"; shift 2 ;;
        --max-seqs)         MAX_SEQS="$2"; shift 2 ;;
        --val-seqs)         VAL_SEQS="$2"; shift 2 ;;
        --epochs-a)         STAGE_A_EPOCHS="$2"; shift 2 ;;
        --epochs-b)         STAGE_B_EPOCHS="$2"; shift 2 ;;
        --batch-size-a)     BATCH_SIZE_A="$2"; shift 2 ;;
        --batch-size-b)     BATCH_SIZE_B="$2"; shift 2 ;;
        --grad-accum-b)     GRAD_ACCUM_B="$2"; shift 2 ;;
        --lr-a)             LR_A="$2"; shift 2 ;;
        --lr-b)             LR_B="$2"; shift 2 ;;
        --force-retrain)    FORCE_RETRAIN="1"; shift ;;
        --slot-bank)        SLOT_BANK="$2"; shift 2 ;;
        --window)           PASSIVE_WINDOW="$2"; shift 2 ;;
        --commit-window)    COMMIT_WINDOW="$2"; shift 2 ;;
        --lookahead)        LOOKAHEAD_DEPTH="$2"; shift 2 ;;
        --skew-windows)     SKEW_WINDOWS="$2"; shift 2 ;;
        --io-threads)       IO_THREADS="$2"; shift 2 ;;
        --n-predict)        N_PREDICT="$2"; shift 2 ;;
        --no-direct-io)     USE_DIRECT_IO=0; shift ;;
        --skip-speed-bench) RUN_SPEED_BENCH=0; shift ;;
        --skip-ppl)         RUN_PPL_CHECK="0"; shift ;;
        --skip-dialogue)    RUN_DIALOGUE_CHECK=0; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)
            echo "未知参数: $1 (使用 --help 查看全部参数)" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${FAST_ROOT}" ]]; then
    if [[ -d "/content" && -w "/content" ]]; then
        FAST_ROOT="/content/poc_olmoe"
    else
        FAST_ROOT="${REPO_ROOT}/checkpoints/poc_olmoe"
    fi
fi

if [[ "${BACKEND}" == "auto" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        BACKEND="metal"
    else
        BACKEND="cuda"
    fi
fi

case "${BACKEND}" in
    metal)
        BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
        CMAKE_GPU_ARGS=(-DGGML_METAL=ON)
        N_JOBS="${BUILD_JOBS:-$(sysctl -n hw.logicalcpu)}"
        ALLOW_LOCAL_ONLY="1"
        ;;
    cuda)
        BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
        CMAKE_GPU_ARGS=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
        RAW_CORES="$(nproc)"
        N_JOBS="${BUILD_JOBS:-$(( RAW_CORES > 6 ? 6 : RAW_CORES ))}"
        ;;
    cpu)
        BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cpu}"
        CMAKE_GPU_ARGS=()
        N_JOBS="${BUILD_JOBS:-4}"
        ;;
    *)
        echo "不支持的 --backend: ${BACKEND}" >&2
        exit 1
        ;;
esac

if [[ "${DTYPE}" == "auto" ]]; then
    if [[ "${BACKEND}" == "cuda" ]]; then
        DTYPE="$(python3 - <<'PY'
try:
    import torch
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    print("bf16" if cc[0] >= 8 else "fp16")
except Exception:
    print("fp16")
PY
)"
    else
        DTYPE="fp32"
    fi
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_SLUG="$(basename "${HF_MODEL}" | tr '[:upper:]/ ' '[:lower:]__')"
OUT_DIR="${FAST_ROOT}/results_${STAMP}"
WORK_DIR="${FAST_ROOT}/train_commit${COMMIT_SPAN}"
HF_SNAP_DIR="${FAST_ROOT}/hf_${MODEL_SLUG}"
BASE_LES="${FAST_ROOT}/${MODEL_SLUG}-q4k.les.gguf"
COMMIT_LES="${FAST_ROOT}/${MODEL_SLUG}-q4k-commit${COMMIT_SPAN}.les.gguf"
LA_GGUF="${WORK_DIR}/la_commit${COMMIT_SPAN}.gguf"

mkdir -p "${FAST_ROOT}" "${OUT_DIR}" "${WORK_DIR}/stage_a" "${WORK_DIR}/stage_b"

PREFLIGHT_ARGS=(
    --drive-root "${DRIVE_ROOT}"
    --rclone-remote "${RCLONE_REMOTE}"
    --fast-dir "${FAST_ROOT}"
)
if [[ "${BACKEND}" == "cuda" ]]; then
    PREFLIGHT_ARGS+=(--require-gpu)
fi
if [[ "${ALLOW_LOCAL_ONLY}" == "1" ]]; then
    PREFLIGHT_ARGS+=(--allow-local-only)
fi

python3 "${REPO_ROOT}/scripts/colab_preflight.py" "${PREFLIGHT_ARGS[@]}"

is_drive_mounted() {
    [[ "${ALLOW_LOCAL_ONLY}" != "1" && -d "$(dirname "${DRIVE_ROOT}")" && -w "$(dirname "${DRIVE_ROOT}")" ]]
}

has_rclone_gdrive() {
    [[ "${ALLOW_LOCAL_ONLY}" != "1" ]] || return 1
    local prefix="${RCLONE_REMOTE%%:*}:"
    command -v rclone >/dev/null 2>&1 && rclone listremotes 2>/dev/null | grep -q "^${prefix}$"
}

cloud_save_file() {
    local src="$1"
    local rel_dst="$2"
    if [[ "${ALLOW_LOCAL_ONLY}" == "1" ]]; then
        return 0
    fi
    if is_drive_mounted; then
        local dst="${DRIVE_ROOT}/${rel_dst}"
        mkdir -p "$(dirname "${dst}")"
        cp -f "${src}" "${dst}.part"
        mv -f "${dst}.part" "${dst}"
        [[ "$(wc -c < "${dst}")" -eq "$(wc -c < "${src}")" ]]
    elif has_rclone_gdrive; then
        rclone copyto -P "${src}" "${RCLONE_REMOTE}/${rel_dst}"
    else
        echo "[错误] 云盘通道不可用，无法持久化 ${src} -> ${rel_dst}" >&2
        exit 1
    fi
}

cloud_pull_file_if_exists() {
    local rel_src="$1"
    local dst="$2"
    if [[ "${ALLOW_LOCAL_ONLY}" == "1" ]]; then
        return 1
    fi
    if is_drive_mounted && [[ -f "${DRIVE_ROOT}/${rel_src}" ]]; then
        mkdir -p "$(dirname "${dst}")"
        cp -f "${DRIVE_ROOT}/${rel_src}" "${dst}.part"
        mv -f "${dst}.part" "${dst}"
        return 0
    elif has_rclone_gdrive; then
        local fname
        fname="$(basename "${rel_src}")"
        local rdir
        rdir="$(dirname "${rel_src}")"
        if rclone lsf "${RCLONE_REMOTE}/${rdir}" 2>/dev/null | grep -qx "${fname}"; then
            mkdir -p "$(dirname "${dst}")"
            rclone copyto -P "${RCLONE_REMOTE}/${rel_src}" "${dst}.part"
            mv -f "${dst}.part" "${dst}"
            return 0
        fi
    fi
    return 1
}

download_hf_snapshot() {
    if [[ -d "${HF_MODEL}" && -f "${HF_MODEL}/config.json" ]]; then
        HF_SNAP_DIR="${HF_MODEL}"
        echo "直接使用本地模型目录: ${HF_SNAP_DIR}"
        return 0
    fi
    echo ""
    echo "=== 准备 HuggingFace 权重 (${HF_MODEL}) ==="
    python3 -m pip install -q -U "huggingface_hub" "datasets" "transformers" "accelerate" "safetensors" "sentencepiece"
    python3 - "${HF_MODEL}" "${HF_SNAP_DIR}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
p = Path(local_dir)
if not (p / "config.json").exists():
    print(f"正在拉取 {repo_id} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
    )
else:
    print(f"复用本地 HF 权重目录: {local_dir}", flush=True)
PY
}

LLAMA_GPU_CLI=("-ngl" "${NGL}")
if [[ -n "${TENSOR_SPLIT}" ]]; then
    LLAMA_GPU_CLI+=("--tensor-split" "${TENSOR_SPLIT}")
fi
if [[ -n "${MAIN_GPU}" ]]; then
    LLAMA_GPU_CLI+=("--main-gpu" "${MAIN_GPU}")
fi

echo "======================================================================"
echo "  SSD-LLM 参数化端到端验证 (mode=${POC_MODE}, backend=${BACKEND})"
echo "  model=${HF_MODEL} | dtype=${DTYPE} | device_map=${DEVICE_MAP} | build_jobs=${N_JOBS}"
echo "  batch_a=${BATCH_SIZE_A} | batch_b=${BATCH_SIZE_B} (accum=${GRAD_ACCUM_B}) | seq_len=${SEQ_LEN}"
echo "  slots: bank=${SLOT_BANK}, passive_win=${PASSIVE_WINDOW}, commit=${COMMIT_WINDOW}+${LOOKAHEAD_DEPTH}"
echo "======================================================================"

run_training_cli() {
    local attach_base="${1:-}"
    local attach_out="${2:-}"
    local -a tr_args=(
        --model "${HF_SNAP_DIR}"
        --work-dir "${WORK_DIR}"
        --span "${COMMIT_SPAN}"
        --head-type "${HEAD_TYPE}"
        --rank "${LA_RANK}"
        --seq-len "${SEQ_LEN}"
        --max-seqs "${MAX_SEQS}"
        --val-seqs "${VAL_SEQS}"
        --epochs-a "${STAGE_A_EPOCHS}"
        --epochs-b "${STAGE_B_EPOCHS}"
        --batch-size-a "${BATCH_SIZE_A}"
        --batch-size-b "${BATCH_SIZE_B}"
        --grad-accum-b "${GRAD_ACCUM_B}"
        --lr-a "${LR_A}"
        --lr-b "${LR_B}"
        --dtype "${DTYPE}"
        --device-map "${DEVICE_MAP}"
    )
    if [[ -n "${attach_base}" && -n "${attach_out}" ]]; then
        tr_args+=(--attach-to "${attach_base}" --attached-out "${attach_out}")
    fi
    bash "${REPO_ROOT}/train/run_closed_loop.sh" "${tr_args[@]}"
    rm -rf "${WORK_DIR}"/teacher_top*/teacher_topk_shard_*.pt 2>/dev/null || true
}

if [[ "${POC_MODE}" == "train_only" ]]; then
    if [[ "${FORCE_RETRAIN}" != "1" ]] && cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf" "${LA_GGUF}"; then
        echo "[复用云盘产物] 已恢复 ${LA_GGUF}"
    else
        download_hf_snapshot
        run_training_cli "" ""
        cloud_save_file "${LA_GGUF}" "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf"
        [[ -f "${WORK_DIR}/stage_a/stage_a_metrics.json" ]] && cloud_save_file "${WORK_DIR}/stage_a/stage_a_metrics.json" "checkpoints/${POC_SYNC_TAG}/stage_a_metrics.json"
        [[ -f "${WORK_DIR}/stage_b/stage_b_metrics.json" ]] && cloud_save_file "${WORK_DIR}/stage_b/stage_b_metrics.json" "checkpoints/${POC_SYNC_TAG}/stage_b_metrics.json"
    fi

    python3 - "${LA_GGUF}" "${WORK_DIR}/READY.json" "${HF_MODEL}" "${COMMIT_SPAN}" "${LA_RANK}" "${STAMP}" <<'PY'
import hashlib, json, sys
from pathlib import Path
la_path, ready_path, hf_model, span, rank, stamp = sys.argv[1:]
h = hashlib.sha256(Path(la_path).read_bytes()).hexdigest()
Path(ready_path).write_text(json.dumps({
    "status": "ready", "timestamp": stamp, "hf_model": hf_model,
    "commit_span": int(span), "la_rank": int(rank),
    "la_filename": Path(la_path).name, "la_bytes": Path(la_path).stat().st_size, "sha256": h,
}, indent=2), encoding="utf-8")
PY
    cloud_save_file "${WORK_DIR}/READY.json" "checkpoints/${POC_SYNC_TAG}/READY.json"
    [[ -f "${WORK_DIR}/stage_b/stage_b_metrics.json" ]] && cat "${WORK_DIR}/stage_b/stage_b_metrics.json"
    exit 0
fi

# [1/5] C++ 编译或云盘二进制恢复
echo ""
echo "=== [1/5] 准备 C++ 推理与量化引擎 (${BUILD_DIR}) ==="
BIN_TARGETS=(llama-quantize llama-completion llama-perplexity)
if [[ ! -x "${BUILD_DIR}/bin/llama-completion" || ! -x "${BUILD_DIR}/bin/llama-quantize" || ! -x "${BUILD_DIR}/bin/llama-perplexity" ]]; then
    if [[ "${BACKEND}" == "cuda" && "${ALLOW_LOCAL_ONLY}" != "1" ]] && python3 "${REPO_ROOT}/scripts/colab_bin_cache.py" restore \
        --repo-dir "${REPO_ROOT}" --build-dir "${BUILD_DIR}" \
        --drive-root "${DRIVE_ROOT}" --rclone-remote "${RCLONE_REMOTE}" \
        --targets "${BIN_TARGETS[@]}"; then
        echo "已从云盘 bin_cache 恢复预编译二进制"
    else
        cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
            "${CMAKE_GPU_ARGS[@]}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF \
            -DLLAMA_BUILD_SERVER=OFF \
            -DLLAMA_BUILD_UI=OFF
        cmake --build "${BUILD_DIR}" --target "${BIN_TARGETS[@]}" -j "${N_JOBS}"
        if [[ "${BACKEND}" == "cuda" && "${ALLOW_LOCAL_ONLY}" != "1" ]]; then
            python3 "${REPO_ROOT}/scripts/colab_bin_cache.py" save \
                --repo-dir "${REPO_ROOT}" --build-dir "${BUILD_DIR}" \
                --drive-root "${DRIVE_ROOT}" --rclone-remote "${RCLONE_REMOTE}" \
                --targets "${BIN_TARGETS[@]}"
        fi
    fi
fi

# [2/5] 构建或拉取 16 KiB 对齐基础 .les.gguf
echo ""
echo "=== [2/5] 准备 16 KiB 对齐基础 .les.gguf (${BASE_LES}) ==="
python3 -m pip install -q -U "huggingface_hub" "datasets" "transformers" "accelerate" "safetensors" "sentencepiece"

if [[ ! -f "${BASE_LES}" ]]; then
    cloud_pull_file_if_exists "models/$(basename "${BASE_LES}")" "${BASE_LES}" || true
fi

if [[ ! -f "${BASE_LES}" ]]; then
    download_hf_snapshot
    F16_TMP="${FAST_ROOT}/${MODEL_SLUG}_f16_tmp.gguf"
    Q4_PLAIN="${FAST_ROOT}/${MODEL_SLUG}_q4k_plain_tmp.gguf"
    python3 "${REPO_ROOT}/convert_hf_to_gguf.py" "${HF_SNAP_DIR}" --outtype f16 --outfile "${F16_TMP}"
    "${BUILD_DIR}/bin/llama-quantize" \
        --allow-requantize \
        --leave-output-tensor \
        --tensor-type ffn_gate_exps=q4_k \
        --tensor-type ffn_up_exps=q4_k \
        --tensor-type ffn_down_exps=q4_k \
        --tensor-type ffn_gate_up_exps=q4_k \
        "${F16_TMP}" "${Q4_PLAIN}" Q4_K_M
    rm -f "${F16_TMP}"

    python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" pack \
        --model "${Q4_PLAIN}" --out "${BASE_LES}" --align 16384 --force
    python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" verify \
        --model "${Q4_PLAIN}" --packed "${BASE_LES}"
    rm -f "${Q4_PLAIN}"
    cloud_save_file "${BASE_LES}" "models/$(basename "${BASE_LES}")"
fi

WT2_TXT="${FAST_ROOT}/wikitext2_test.txt"
prepare_wt2() {
    if [[ ! -f "${WT2_TXT}" ]]; then
        python3 - "${WT2_TXT}" <<'PY'
import sys
from pathlib import Path
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
Path(sys.argv[1]).write_text("\n".join(x["text"] for x in ds if x.get("text")), encoding="utf-8")
PY
    fi
}

run_ppl() {
    local tag="$1"
    local mpath="$2"
    shift 2
    local logf="${OUT_DIR}/ppl_${tag}.log"
    local -a e_args=()
    local -a c_args=()
    for item in "$@"; do
        if [[ "${item}" == --* ]]; then
            c_args+=("${item}")
        else
            e_args+=("${item}")
        fi
    done
    env "${e_args[@]}" "${BUILD_DIR}/bin/llama-perplexity" \
        -m "${mpath}" "${LLAMA_GPU_CLI[@]}" "${c_args[@]}" -f "${WT2_TXT}" -c 512 --chunks 40 2>&1 | tee "${logf}" | tail -n 5
}

BENCH_PROMPT="Explain step by step how modern sparse Mixture-of-Experts language models route tokens across specialized FFN experts and how asynchronous NVMe SSD prefetching hides flash read latency during autoregressive decoding."

run_speed_case() {
    local label="$1"
    local mpath="$2"
    local bank="$3"
    local win="$4"
    local la_depth="$5"
    shift 5 || true

    local -a env_args=(
        "LLAMA_MOE_F_NOCACHE=1"
        "LLAMA_MOE_IO_THREADS=${IO_THREADS}"
        "LLAMA_MOE_PROFILE_STAGES=1"
        "LLAMA_MOE_PROFILE_CSV=${OUT_DIR}/${label}_stages.csv"
    )
    local -a cli_args=("${LLAMA_GPU_CLI[@]}")
    if [[ "${USE_DIRECT_IO}" == "1" ]]; then
        cli_args+=("--direct-io")
    fi
    if [[ "${bank}" -gt 0 ]]; then
        cli_args+=("--moe-slot-bank" "${bank}")
        env_args+=("LLAMA_MOE_DECODE_WINDOW=${win}")
        if [[ "${la_depth}" -le 0 ]]; then
            env_args+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=0" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=0")
        else
            env_args+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=1" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=${la_depth}")
        fi
    fi
    for item in "$@"; do
        if [[ "${item}" == --* ]]; then
            cli_args+=("${item}")
        else
            env_args+=("${item}")
        fi
    done

    echo ""
    echo ">>> 测速 [${label}] bank=${bank} win=${win} la=${la_depth} extra=$*"
    env "${env_args[@]}" "${BUILD_DIR}/bin/llama-completion" \
        -m "${mpath}" --no-jinja -no-cnv \
        "${cli_args[@]}" \
        -c 2048 -n "${N_PREDICT}" --temp 0 --seed 42 \
        -p "${BENCH_PROMPT}" 2>&1 | tee "${OUT_DIR}/${label}.log" | grep -E "\[les\]|eval time"
}

# [3/5 & 4/5] 自蒸馏与 attach
BASELINES_PRE_RAN=0
if [[ "${POC_MODE}" == "bench_and_join" ]]; then
    if [[ "${RUN_PPL_CHECK}" == "1" ]]; then
        prepare_wt2
        run_ppl "native" "${BASE_LES}"
        run_ppl "untrained_commit2" "${BASE_LES}" "LLAMA_MOE_COMMIT_SPAN=${COMMIT_SPAN}" LLAMA_MOE_COMMIT_PREFILL=1
    fi
    if [[ "${RUN_SPEED_BENCH}" == "1" ]]; then
        run_speed_case "00_G0_Full_VRAM"   "${BASE_LES}" 0            0                  0
        run_speed_case "01_B0_No_Window"   "${BASE_LES}" "${SLOT_BANK}" 0                0
        run_speed_case "02_B1_Passive"     "${BASE_LES}" "${SLOT_BANK}" "${PASSIVE_WINDOW}" 0
        run_speed_case "03_B2_Spec1"       "${BASE_LES}" "${SLOT_BANK}" "${COMMIT_WINDOW}"  "${LOOKAHEAD_DEPTH}"
    fi
    BASELINES_PRE_RAN=1

    JOINED_OK=0
    DEADLINE=$(( $(date +%s) + JOIN_WAIT_SEC ))
    while [[ $(date +%s) -lt ${DEADLINE} ]]; do
        if cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/READY.json" "${WORK_DIR}/READY.json"; then
            cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf" "${LA_GGUF}"
            cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/stage_a_metrics.json" "${WORK_DIR}/stage_a/stage_a_metrics.json" || true
            cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/stage_b_metrics.json" "${WORK_DIR}/stage_b/stage_b_metrics.json" || true
            python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" attach \
                --packed "${BASE_LES}" --predictor "${LA_GGUF}" --out "${COMMIT_LES}" --span "${COMMIT_SPAN}" --align 16384 --replace-predictor --force
            JOINED_OK=1
            break
        fi
        sleep 20
    done
    if [[ "${JOINED_OK}" != "1" ]]; then
        echo "[错误] 超时未检测到云盘 READY.json" >&2
        exit 1
    fi
elif [[ "${POC_MODE}" == "eval_only" ]]; then
    if [[ ! -f "${COMMIT_LES}" ]]; then
        if [[ ! -f "${LA_GGUF}" ]]; then
            cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf" "${LA_GGUF}"
        fi
        python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" attach \
            --packed "${BASE_LES}" --predictor "${LA_GGUF}" --out "${COMMIT_LES}" --span "${COMMIT_SPAN}" --align 16384 --replace-predictor --force
    fi
else
    if [[ "${FORCE_RETRAIN}" != "1" ]] && [[ -f "${LA_GGUF}" || $(cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf" "${LA_GGUF}" && echo 1 || echo 0) == "1" ]]; then
        cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/stage_a_metrics.json" "${WORK_DIR}/stage_a/stage_a_metrics.json" || true
        cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/stage_b_metrics.json" "${WORK_DIR}/stage_b/stage_b_metrics.json" || true
        python3 "${REPO_ROOT}/tools/moe/convert_les_gguf.py" attach \
            --packed "${BASE_LES}" --predictor "${LA_GGUF}" --out "${COMMIT_LES}" --span "${COMMIT_SPAN}" --align 16384 --replace-predictor --force
    else
        download_hf_snapshot
        cloud_pull_file_if_exists "checkpoints/${POC_SYNC_TAG}/stage_a.pt" "${WORK_DIR}/stage_a/stage_a.pt" || true
        run_training_cli "${BASE_LES}" "${COMMIT_LES}"
        cloud_save_file "${LA_GGUF}" "checkpoints/${POC_SYNC_TAG}/la_commit${COMMIT_SPAN}.gguf"
        [[ -f "${WORK_DIR}/stage_a/stage_a.pt" ]] && cloud_save_file "${WORK_DIR}/stage_a/stage_a.pt" "checkpoints/${POC_SYNC_TAG}/stage_a.pt"
        [[ -f "${WORK_DIR}/stage_a/stage_a_metrics.json" ]] && cloud_save_file "${WORK_DIR}/stage_a/stage_a_metrics.json" "checkpoints/${POC_SYNC_TAG}/stage_a_metrics.json"
        [[ -f "${WORK_DIR}/stage_b/stage_b_metrics.json" ]] && cloud_save_file "${WORK_DIR}/stage_b/stage_b_metrics.json" "checkpoints/${POC_SYNC_TAG}/stage_b_metrics.json"
    fi
fi

# [5/5] 对话质量 + PPL + 可选 SSD 测速
if [[ "${RUN_DIALOGUE_CHECK}" == "1" ]]; then
    DIALOG_REPORT="${OUT_DIR}/dialogue_quality_check.md"
    python3 - "${BUILD_DIR}/bin/llama-completion" "${BASE_LES}" "${COMMIT_LES}" "${DIALOG_REPORT}" "${COMMIT_SPAN}" "${LLAMA_GPU_CLI[@]}" <<'PY'
import os, subprocess, sys
from pathlib import Path

bin_p, base_m, commit_m, out_md, span = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
gpu_cli = sys.argv[6:]

prompts = [
    ("常识与原理解释", "<|user|>\nExplain in three clear bullet points why solid-state drives have much lower random read latency than spinning hard drives.\n<|assistant|>\n"),
    ("代码生成检查", "<|user|>\nWrite a clean Python function `binary_search(arr, target)` that returns the index of `target` in a sorted list or -1 if missing.\n<|assistant|>\n"),
    ("逻辑推理检查", "<|user|>\nA server has 64 experts per layer and caches 24 experts in memory. What percentage of experts are cached, and how many are missed if 8 random misses occur?\n<|assistant|>\n"),
]
modes = [
    ("1. 原版原生路由 (G0 Native Oracle)", base_m, [], {}),
    (f"2. 不重训强行跨{span}层承诺路由 (Untrained Commit-{span})", base_m, [], {"LLAMA_MOE_COMMIT_SPAN": span}),
    (f"3. 自蒸馏重训后跨{span}层承诺路由 (Ours: Trained Stage A+B Commit-{span})", commit_m, ["--moe-predictor"], {}),
]
lines = [f"# 对话生成质量三方盲测对比 (temp=0, span={span})\n"]
for title, p_txt in prompts:
    lines.append(f"## 测试题：{title}\n")
    print(f"\n--- [对话测试: {title}] ---", flush=True)
    for m_label, m_path, extra_cli, extra_env in modes:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_")}
        env.update(extra_env)
        cmd = [
            bin_p, "-m", m_path, *gpu_cli, "-c", "1024", "-n", "120",
            "--temp", "0", "--seed", "42", "--no-jinja", "-no-cnv", "--simple-io",
            "--no-display-prompt", *extra_cli, "-p", p_txt,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        ans = res.stdout.strip()
        print(f"  [{m_label}]:\n    " + ans.replace("\n", "\n    "), flush=True)
        lines.append(f"### {m_label}\n\n```text\n{ans}\n```\n")
out_md.write_text("\n".join(lines), encoding="utf-8")
PY
fi

if [[ "${RUN_PPL_CHECK}" == "1" ]]; then
    prepare_wt2
    if [[ "${BASELINES_PRE_RAN}" != "1" ]]; then
        run_ppl "native" "${BASE_LES}"
        run_ppl "untrained_commit2" "${BASE_LES}" "LLAMA_MOE_COMMIT_SPAN=${COMMIT_SPAN}" LLAMA_MOE_COMMIT_PREFILL=1
    fi
    run_ppl "trained_commit2" "${COMMIT_LES}" LLAMA_MOE_COMMIT_PREFILL=1 --moe-predictor
fi

if [[ "${RUN_SPEED_BENCH}" == "1" ]]; then
    if [[ "${BASELINES_PRE_RAN}" != "1" ]]; then
        run_speed_case "00_G0_Full_VRAM" "${BASE_LES}" 0              0                  0
        run_speed_case "01_B0_No_Window" "${BASE_LES}" "${SLOT_BANK}" 0                  0
        run_speed_case "02_B1_Passive"   "${BASE_LES}" "${SLOT_BANK}" "${PASSIVE_WINDOW}" 0
        run_speed_case "03_B2_Spec1"     "${BASE_LES}" "${SLOT_BANK}" "${COMMIT_WINDOW}"  "${LOOKAHEAD_DEPTH}"
    fi
    run_speed_case "04_Ours_Trained_Commit" "${COMMIT_LES}" "${SLOT_BANK}" "${COMMIT_WINDOW}" "${LOOKAHEAD_DEPTH}" --moe-predictor
    if [[ -n "${SKEW_WINDOWS}" ]]; then
        SKEW_BASE_WIN=$(( COMMIT_WINDOW > 1 ? COMMIT_WINDOW - 1 : COMMIT_WINDOW ))
        run_speed_case "05_Ours_Trained_Commit_Skew" "${COMMIT_LES}" "${SLOT_BANK}" "${SKEW_BASE_WIN}" "${LOOKAHEAD_DEPTH}" \
            --moe-predictor "LLAMA_MOE_LAYER_WINDOWS=${SKEW_WINDOWS}"
    fi

    python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${OUT_DIR}"/0*.log \
        --csv "${OUT_DIR}/summary.csv" \
        --md "${OUT_DIR}/summary.md"

    python3 "${REPO_ROOT}/bench/analyze_stage_profile.py" "${OUT_DIR}"/0*_stages.csv \
        --base-c "${COMMIT_WINDOW}" \
        --md "${OUT_DIR}/stage_breakdown.md"
fi

cp -f "${WORK_DIR}/stage_a/stage_a_metrics.json" "${OUT_DIR}/" 2>/dev/null || true
cp -f "${WORK_DIR}/stage_b/stage_b_metrics.json" "${OUT_DIR}/" 2>/dev/null || true

if [[ "${ALLOW_LOCAL_ONLY}" != "1" ]]; then
    if is_drive_mounted; then
        DEST="${DRIVE_ROOT}/results/poc_${MODEL_SLUG}_${STAMP}"
        mkdir -p "${DEST}"
        cp -rf "${OUT_DIR}"/* "${DEST}/"
    elif has_rclone_gdrive; then
        rclone copy -P "${OUT_DIR}" "${RCLONE_REMOTE}/results/poc_${MODEL_SLUG}_${STAMP}/"
    fi
fi
