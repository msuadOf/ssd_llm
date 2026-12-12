#!/usr/bin/env bash
# ==============================================================================
# Google Colab / Linux NVIDIA GPU (T4 / L4 / 4090 / A100 / G4 / H100)
# 基于 GitHub 代码仓库 + Google Drive (MyDrive/ssd_llm/) 的一键编译与 SSD 流式评测脚本
#
# 用法示例：
#   # 默认自动从 /content/drive/MyDrive/ssd_llm/models/ 暂存模型至本地 /content SSD 并归档结果回云盘：
#   bash scripts/colab_bench.sh
#   # 指定特定模型文件名或显式本地路径：
#   bash scripts/colab_bench.sh /content/drive/MyDrive/ssd_llm/models/Qwen3.6-35B-A3B-q4k.les.gguf
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"
LES_FILENAME="${LES_FILENAME:-Qwen3.6-35B-A3B-q4k.les.gguf}"
MODEL_INPUT="${1:-}"
PROMPT="${PROMPT:-Explain how asynchronous NVMe SSD expert streaming hides PCIe and flash read latency during sparse Mixture-of-Experts LLM decoding.}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
STAMP="$(date +%Y%m%d_%H%M%S)"

echo "=== [1/5] 检查 NVIDIA GPU、Git 提交版本与磁盘环境 ==="
echo "源码仓库: ${REPO_ROOT} (commit=${GIT_SHA})"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "错误：未检测到 nvidia-smi，请在 Colab 中切换至 GPU 运行时（T4 / L4 / A100 / G4 / H100）。" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
GPU_SHORT="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr ' /' '__')"
free -h || true
df -h /content "${REPO_ROOT}" 2>/dev/null || df -h "${REPO_ROOT}"

echo "=== [2/5] 编译 GGML_CUDA 推理与量化目标 ==="
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF

cmake --build "${BUILD_DIR}" --target llama-quantize llama-completion llama-cli llama-bench llama-perplexity -j "$(nproc)"

echo "=== [2.5/5] 执行 CUDA 硬件端到端回归测试 (bench/verify_moe_pipeline.py) ==="
LLAMA_COMPLETION_BIN="${BUILD_DIR}/bin/llama-completion" python3 "${REPO_ROOT}/bench/verify_moe_pipeline.py"

echo "=== [3/5] 准备 .les.gguf 模型（优先从 Google Drive 缓存暂存至本地高速 SSD） ==="
if [[ -z "${MODEL_INPUT}" ]]; then
    LOCAL_MODEL="/content/${LES_FILENAME}"
    python3 "${REPO_ROOT}/scripts/prepare_les_model.py" \
        --repo-dir "${REPO_ROOT}" \
        --build-dir "${BUILD_DIR}" \
        --local-path "${LOCAL_MODEL}" \
        --drive-root "${DRIVE_ROOT}"
    MODEL_PATH="${LOCAL_MODEL}"
elif [[ "${MODEL_INPUT}" == /content/drive/* ]]; then
    LOCAL_MODEL="/content/$(basename "${MODEL_INPUT}")"
    if [[ ! -f "${LOCAL_MODEL}" ]]; then
        echo "检测到云盘模型路径，正在拷贝至本地 ext4 SSD (${LOCAL_MODEL}) ..."
        python3 -c "from pathlib import Path; import sys; sys.path.insert(0, '${REPO_ROOT}/scripts'); from prepare_les_model import copy_with_progress; copy_with_progress(Path('${MODEL_INPUT}'), Path('${LOCAL_MODEL}'))"
    fi
    MODEL_PATH="${LOCAL_MODEL}"
else
    MODEL_PATH="${MODEL_INPUT}"
fi

OUT_DIR="/content/bench_out_${STAMP}_${GIT_SHA}"
mkdir -p "${OUT_DIR}"

echo "=== [4/5] 运行诚实 Direct I/O (O_DIRECT) + CUDA WP1+WP2 消融评测矩阵 ==="
echo "模型文件: ${MODEL_PATH}"
echo "输出目录: ${OUT_DIR}"

run_slot_case() {
    local label="$1"
    local bank="$2"
    local win="$3"
    local lookahead="$4"
    local sweep_path="${5:-}"
    shift 5 || true

    local pf_on="1"
    if [[ "${lookahead}" -le 0 ]]; then
        pf_on="0"
    fi

    echo ""
    echo ">>> 测试配置 [${label}] bank=${bank} decode_window=${win} lookahead_prefetch=${pf_on} depth=${lookahead} extra=$*"
    local log_file="${OUT_DIR}/${label}.log"
    env \
        LLAMA_MOE_F_NOCACHE=1 \
        LLAMA_MOE_IO_THREADS="${IO_THREADS}" \
        LLAMA_MOE_DECODE_WINDOW="${win}" \
        LLAMA_MOE_LOOKAHEAD_PREFETCH="${pf_on}" \
        LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH="${lookahead}" \
        LLAMA_MOE_PROFILE_STAGES=1 \
        LLAMA_MOE_PROFILE_CSV="${OUT_DIR}/${label}_stages.csv" \
        LLAMA_MOE_SWEEP="${sweep_path}" \
        "$@" \
        "${BUILD_DIR}/bin/llama-completion" \
            -m "${MODEL_PATH}" \
            -ngl 999 \
            --direct-io \
            --moe-slot-bank "${bank}" \
            -p "${PROMPT}" \
            -n "${N_PREDICT}" \
            --temp 0 \
            --no-jinja \
            -no-cnv 2>&1 | tee "${log_file}"
    echo "[bench_meta] GPU=${GPU_SHORT} GIT_COMMIT=${GIT_SHA}" >> "${log_file}"
}

run_slot_case "01_B1_lru_noseed_win24" 128 24 0 "" LLAMA_MOE_CACHE_POLICY=lru LLAMA_MOE_PREFILL_SEED=0
run_slot_case "02_B1_lfu_seed_win24"   128 24 0 ""
run_slot_case "03_B1_lfu_seed_win32"   128 32 0 ""
run_slot_case "04_B2_subpipe_win24_la8_kb0" 128 24 8 "${OUT_DIR}/sweep_win24_la8.txt" LLAMA_MOE_MATMUL_SPLIT=0
run_slot_case "05_B2_subpipe_win24_la8_kb2" 128 24 8 "" LLAMA_MOE_MATMUL_SPLIT=2
run_slot_case "06_Commit2_untrained_win24_kb0" 128 24 8 "" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_LAYER_WINDOWS=0:32,1:32 LLAMA_MOE_MATMUL_SPLIT=0
run_slot_case "07_Commit2_untrained_win24_kb2" 128 24 8 "" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_LAYER_WINDOWS=0:32,1:32 LLAMA_MOE_MATMUL_SPLIT=2

if [[ "${RUN_G0_ORACLE:-0}" == "1" ]]; then
    echo ""
    echo ">>> 测试配置 [00_G0_full_vram_oracle]"
    "${BUILD_DIR}/bin/llama-completion" \
        -m "${MODEL_PATH}" \
        -ngl 999 \
        -p "${PROMPT}" \
        -n "${N_PREDICT}" \
        --temp 0 \
        -no-cnv 2>&1 | tee "${OUT_DIR}/00_G0_full_vram_oracle.log"
fi

python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${OUT_DIR}" \
    --sweep "${OUT_DIR}/sweep_win24_la8.txt" \
    --csv "${OUT_DIR}/summary.csv" \
    --md "${OUT_DIR}/summary.md"

echo "=== [5/5] 归档评测日志与汇总结果至 Google Drive ==="
if [[ -d "$(dirname "${DRIVE_ROOT}")" && -w "$(dirname "${DRIVE_ROOT}")" ]]; then
    DRIVE_RES_DIR="${DRIVE_ROOT}/results/colab_${GPU_SHORT}_${STAMP}_${GIT_SHA}"
    mkdir -p "${DRIVE_RES_DIR}"
    cp -v "${OUT_DIR}"/* "${DRIVE_RES_DIR}/"
    echo "已归档至 Google Drive: ${DRIVE_RES_DIR}"
else
    echo "未挂载 Google Drive，结果保留在本地: ${OUT_DIR}"
fi
