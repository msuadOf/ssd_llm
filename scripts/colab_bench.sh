#!/usr/bin/env bash
# ==============================================================================
# Google Colab / Linux NVIDIA GPU (T4 / L4 / 4090 / A100 / G4 / H100)
# 一键 CUDA 编译与 SSD 流式专家推理基准测试脚本
#
# 用法示例：
#   bash scripts/colab_bench.sh /content/Qwen3.6-35B-A3B-Q4_K_M.les.gguf
#   STAGE_TO_LOCAL=1 bash scripts/colab_bench.sh /content/drive/MyDrive/models/model.les.gguf
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
MODEL_INPUT="${1:-}"
PROMPT="${PROMPT:-Explain how asynchronous NVMe SSD expert streaming hides PCIe and flash read latency during sparse Mixture-of-Experts LLM decoding.}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"

echo "=== [1/4] 检查 NVIDIA GPU、主机内存与本地磁盘环境 ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "错误：未检测到 nvidia-smi，请在 Colab 中切换至 GPU 运行时（T4 / L4 / A100 / G4 / H100）。" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
free -h || true
df -h /content "${REPO_ROOT}" 2>/dev/null || df -h "${REPO_ROOT}"

echo "=== [2/4] 编译 GGML_CUDA 推理目标 (llama-cli / llama-bench / llama-perplexity) ==="
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF

cmake --build "${BUILD_DIR}" --target llama-cli llama-bench llama-perplexity -j "$(nproc)"

if [[ -z "${MODEL_INPUT}" ]]; then
    echo "编译完成：${BUILD_DIR}/bin/llama-cli"
    echo "提示：传入 .les.gguf 模型路径即可继续运行 O_DIRECT + CUDA 流式基准测试。"
    exit 0
fi

MODEL_PATH="${MODEL_INPUT}"
# 防坑保护：绝不能直接在 Colab 的 /content/drive (Google Drive FUSE 网络挂载) 上跑 SSD 流式测试！
if [[ "${MODEL_PATH}" == /content/drive/* ]]; then
    LOCAL_MODEL="/content/$(basename "${MODEL_PATH}")"
    if [[ "${STAGE_TO_LOCAL:-1}" == "1" ]]; then
        if [[ ! -f "${LOCAL_MODEL}" ]]; then
            echo "=== [3/4] 检测到模型位于 Google Drive FUSE 挂载，正在拷贝至本地 ext4 SSD (${LOCAL_MODEL}) ==="
            cp -v "${MODEL_PATH}" "${LOCAL_MODEL}"
        fi
        MODEL_PATH="${LOCAL_MODEL}"
    else
        echo "警告：直接从 /content/drive 读取会触发网络 FUSE 限流且不支持 O_DIRECT！" >&2
    fi
fi

echo "=== [4/4] 运行诚实 Direct I/O (O_DIRECT) + CUDA 受限显存槽位对比 ==="
echo "模型文件: ${MODEL_PATH}"
echo "强制开启: LLAMA_MOE_F_NOCACHE=1 --direct-io (绕过 Linux 51~177 GB 主机 Page Cache)"

run_slot_case() {
    local label="$1"
    local bank="$2"
    local win="$3"
    local lookahead="$4"

    local pf_on="1"
    if [[ "${lookahead}" -le 0 ]]; then
        pf_on="0"
    fi

    echo ""
    echo ">>> 测试配置 [${label}] bank=${bank} decode_window=${win} lookahead_prefetch=${pf_on} depth=${lookahead}"
    LLAMA_MOE_F_NOCACHE=1 \
    LLAMA_MOE_IO_THREADS="${IO_THREADS}" \
    LLAMA_MOE_DECODE_WINDOW="${win}" \
    LLAMA_MOE_LOOKAHEAD_PREFETCH="${pf_on}" \
    LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH="${lookahead}" \
    "${BUILD_DIR}/bin/llama-cli" \
        -m "${MODEL_PATH}" \
        -ngl 999 \
        --direct-io \
        --moe-slot-bank "${bank}" \
        -p "${PROMPT}" \
        -n "${N_PREDICT}" \
        --temp 0 \
        -no-cnv
}

# 模拟边缘侧受限专家槽位预算（以 Qwen3.6-35B-A3B Q4_K_M 单专家 ~1.78 MiB × 40 层计：
#   win=16 -> ~1.14 GiB 专家窗口；win=24 -> ~1.71 GiB；win=32 -> ~2.28 GiB）
run_slot_case "B1-Reactive-Window16" 128 16 0
run_slot_case "B2-Lookahead-Window16" 128 16 8
run_slot_case "B2-Lookahead-Window24" 128 24 8

if [[ "${RUN_G0_ORACLE:-0}" == "1" ]]; then
    echo ""
    echo ">>> 测试配置 [G0-Full-VRAM-Oracle] (需显卡总显存装得下完整模型，如 A100 40GB/80GB 或 G4 96GB)"
    "${BUILD_DIR}/bin/llama-cli" \
        -m "${MODEL_PATH}" \
        -ngl 999 \
        --moe-slot-bank 0 \
        -p "${PROMPT}" \
        -n "${N_PREDICT}" \
        --temp 0 \
        -no-cnv
fi
