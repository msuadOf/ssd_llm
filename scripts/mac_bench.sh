#!/usr/bin/env bash
# ==============================================================================
# Apple Silicon macOS (如 Apple M4 24GB 统一内存) Metal + F_NOCACHE=1 对照测速脚本
#
# 用法示例：
#   bash scripts/mac_bench.sh /path/to/Qwen3.6-35B-A3B-q4k.les.gguf
#   RUN_G0_ORACLE=1 bash scripts/mac_bench.sh /path/to/Qwen3.6-35B-A3B-q4k.les.gguf
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-metal}"
MODEL_PATH="${1:-}"
PROMPT="${PROMPT:-Explain how asynchronous NVMe SSD expert streaming hides PCIe and flash read latency during sparse Mixture-of-Experts LLM decoding.}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/bench/results/mac_metal_${STAMP}}"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "错误：本脚本专为 macOS Apple Silicon (Metal + F_NOCACHE) 设计。" >&2
    exit 1
fi

echo "=== [1/4] 检查 Apple Silicon 硬件、统一内存与磁盘空间 ==="
sysctl -n machdep.cpu.brand_string
MEM_BYTES="$(sysctl -n hw.memsize)"
python3 - "${MEM_BYTES}" <<'PY'
import sys
print(f"统一内存总容量: {int(sys.argv[1]) / (1024 ** 3):.1f} GiB")
PY
df -h "${REPO_ROOT}"

echo "=== [2/4] 编译 Apple Metal 推理目标 (llama-cli / llama-bench / llama-perplexity) ==="
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
    -DGGML_METAL=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF

cmake --build "${BUILD_DIR}" --target llama-completion llama-cli llama-bench llama-perplexity -j "$(sysctl -n hw.logicalcpu)"

if [[ -z "${MODEL_PATH}" ]]; then
    echo "编译完成：${BUILD_DIR}/bin/llama-completion"
    echo "提示：传入 .les.gguf 模型路径即可执行 F_NOCACHE=1 基线对比测试。"
    exit 0
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "错误：找不到模型文件 ${MODEL_PATH}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
echo "=== [3/4] 运行诚实 Direct I/O (macOS F_NOCACHE=1) + Metal 受限窗口 Baseline 矩阵 ==="
echo "日志输出目录: ${OUT_DIR}"

run_mac_case() {
    local name="$1"
    local bank="$2"
    local win="$3"
    local lookahead="$4"
    local sweep_file="${5:-}"
    local log_file="${OUT_DIR}/${name}.log"

    if [[ "${PURGE_MACOS_CACHE:-0}" == "1" ]]; then
        sudo -n purge 2>/dev/null || true
    fi

    echo ""
    echo ">>> 运行 [${name}] (bank=${bank}, window=${win}, lookahead=${lookahead})"

    local -a env_vars=(
        "LLAMA_MOE_F_NOCACHE=1"
        "LLAMA_MOE_IO_THREADS=${IO_THREADS}"
    )
    if [[ "${bank}" != "0" ]]; then
        env_vars+=("LLAMA_MOE_DECODE_WINDOW=${win}")
        if [[ "${lookahead}" -le 0 ]]; then
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=0")
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=0")
        else
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=1")
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=${lookahead}")
        fi
    fi
    if [[ -n "${sweep_file}" ]]; then
        env_vars+=("LLAMA_MOE_SWEEP=${sweep_file}")
    fi

    env "${env_vars[@]}" /usr/bin/time -l \
        "${BUILD_DIR}/bin/llama-completion" \
        -m "${MODEL_PATH}" \
        -ngl 999 \
        --direct-io \
        --moe-slot-bank "${bank}" \
        -p "${PROMPT}" \
        -n "${N_PREDICT}" \
        --temp 0 \
        -no-cnv 2>&1 | tee "${log_file}"
}

run_mac_case "01_B1_win16_la0" 128 16 0
run_mac_case "02_B1_win24_la0" 128 24 0
run_mac_case "03_B1_win32_la0" 128 32 0

run_mac_case "04_B2_win16_la8" 128 16 8
run_mac_case "05_B2_win24_la8" 128 24 8 "${OUT_DIR}/sweep_win24_la8.txt"
run_mac_case "06_B2_win32_la8" 128 32 8

if [[ "${RUN_G0_ORACLE:-0}" == "1" ]]; then
    run_mac_case "00_G0_full_resident" 0 0 0
fi

echo "=== [4/4] 汇总解析 [les] 日志与路由重合率 ==="
python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${OUT_DIR}" \
    --sweep "${OUT_DIR}/sweep_win24_la8.txt" \
    --csv "${OUT_DIR}/summary.csv" \
    --md "${OUT_DIR}/summary.md"
