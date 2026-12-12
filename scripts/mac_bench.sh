#!/usr/bin/env bash
# ==============================================================================
# Apple Silicon macOS (如 Apple M4 24GB 统一内存) Metal + F_NOCACHE=1 对照测速脚本
#
# 同时覆盖 UMA 政权核心测试项（T1.2 / T3 / T4 / T6）：
#   - UMA-Direct (零暂存、零拷贝 preadv + mlock) vs Discrete-Staged 强制暂存模式总线干扰对照；
#   - LRU 无种子 vs LFU-Aging + Prefill 64-token 零 I/O 种子提升；
#   - Wave-A/B 同层双水位拆波 (K_B=0 vs K_B=3) 与 Commit-2 跨 2 层承诺路由；
#   - 自动调用 parse_les_logs.py 与 analyze_stage_profile.py 输出四段时序拆解与非均匀配额建议。
#
# 用法示例：
#   bash scripts/mac_bench.sh /path/to/Qwen3.6-35B-A3B-q4k.les.gguf
#   RUN_G0_ORACLE=1 bash scripts/mac_bench.sh /path/to/OLMoE-1B-7B-q4k-commit2.les.gguf
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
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

echo "=== [1/5] 检查 Apple Silicon 硬件、统一内存与磁盘空间 ==="
sysctl -n machdep.cpu.brand_string
MEM_BYTES="$(sysctl -n hw.memsize)"
python3 - "${MEM_BYTES}" <<'PY'
import sys
print(f"统一内存总容量: {int(sys.argv[1]) / (1024 ** 3):.1f} GiB")
PY
df -h "${REPO_ROOT}"

echo "=== [2/5] 编译 Apple Metal 推理目标与硬件端到端回归测试 ==="
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
    -DGGML_METAL=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_UI=OFF

cmake --build "${BUILD_DIR}" --target llama-completion llama-bench llama-perplexity -j "$(sysctl -n hw.logicalcpu)"
LLAMA_COMPLETION_BIN="${BUILD_DIR}/bin/llama-completion" python3 "${REPO_ROOT}/bench/verify_moe_pipeline.py"

if [[ -z "${MODEL_PATH}" ]]; then
    echo "编译与 Metal 硬件回归测试通过：${BUILD_DIR}/bin/llama-completion"
    echo "提示：传入 .les.gguf 模型路径即可执行 F_NOCACHE=1 完整 UMA 消融评测。"
    exit 0
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "错误：找不到模型文件 ${MODEL_PATH}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
echo "=== [3/5] 运行 macOS F_NOCACHE=1 + Metal UMA-Direct 消融评测矩阵 ==="
echo "日志输出目录: ${OUT_DIR}"

run_mac_case() {
    local name="$1"
    local bank="$2"
    local win="$3"
    local lookahead="$4"
    local sweep_file="${5:-}"
    shift 5 || true
    local log_file="${OUT_DIR}/${name}.log"

    if [[ "${PURGE_MACOS_CACHE:-0}" == "1" ]]; then
        sudo -n purge 2>/dev/null || true
    fi

    echo ""
    echo ">>> 运行 [${name}] (bank=${bank}, window=${win}, lookahead=${lookahead}, extra=$*)"

    local -a env_vars=(
        "LLAMA_MOE_F_NOCACHE=1"
        "LLAMA_MOE_IO_THREADS=${IO_THREADS}"
        "LLAMA_MOE_PROFILE_STAGES=1"
        "LLAMA_MOE_PROFILE_CSV=${OUT_DIR}/${name}_stages.csv"
    )
    local -a cli_extra=()
    if [[ "${bank}" != "0" ]]; then
        cli_extra+=("--moe-slot-bank" "${bank}")
        env_vars+=("LLAMA_MOE_DECODE_WINDOW=${win}")
        if [[ "${lookahead}" -le 0 ]]; then
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=0" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=0")
        else
            env_vars+=("LLAMA_MOE_LOOKAHEAD_PREFETCH=1" "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=${lookahead}")
        fi
    fi
    if [[ -n "${sweep_file}" ]]; then
        env_vars+=("LLAMA_MOE_SWEEP=${sweep_file}")
    fi
    for kv in "$@"; do
        if [[ "${kv}" == --* ]]; then
            cli_extra+=("${kv}")
        else
            env_vars+=("${kv}")
        fi
    done

    env "${env_vars[@]}" /usr/bin/time -l \
        "${BUILD_DIR}/bin/llama-completion" \
        -m "${MODEL_PATH}" \
        -ngl 999 \
        --direct-io \
        --no-jinja \
        "${cli_extra[@]}" \
        -p "${PROMPT}" \
        -n "${N_PREDICT}" \
        --temp 0 \
        -no-cnv 2>&1 | tee "${log_file}"
}

run_mac_case "01_B1_uma_lru_noseed_win24" 128 24 0 "" LLAMA_MOE_CACHE_POLICY=lru LLAMA_MOE_PREFILL_SEED=0
run_mac_case "02_B1_uma_lfu_seed_win24"   128 24 0 ""
run_mac_case "03_B1_staged_copy_win24"    128 24 0 "" LLAMA_MOE_TRANSPORT=staged
run_mac_case "04_B2_uma_win24_la8_kb0"    128 24 8 "${OUT_DIR}/sweep_win24_la8.txt" LLAMA_MOE_MATMUL_SPLIT=0
run_mac_case "05_B2_uma_win24_la8_kb3"    128 24 8 "" LLAMA_MOE_MATMUL_SPLIT=3
run_mac_case "06_Commit2_uma_win24_kb0"   128 24 8 "" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_LAYER_WINDOWS=0:32,1:32 LLAMA_MOE_MATMUL_SPLIT=0 --moe-predictor
run_mac_case "07_Commit2_uma_win24_kb3"   128 24 8 "" LLAMA_MOE_COMMIT_SPAN=2 LLAMA_MOE_LAYER_WINDOWS=0:32,1:32 LLAMA_MOE_MATMUL_SPLIT=3 --moe-predictor

if [[ "${RUN_G0_ORACLE:-0}" == "1" ]]; then
    run_mac_case "00_G0_full_resident" 0 0 0 ""
fi

echo "=== [4/5] 汇总解析 [les] 日志与路由重合率 ==="
python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${OUT_DIR}" \
    --sweep "${OUT_DIR}/sweep_win24_la8.txt" \
    --csv "${OUT_DIR}/summary.csv" \
    --md "${OUT_DIR}/summary.md"

echo "=== [5/5] 生成微秒级四段时序拆解、命中率爬坡与偏斜配额报告 ==="
python3 "${REPO_ROOT}/bench/analyze_stage_profile.py" "${OUT_DIR}" \
    --base-c 24 \
    --md "${OUT_DIR}/stage_breakdown.md" \
    --json "${OUT_DIR}/stage_breakdown.json"
