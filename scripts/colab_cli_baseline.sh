#!/usr/bin/env bash
# ==============================================================================
# 基于官方 google-colab-cli (`colab` CLI 0.8.1) 的无交互全自动 Baseline 评测脚本
#
# 严格遵循 `colab skill` 无头 Agent 规范（不依赖需要人工 TTY 的 colab drivemount）：
#   1) 自动打包本机 code/ssd_llm 最新源码 (含 CUDA Pinned-H2D 与 Linux O_DIRECT 支持)；
#   2) 通过 `colab new -s <session> --gpu <L4|A100|T4|G4>` 创建远端 GPU 实例；
#   3) 利用 Colab 机房千兆内网直接在实例本地 236 GB `/content` (ext4 SSD) 上完成：
#      - 编译 GGML_CUDA (`llama-quantize` + `llama-cli` + `llama-bench` + `llama-perplexity`)
#      - 高速拉取 `bartowski/Qwen_Qwen3.6-35B-A3B-GGUF` 的 `Q8_0` + `imatrix`
#      - 按 `convert_les_gguf.py` 规范显式固定三族路由专家为统一 `q4_k`，重排 `pack --out` 并逐字节 `verify`
#      - 在 `LLAMA_MOE_F_NOCACHE=1 --direct-io` (Linux `O_DIRECT`) 下跑完 G0 / B1 / B2 / Sweep 矩阵
#   4) `colab download` 自动拉回全部原始日志与路由轨迹至本机 `bench/results/`，调用
#      `bench/parse_les_logs.py` 生成汇总表，并在 `trap EXIT` 中强制 `colab stop` 防止空扣 CU！
#
# 用法：
#   bash scripts/colab_cli_baseline.sh L4     # 默认推荐：Ada 架构 L4 (1.54 CU/h)
#   bash scripts/colab_cli_baseline.sh A100   # 同时测 G0 全显存常驻上限 + 受限槽位对比 (5.30 CU/h)
#   bash scripts/colab_cli_baseline.sh T4     # 15GB 显存墙突破测试 (1.07 CU/h)
# ==============================================================================
set -euo pipefail

GPU_TARGET="${1:-L4}"
LES_FILENAME="${LES_FILENAME:-Qwen3.6-35B-A3B-q4k.les.gguf}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"

export PYTHON_KEYRING_BACKEND="${PYTHON_KEYRING_BACKEND:-keyrings.alt.file.PlaintextKeyring}"
if [[ -x "/Users/asuad/.gemini/users/user1/.local/bin/colab" ]]; then
    export HOME="/Users/asuad/.gemini/users/user1"
    COLAB_BIN="/Users/asuad/.gemini/users/user1/.local/bin/colab"
elif command -v colab >/dev/null 2>&1; then
    COLAB_BIN="$(command -v colab)"
else
    echo "错误：未找到 colab CLI，请先安装 google-colab-cli。" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

STAMP="$(date +%Y%m%d_%H%M%S)"
BENCH_SESSION="ssd-bench-${STAMP}"
TMP_WORK="$(mktemp -d "/tmp/ssd_llm_colab_${STAMP}_XXXX")"
SRC_TAR="${TMP_WORK}/ssd_llm_src.tar.gz"
REMOTE_JOB_PY="${TMP_WORK}/remote_baseline_job.py"
ACTIVE_BENCH=0

cleanup() {
    local exit_code=$?
    if [[ "${ACTIVE_BENCH}" == "1" ]]; then
        echo ""
        echo "=== [清理保护] 正在停止远端 Colab GPU 实例 (${BENCH_SESSION}) 停止扣费 ==="
        "${COLAB_BIN}" stop -s "${BENCH_SESSION}" >/dev/null 2>&1 || true
    fi
    rm -rf "${TMP_WORK}"
    exit "${exit_code}"
}
trap cleanup EXIT INT TERM

echo "=== [1/5] 检查 Colab 账户 CU 余额与源码状态 ==="
"${COLAB_BIN}" usage

if ! grep -q "pinned_stage_pool" "${REPO_ROOT}/src/llama-moe-slot.cpp"; then
    echo "错误：当前源码缺少 pinned_stage_pool (CUDA + O_DIRECT 支持)！" >&2
    exit 1
fi
git -C "${REPO_ROOT}" archive --format=tar.gz -o "${SRC_TAR}" HEAD
ls -lh "${SRC_TAR}"

cat <<EOF > "${REMOTE_JOB_PY}"
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

REPO_DIR       = "/content/ssd_llm"
LOCAL_LES_PATH = "/content/${LES_FILENAME}"
OUT_DIR        = Path("/content/bench_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_REPO_ID  = "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"
HF_Q8_FILE  = "Qwen_Qwen3.6-35B-A3B-Q8_0.gguf"
HF_IMATRIX  = "Qwen_Qwen3.6-35B-A3B-imatrix.gguf"
N_PREDICT   = int("${N_PREDICT}")
IO_THREADS  = int("${IO_THREADS}")
PROMPT_TEXT = (
    "Explain how asynchronous NVMe SSD expert streaming hides PCIe and flash "
    "read latency during sparse Mixture-of-Experts LLM decoding."
)

gpu_line = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
parts = [x.strip() for x in gpu_line.split(",")]
gpu_name, gpu_cc, gpu_total_mib = parts[0], parts[1], float(parts[2])
print(f"[Remote] GPU={gpu_name} (SM {gpu_cc}, {gpu_total_mib:.0f} MiB VRAM)", flush=True)
subprocess.run(["df", "-h", "/content"], check=False)

Path(REPO_DIR).mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/ssd_llm_src.tar.gz", "-C", REPO_DIR], check=True)

cuda_build = f"{REPO_DIR}/build-cuda"
print("[Remote 1/4] 编译 GGML_CUDA (llama-quantize / llama-cli / llama-bench / llama-perplexity) ...", flush=True)
subprocess.run([
    "cmake", "-B", cuda_build, "-S", REPO_DIR,
    "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF",
], check=True)
subprocess.run([
    "cmake", "--build", cuda_build,
    "--target", "llama-quantize", "llama-cli", "llama-bench", "llama-perplexity",
    "-j", str(os.cpu_count() or 4),
], check=True)

if not os.path.exists(LOCAL_LES_PATH):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    from huggingface_hub import hf_hub_download

    raw_dir = Path("/content/raw_hf")
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Remote 2/4] 从 HuggingFace 高速拉取 {HF_Q8_FILE} 与 {HF_IMATRIX} ...", flush=True)
    imatrix_p = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_IMATRIX, local_dir=str(raw_dir))
    q8_p      = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_Q8_FILE, local_dir=str(raw_dir))

    uniform_gguf = "/content/Qwen3.6-35B-A3B-uniform-q4k.gguf"
    print("[Remote 3/4] 固定三族路由专家为统一 q4_k 并量化 ...", flush=True)
    subprocess.run([
        f"{cuda_build}/bin/llama-quantize",
        "--allow-requantize",
        "--leave-output-tensor",
        "--imatrix", imatrix_p,
        "--tensor-type", "ffn_gate_exps=q4_k",
        "--tensor-type", "ffn_up_exps=q4_k",
        "--tensor-type", "ffn_down_exps=q4_k",
        "--tensor-type", "ffn_gate_up_exps=q4_k",
        q8_p,
        uniform_gguf,
        "Q4_K_M",
    ], check=True)
    shutil.rmtree(raw_dir, ignore_errors=True)

    conv_py = f"{REPO_DIR}/tools/moe/convert_les_gguf.py"
    print("[Remote 3.5/4] 执行 convert_les_gguf.py pack & verify ...", flush=True)
    subprocess.run([
        sys.executable, conv_py, "pack",
        "--model", uniform_gguf, "--out", LOCAL_LES_PATH,
    ], check=True)
    subprocess.run([
        sys.executable, conv_py, "verify",
        "--model", uniform_gguf, "--packed", LOCAL_LES_PATH,
    ], check=True)
    os.remove(uniform_gguf)

llama_cli = f"{cuda_build}/bin/llama-cli"
model_mib = os.path.getsize(LOCAL_LES_PATH) / (1024 ** 2)
print(f"[Remote 4/4] 开始执行 Linux O_DIRECT + CUDA 受限槽位 Baseline 矩阵 ({model_mib:.0f} MiB) ...", flush=True)


def run_case(name: str, bank: int, win: int, lookahead: int, sweep_file: str = ""):
    env = os.environ.copy()
    env["LLAMA_MOE_F_NOCACHE"] = "1"
    env["LLAMA_MOE_IO_THREADS"] = str(IO_THREADS)
    if bank > 0:
        env["LLAMA_MOE_DECODE_WINDOW"] = str(win)
        if lookahead <= 0:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "0"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = "0"
        else:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "1"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = str(lookahead)
    else:
        env.pop("LLAMA_MOE_DECODE_WINDOW", None)
        env.pop("LLAMA_MOE_LOOKAHEAD_PREFETCH", None)
        env.pop("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", None)
    if sweep_file:
        env["LLAMA_MOE_SWEEP"] = sweep_file

    cmd = [
        llama_cli, "-m", LOCAL_LES_PATH, "-ngl", "999",
        "--direct-io", "--moe-slot-bank", str(bank),
        "-p", PROMPT_TEXT, "-n", str(N_PREDICT), "--temp", "0", "-no-cnv",
    ]
    peak_vram = [0.0]
    done = [False]

    def poll_vram():
        while not done[0]:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                )
                v = max(float(x.strip()) for x in out.strip().splitlines() if x.strip())
                if v > peak_vram[0]:
                    peak_vram[0] = v
            except Exception:
                pass
            time.sleep(0.15)

    th = threading.Thread(target=poll_vram, daemon=True)
    th.start()
    print(f"\\n>>> 运行 {name} (bank={bank}, window={win}, lookahead={lookahead})", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    done[0] = True
    th.join(timeout=1.0)

    log_txt = (
        proc.stdout
        + f"\\n[bench_meta] GPU={gpu_name} PEAK_VRAM_MIB={peak_vram[0]:.1f} WALL_SEC={time.time()-t0:.2f} EXIT={proc.returncode}\\n"
    )
    (OUT_DIR / f"{name}.log").write_text(log_txt, encoding="utf-8")
    for ln in log_txt.splitlines():
        if "[les]" in ln or "eval time" in ln or "[bench_meta]" in ln:
            print("  ", ln, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} 运行失败 (exit={proc.returncode})，日志已写入 {OUT_DIR / (name + '.log')}")


if gpu_total_mib >= model_mib + 3500:
    run_case("00_G0_full_vram_oracle", bank=0, win=0, lookahead=0)
else:
    print(f"[Remote] 跳过 G0 全显存常驻 ({gpu_name} {gpu_total_mib:.0f} MiB < ~{model_mib+3500:.0f} MiB)", flush=True)

run_case("01_B1_win16_la0", bank=128, win=16, lookahead=0)
run_case("02_B1_win24_la0", bank=128, win=24, lookahead=0)
run_case("03_B1_win32_la0", bank=128, win=32, lookahead=0)

sweep_p = str(OUT_DIR / "sweep_win24_la8.txt")
run_case("04_B2_win16_la8", bank=128, win=16, lookahead=8)
run_case("05_B2_win24_la8", bank=128, win=24, lookahead=8, sweep_file=sweep_p)
run_case("06_B2_win32_la8", bank=128, win=32, lookahead=8)

with tarfile.open("/content/bench_results.tar.gz", "w:gz") as tf:
    for f in sorted(OUT_DIR.iterdir()):
        tf.add(f, arcname=f.name)
print("[Remote] 全部评测完成，已生成 /content/bench_results.tar.gz", flush=True)
EOF

echo ""
echo "=== [2/5] 创建远端 Colab GPU 实例 (${BENCH_SESSION}, --gpu ${GPU_TARGET}) ==="
"${COLAB_BIN}" new -s "${BENCH_SESSION}" --gpu "${GPU_TARGET}"
ACTIVE_BENCH=1

echo "=== [3/5] 上传本机最新源码包并启动远端编译、打包与 O_DIRECT 评测 ==="
"${COLAB_BIN}" upload -s "${BENCH_SESSION}" "${SRC_TAR}" "/content/ssd_llm_src.tar.gz"
"${COLAB_BIN}" exec -s "${BENCH_SESSION}" -f "${REMOTE_JOB_PY}"

LOCAL_RES_DIR="${REPO_ROOT}/bench/results/colab_${GPU_TARGET}_${STAMP}"
mkdir -p "${LOCAL_RES_DIR}"
echo "=== [4/5] 拉回全部评测日志与路由轨迹至 ${LOCAL_RES_DIR} ==="
"${COLAB_BIN}" download -s "${BENCH_SESSION}" "/content/bench_results.tar.gz" "${LOCAL_RES_DIR}/bench_results.tar.gz"
tar -xzf "${LOCAL_RES_DIR}/bench_results.tar.gz" -C "${LOCAL_RES_DIR}"
rm -f "${LOCAL_RES_DIR}/bench_results.tar.gz"

echo "=== [5/5] 立即释放 Colab GPU 实例 (${BENCH_SESSION}) 并生成本地对比汇总表 ==="
"${COLAB_BIN}" stop -s "${BENCH_SESSION}"
ACTIVE_BENCH=0

python3 "${REPO_ROOT}/bench/parse_les_logs.py" "${LOCAL_RES_DIR}" \
    --sweep "${LOCAL_RES_DIR}/sweep_win24_la8.txt" \
    --csv "${LOCAL_RES_DIR}/summary.csv" \
    --md "${LOCAL_RES_DIR}/summary.md"
