#!/usr/bin/env bash
# ==============================================================================
# 基于 GitHub 代码同步 + Google Drive (MyDrive/ssd_llm/) 数据存储的 Colab CLI 基准测试脚本
#
# 核心架构（彻底移除旧版 git archive tar.gz 代码包上传）：
#   1. 源码分发：本机自动校验并 `git push origin`，远端 Colab 实例直接从 GitHub
#      `git clone` / `git fetch` 并检出本机精确 `GIT_COMMIT_SHA`（每份日志带 commit 指纹）；
#   2. 模型与结果存储：通过 Google Drive (`MyDrive/ssd_llm/{models,checkpoints,results}`)
#      持久化复用 19GiB `.les.gguf`（首次构建后永久入云盘，后续实验 ~45s 暂存到本地 `/content` SSD，
#      省去每次重新下载 38GB Q8_0 并重复量化的开销），测试完成后结果自动双写归档至云盘与本地！
#
# 用法：
#   # 推荐方式 A（复用已通过 `colab_mount_session.sh` 挂载好 Google Drive 的会话，Agent 可全无头运行）：
#   bash scripts/colab_cli_baseline.sh L4 --session ssd-l4
#   bash scripts/colab_cli_baseline.sh L4 --session ssd-l4 --stop-after
#
#   # 方式 B（新建单次实例；若在交互终端运行会自动调用 colab drivemount 挂载云盘，跑完自动 stop）：
#   bash scripts/colab_cli_baseline.sh L4
# ==============================================================================
set -euo pipefail

GPU_TARGET="L4"
REUSE_SESSION=""
STOP_AFTER="auto"

while [[ $# -gt 0 ]]; do
    case "$1" in
        L4|A100|T4|G4|H100|V100)
            GPU_TARGET="$1"
            shift
            ;;
        --session|-s)
            REUSE_SESSION="$2"
            shift 2
            ;;
        --stop-after)
            STOP_AFTER="1"
            shift
            ;;
        --keep-alive)
            STOP_AFTER="0"
            shift
            ;;
        *)
            echo "未知参数: $1" >&2
            echo "用法: bash scripts/colab_cli_baseline.sh [L4|A100|T4|G4] [--session <已挂载会话名>] [--stop-after|--keep-alive]" >&2
            exit 1
            ;;
    esac
done

LES_FILENAME="${LES_FILENAME:-Qwen3.6-35B-A3B-q4k.les.gguf}"
DRIVE_ROOT="${SSD_LLM_DRIVE_DIR:-/content/drive/MyDrive/ssd_llm}"
N_PREDICT="${N_PREDICT:-128}"
IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 1. 校验 GitHub origin 与当前 Commit（确保远端从 GitHub 拉取的是干净可复现版本）
RAW_ORIGIN="${GITHUB_REPO_URL:-$(git -C "${REPO_ROOT}" remote get-url origin 2>/dev/null || true)}"
if [[ -z "${RAW_ORIGIN}" ]]; then
    echo "错误：尚未配置 GitHub origin 远程仓库！" >&2
    echo "请先在终端运行一次：" >&2
    echo "  bash scripts/setup_github_remote.sh          # 创建私有仓库并推送" >&2
    echo "  bash scripts/setup_github_remote.sh --public # 或创建公开仓库免 Token 拉取" >&2
    exit 1
fi

# 将 git@github.com:owner/repo.git 标准化为 https://github.com/owner/repo.git 以便 Colab 远端拉取
HTTPS_REPO_URL="${RAW_ORIGIN}"
if [[ "${HTTPS_REPO_URL}" =~ ^git@github\.com:(.+)$ ]]; then
    HTTPS_REPO_URL="https://github.com/${BASH_REMATCH[1]}"
fi

GIT_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD)"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
GIT_SHORT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD)"

if [[ "${SKIP_GIT_PUSH:-0}" != "1" ]]; then
    echo "=== [1/5] 同步本地最新提交 (${GIT_SHORT_SHA}) 至 GitHub origin (${GIT_BRANCH}) ==="
    git -C "${REPO_ROOT}" push origin "${GIT_BRANCH}"
else
    echo "=== [1/5] 跳过 git push (SKIP_GIT_PUSH=1)，远端将检出提交 ${GIT_SHORT_SHA} ==="
fi

# 若仓库为私有，支持通过环境变量 GITHUB_TOKEN 或本机 gh auth token 注入一次性内存凭据
GH_TOKEN="${GITHUB_TOKEN:-}"
if [[ -z "${GH_TOKEN}" ]] && command -v gh >/dev/null 2>&1; then
    GH_TOKEN="$(gh auth token 2>/dev/null || true)"
fi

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

STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -n "${REUSE_SESSION}" ]]; then
    BENCH_SESSION="${REUSE_SESSION}"
    SHOULD_STOP="${STOP_AFTER}"
    if [[ "${SHOULD_STOP}" == "auto" ]]; then
        SHOULD_STOP="0"
    fi
else
    BENCH_SESSION="ssd-bench-${STAMP}"
    SHOULD_STOP="${STOP_AFTER}"
    if [[ "${SHOULD_STOP}" == "auto" ]]; then
        SHOULD_STOP="1"
    fi
fi

TMP_WORK="$(mktemp -d "/tmp/ssd_llm_colab_${STAMP}_XXXX")"
REMOTE_JOB_PY="${TMP_WORK}/remote_git_drive_job.py"
ACTIVE_EPHEMERAL=0

cleanup() {
    local exit_code=$?
    if [[ "${ACTIVE_EPHEMERAL}" == "1" && "${SHOULD_STOP}" == "1" ]]; then
        echo ""
        echo "=== [清理保护] 正在停止远端 Colab GPU 实例 (${BENCH_SESSION}) 停止扣费 ==="
        "${COLAB_BIN}" stop -s "${BENCH_SESSION}" >/dev/null 2>&1 || true
    fi
    rm -rf "${TMP_WORK}"
    exit "${exit_code}"
}
trap cleanup EXIT INT TERM

echo "=== [2/5] 检查 Colab CU 余额并准备会话 (${BENCH_SESSION}) ==="
"${COLAB_BIN}" usage

if [[ -z "${REUSE_SESSION}" ]]; then
    "${COLAB_BIN}" new -s "${BENCH_SESSION}" --gpu "${GPU_TARGET}"
    ACTIVE_EPHEMERAL=1
    if [[ -t 0 && "${MOUNT_DRIVE:-1}" == "1" ]]; then
        echo "检测到交互式终端，正在挂载 Google Drive (/content/drive) 以复用/归档云盘模型与结果 ..."
        if ! "${COLAB_BIN}" drivemount -s "${BENCH_SESSION}" /content/drive; then
            echo "错误：交互式 Google Drive 挂载失败，按固定工作流规范立即停止（拒绝回退临时盘盲跑）！" >&2
            exit 1
        fi
    fi
else
    echo "复用已有 Colab 会话: ${BENCH_SESSION} (结束后 stop=${SHOULD_STOP})"
    ACTIVE_EPHEMERAL=1
fi

cat <<EOF > "${REMOTE_JOB_PY}"
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

REPO_URL       = "${HTTPS_REPO_URL}"
GIT_SHA        = "${GIT_SHA}"
GIT_SHORT_SHA  = "${GIT_SHORT_SHA}"
GH_TOKEN       = "${GH_TOKEN}"
REPO_DIR       = Path("/content/ssd_llm")
DRIVE_ROOT     = Path("${DRIVE_ROOT}")
LOCAL_LES_PATH = Path("/content/${LES_FILENAME}")
STAMP          = "${STAMP}"
N_PREDICT      = int("${N_PREDICT}")
IO_THREADS     = int("${IO_THREADS}")
PROMPT_TEXT    = (
    "Explain how asynchronous NVMe SSD expert streaming hides PCIe and flash "
    "read latency during sparse Mixture-of-Experts LLM decoding."
)

gpu_line = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
parts = [x.strip() for x in gpu_line.split(",")]
gpu_name, gpu_cc, gpu_total_mib = parts[0], parts[1], float(parts[2])
gpu_slug = gpu_name.replace(" ", "_").replace("/", "_")
print(f"[Remote] GPU={gpu_name} (SM {gpu_cc}, {gpu_total_mib:.0f} MiB VRAM)", flush=True)
subprocess.run(["df", "-h", "/content"], check=False)

# 1. 从 GitHub 克隆 / 更新精确提交 (不把 Token 写入 .git/config)
git_env = os.environ.copy()
git_env["GIT_TERMINAL_PROMPT"] = "0"
git_extra_cfg = []
if GH_TOKEN and REPO_URL.startswith("https://github.com/"):
    import base64
    basic = base64.b64encode(f"x-access-token:{GH_TOKEN}".encode()).decode()
    git_extra_cfg = ["-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"]

if not (REPO_DIR / ".git").exists():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    print(f"[Remote 1/4] 从 GitHub 克隆仓库 {REPO_URL} ...", flush=True)
    subprocess.run(["git", *git_extra_cfg, "clone", REPO_URL, str(REPO_DIR)], env=git_env, check=True)
else:
    print(f"[Remote 1/4] 从 GitHub 拉取最新更新 {REPO_URL} ...", flush=True)
    subprocess.run(["git", "-C", str(REPO_DIR), *git_extra_cfg, "fetch", "origin"], env=git_env, check=True)

subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "--force", GIT_SHA], env=git_env, check=True)
verified_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"[Remote 1/4] 已检出精确代码提交: {verified_sha}", flush=True)

# 1.5 严格环境与云盘持久化门禁（未挂载且 rclone 不可写则重试 3 次后立即中止！）
subprocess.run([
    sys.executable, str(REPO_DIR / "scripts" / "colab_preflight.py"),
    "--require-gpu", "--drive-root", str(DRIVE_ROOT), "--rclone-remote", "gdrive:ssd_llm",
], check=True)

# 2. 准备 GGML_CUDA 二进制（优先从云盘 bin_cache 5 秒恢复，未命中仅编译一次并写回云盘）
cuda_build = REPO_DIR / "build-cuda"
bin_targets = ["llama-quantize", "llama-completion", "llama-cli", "llama-bench", "llama-perplexity"]
cache_hit = subprocess.run([
    sys.executable, str(REPO_DIR / "scripts" / "colab_bin_cache.py"), "restore",
    "--repo-dir", str(REPO_DIR), "--build-dir", str(cuda_build),
    "--drive-root", str(DRIVE_ROOT), "--rclone-remote", "gdrive:ssd_llm",
    "--targets", *bin_targets,
], check=False).returncode == 0
if not cache_hit:
    print("[Remote 2/4] 云盘未命中同提交二进制缓存，开始编译 GGML_CUDA (-j <= 6) ...", flush=True)
    subprocess.run([
        "cmake", "-B", str(cuda_build), "-S", str(REPO_DIR),
        "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_UI=OFF",
    ], check=True)
    subprocess.run([
        "cmake", "--build", str(cuda_build),
        "--target", *bin_targets,
        "-j", str(min(6, os.cpu_count() or 4)),
    ], check=True)
    subprocess.run([
        sys.executable, str(REPO_DIR / "scripts" / "colab_bin_cache.py"), "save",
        "--repo-dir", str(REPO_DIR), "--build-dir", str(cuda_build),
        "--drive-root", str(DRIVE_ROOT), "--rclone-remote", "gdrive:ssd_llm",
        "--targets", *bin_targets,
    ], check=True)

# 2.5 在真实 CUDA 硬件上首先执行 WP1+WP2 合成双架构 (olmoe + qwen35moe) 全链路零缺页与逐字节一致性回归断言
print("[Remote 2.5/4] 执行 CUDA 硬件端到端回归测试 (bench/verify_moe_pipeline.py) ...", flush=True)
verify_env = os.environ.copy()
verify_env["LLAMA_COMPLETION_BIN"] = str(cuda_build / "bin" / "llama-completion")
subprocess.run([sys.executable, str(REPO_DIR / "bench" / "verify_moe_pipeline.py")], env=verify_env, check=True)

# 3. 准备模型（优先从 Google Drive MyDrive/ssd_llm/models/ 缓存拷贝至本地 /content SSD；首次缺失则构建并回写云盘）
print("[Remote 3/4] 同步/准备 .les.gguf 模型 ...", flush=True)
subprocess.run([
    sys.executable, str(REPO_DIR / "scripts" / "prepare_les_model.py"),
    "--repo-dir", str(REPO_DIR),
    "--build-dir", str(cuda_build),
    "--local-path", str(LOCAL_LES_PATH),
    "--drive-root", str(DRIVE_ROOT),
], check=True)

# 4. 执行 O_DIRECT + CUDA 受限槽位 WP1+WP2 消融评测矩阵
OUT_DIR = Path(f"/content/bench_out_{STAMP}_{verified_sha}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
llama_cli = str(cuda_build / "bin" / "llama-completion")
model_mib = LOCAL_LES_PATH.stat().st_size / (1024 ** 2)
print(f"[Remote 4/4] 开始执行 Linux O_DIRECT + CUDA WP1+WP2 消融评测 ({model_mib:.0f} MiB, commit={verified_sha}) ...", flush=True)


def run_case(name: str, bank: int, win: int, lookahead: int,
             sweep_file: str = "", extra_env: dict | None = None):
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("LLAMA_MOE_"):
            del env[k]
    env["LLAMA_MOE_F_NOCACHE"] = "1"
    env["LLAMA_MOE_IO_THREADS"] = str(IO_THREADS)
    env["LLAMA_MOE_PROFILE_STAGES"] = "1"
    env["LLAMA_MOE_PROFILE_CSV"] = str(OUT_DIR / f"{name}_stages.csv")
    if bank > 0:
        env["LLAMA_MOE_DECODE_WINDOW"] = str(win)
        if lookahead <= 0:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "0"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = "0"
        else:
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH"] = "1"
            env["LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"] = str(lookahead)
    if sweep_file:
        env["LLAMA_MOE_SWEEP"] = sweep_file
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})

    cmd = [
        llama_cli, "-m", str(LOCAL_LES_PATH), "-ngl", "999",
        "--direct-io", "--no-jinja",
        "-p", PROMPT_TEXT, "-n", str(N_PREDICT), "--temp", "0", "-no-cnv",
    ]
    if bank > 0:
        cmd.extend(["--moe-slot-bank", str(bank)])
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
    print(f"\\n>>> 运行 {name} (bank={bank}, window={win}, lookahead={lookahead}, extra={extra_env or {}})", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    done[0] = True
    th.join(timeout=1.0)

    log_txt = (
        proc.stdout
        + f"\\n[bench_meta] GPU={gpu_name} GIT_COMMIT={verified_sha} PEAK_VRAM_MIB={peak_vram[0]:.1f} WALL_SEC={time.time()-t0:.2f} EXIT={proc.returncode}\\n"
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

# WP1+WP2 逐项消融对比：
run_case("01_B1_lru_noseed_win24", bank=128, win=24, lookahead=0,
         extra_env={"LLAMA_MOE_CACHE_POLICY": "lru", "LLAMA_MOE_PREFILL_SEED": "0"})
run_case("02_B1_lfu_seed_win24", bank=128, win=24, lookahead=0)
run_case("03_B1_lfu_seed_win32", bank=128, win=32, lookahead=0)

sweep_p = str(OUT_DIR / "sweep_win24_la8.txt")
run_case("04_B2_subpipe_win24_la8_kb0", bank=128, win=24, lookahead=8, sweep_file=sweep_p,
         extra_env={"LLAMA_MOE_MATMUL_SPLIT": "0"})
run_case("05_B2_subpipe_win24_la8_kb2", bank=128, win=24, lookahead=8,
         extra_env={"LLAMA_MOE_MATMUL_SPLIT": "2"})

skew_win = "0:32,1:32"
run_case("06_Commit2_untrained_win24_kb0", bank=128, win=24, lookahead=8,
         extra_env={"LLAMA_MOE_COMMIT_SPAN": "2", "LLAMA_MOE_LAYER_WINDOWS": skew_win, "LLAMA_MOE_MATMUL_SPLIT": "0"})
run_case("07_Commit2_untrained_win24_kb2", bank=128, win=24, lookahead=8,
         extra_env={"LLAMA_MOE_COMMIT_SPAN": "2", "LLAMA_MOE_LAYER_WINDOWS": skew_win, "LLAMA_MOE_MATMUL_SPLIT": "2"})

subprocess.run([
    sys.executable, str(REPO_DIR / "bench" / "parse_les_logs.py"), str(OUT_DIR),
    "--sweep", sweep_p,
    "--csv", str(OUT_DIR / "summary.csv"),
    "--md", str(OUT_DIR / "summary.md"),
], check=True)

# 强制将整套实验结果持久化归档至 Google Drive 挂载目录或 rclone gdrive:ssd_llm/results/
res_tag = f"colab_{gpu_slug}_{STAMP}_{verified_sha}"
if DRIVE_ROOT.parent.exists() and os.access(DRIVE_ROOT.parent, os.W_OK):
    drive_res = DRIVE_ROOT / "results" / res_tag
    drive_res.mkdir(parents=True, exist_ok=True)
    for f in sorted(OUT_DIR.iterdir()):
        shutil.copy2(f, drive_res / f.name)
    print(f"[Remote] 实验结果已强制归档至挂载云盘: {drive_res}", flush=True)
elif shutil.which("rclone") is not None:
    subprocess.run(["rclone", "copy", "-P", str(OUT_DIR), f"gdrive:ssd_llm/results/{res_tag}/"], check=True)
    print(f"[Remote] 实验结果已通过 rclone 强制归档至 gdrive:ssd_llm/results/{res_tag}/", flush=True)
else:
    raise RuntimeError("云盘通道缺失，无法完成结果归档！")

with tarfile.open("/content/bench_results.tar.gz", "w:gz") as tf:
    for f in sorted(OUT_DIR.iterdir()):
        tf.add(f, arcname=f.name)
print("[Remote] 全部评测完成，已生成 /content/bench_results.tar.gz", flush=True)
EOF

echo "=== [3/5] 远端从 GitHub 检出 ${GIT_SHORT_SHA}、从云盘同步模型并运行 O_DIRECT 评测 ==="
"${COLAB_BIN}" exec -s "${BENCH_SESSION}" -f "${REMOTE_JOB_PY}"

LOCAL_RES_DIR="${REPO_ROOT}/bench/results/colab_${GPU_TARGET}_${STAMP}_${GIT_SHORT_SHA}"
mkdir -p "${LOCAL_RES_DIR}"
echo "=== [4/5] 拉回评测日志与汇总表至本机 ${LOCAL_RES_DIR} ==="
"${COLAB_BIN}" download -s "${BENCH_SESSION}" "/content/bench_results.tar.gz" "${LOCAL_RES_DIR}/bench_results.tar.gz"
tar -xzf "${LOCAL_RES_DIR}/bench_results.tar.gz" -C "${LOCAL_RES_DIR}"
rm -f "${LOCAL_RES_DIR}/bench_results.tar.gz"

if [[ "${SHOULD_STOP}" == "1" ]]; then
    echo "=== [5/5] 释放 Colab GPU 实例 (${BENCH_SESSION}) ==="
    "${COLAB_BIN}" stop -s "${BENCH_SESSION}"
    ACTIVE_EPHEMERAL=0
else
    echo "=== [5/5] 保留持久会话 (${BENCH_SESSION}) 在线；不用时请执行: ${COLAB_BIN} stop -s ${BENCH_SESSION} ==="
fi

cat "${LOCAL_RES_DIR}/summary.md"
