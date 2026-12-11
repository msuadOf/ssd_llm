#!/usr/bin/env bash
# ==============================================================================
# tmux 主窗格驱动脚本：检查 Colab 登录态 -> 自动匹配 agy 中的 hy 模型 -> 启动交互监控
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/opt/homebrew/bin:/usr/local/bin:/Users/asuad/.local/bin:$PATH"
cd "${REPO_ROOT}"

KEYRING_FILE="/Users/asuad/.gemini/users/user1/.local/share/python_keyring/keyring_pass.cfg"

echo "======================================================================"
echo "  SSD-LLM Baseline x Colab L4 自动化监控台 (agy CLI + hy 模型)"
echo "  工作目录: ${REPO_ROOT}"
echo "======================================================================"

# 1) 检查 Colab CLI 首次 OAuth 登录态
if ! [[ -f "${KEYRING_FILE}" ]] || ! grep -q "google-colab-cli" "${KEYRING_FILE}" 2>/dev/null; then
    echo ""
    echo "[步骤 1/3] 首次使用 Colab CLI，请先完成一次 Google 账号授权："
    echo "  -> 按住 Cmd 点击下方 https://accounts.google.com/... 链接，粘贴授权码回车即可。"
    echo ""
    colab usage || true
fi

echo ""
echo "[步骤 1/3] 验证 Colab CLI 账户状态："
colab usage || true

# 2) 检查 agy CLI 登录态并自动解析 hy 模型 ID
echo ""
echo "[步骤 2/3] 查询 agy CLI 模型列表以匹配 hy 模型..."
MODELS_OUT="$(/opt/homebrew/bin/agy models 2>&1 || true)"

if echo "${MODELS_OUT}" | grep -qi "Please sign in"; then
    echo ""
    echo "提示：当前 tmux 环境下的 agy 尚未登录（若你本机终端原本已登录 agy，"
    echo "可在外部终端运行 'bash ${SCRIPT_DIR}/start_tmux_agy_l4.sh --rebuild' 直接复用本机登录态；"
    echo "或者现在按提示在此处完成一次 agy 登录，登录完成后输入 /exit 继续启动任务）："
    echo ""
    /opt/homebrew/bin/agy || true
    MODELS_OUT="$(/opt/homebrew/bin/agy models 2>&1 || true)"
fi

echo "${MODELS_OUT}"

HY_MODEL="${AGY_MODEL:-}"
if [[ -z "${HY_MODEL}" ]]; then
    HY_MODEL="$(python3 - "${MODELS_OUT}" <<'PY'
import re, sys
text = sys.argv[1]
tokens = []
for line in text.splitlines():
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9._/-]{1,60}", line):
        low = tok.lower()
        if low in ("hy", "hunyuan") or low.startswith(("hy-", "hy_", "hunyuan-", "hunyuan_", "tencent/")) or "/hy-" in low or "hunyuan" in low:
            tokens.append(tok)
print(tokens[0] if tokens else "hy")
PY
)"
fi

echo ""
echo "[步骤 3/3] 已选定模型: ${HY_MODEL}，正在启动 agy 自动执行与监控 Colab L4 基线评测..."
echo ""

read -r -d '' AGY_TASK <<'EOF' || true
你正在 /Users/asuad/workplace/graduation/code/ssd_llm 仓库中负责全程执行并监控 Qwen3.6-35B-A3B 统一 Q4_K 在 Google Colab L4 GPU 上的 SSD 流式专家推理 Baseline 实验。

环境与关键约束：
1. 当前 PATH 中的 `colab` 命令已封装好持久化认证钥匙串，可直接无交互执行 `colab usage`、`colab sessions`、`colab new`、`colab upload`、`colab exec`、`colab ssh -s <name> -- <cmd>`、`colab download`、`colab stop`。严禁调用需要人工交互的 `colab drivemount`、`colab auth` 或无参数的 `colab repl`/`colab ssh`。
2. 仓库已准备好完整的全自动脚本 `scripts/colab_cli_baseline.sh` 与日志解析器 `bench/parse_les_logs.py`（也可以拆步调用 `colab` CLI 以便更细粒度地监控长耗时编译、HuggingFace 下载、统一 Q4_K 量化、`convert_les_gguf.py pack --model ... --out ...` 校验及 `LLAMA_MOE_F_NOCACHE=1 --direct-io` 下的 B1/B2/Sweep 矩阵运行）。
3. 请立即开始在 Colab L4 (`--gpu L4`) 上执行并全程盯盘监控：
   - 实时跟踪编译、模型下载打包与 6 组受限窗口实验（B1: win=16/24/32 lookahead=0；B2: win=16/24/32 lookahead=8 + LLAMA_MOE_SWEEP 路由轨迹导出）的进度；
   - 若中途某步遇到网络抖动或小报错，在同一台已分配的 L4 实例上排查重试，避免重复销毁重建浪费下载时间；
   - 全部跑完后把 `/content/bench_out` 下的所有 `.log` 与 `sweep_win24_la8.txt` 拉回本机 `bench/results/`，运行 `python3 bench/parse_les_logs.py` 生成 `summary.md` 与 `summary.csv`；
   - 无论成功或异常退出，最后必须执行 `colab stop` 并用 `colab sessions` 确认活跃实例数为 0，绝不空烧 Compute Units！
EOF

/opt/homebrew/bin/agy \
    --model "${HY_MODEL}" \
    --mode auto \
    --dangerously-skip-permissions \
    -i "${AGY_TASK}"

echo ""
echo "=== agy 会话已退出（保留当前 bash 窗格以便查看输出；可随时按 Ctrl+B D 脱离 tmux）==="
exec bash
