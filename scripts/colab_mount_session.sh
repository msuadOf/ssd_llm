#!/usr/bin/env bash
# ==============================================================================
# 创建持久挂载 Google Drive (/content/drive) 的 Colab GPU 会话
#
# 说明：
#   `colab drivemount` 需要人工在终端点击一次浏览器 OAuth 授权。
#   在本地终端 (或 tmux 窗格) 执行一次本脚本后，会话即完成 Google Drive 挂载；
#   后续无论是人工还是 `agy` Agent，都可直接运行：
#     bash scripts/colab_cli_baseline.sh L4 --session ssd-l4
#   全程从 GitHub 拉最新代码、从云盘 `MyDrive/ssd_llm/models/` 秒级复用 19GiB `.les.gguf`
#   并将测试日志自动归档回 `MyDrive/ssd_llm/results/`！
#
# 用法：
#   bash scripts/colab_mount_session.sh L4 ssd-l4
#   bash scripts/colab_mount_session.sh A100 ssd-a100
# ==============================================================================
set -euo pipefail

GPU_TARGET="${1:-L4}"
SESSION_NAME="${2:-ssd-$(echo "${GPU_TARGET}" | tr '[:upper:]' '[:lower:]')}"

export PYTHON_KEYRING_BACKEND="${PYTHON_KEYRING_BACKEND:-keyrings.alt.file.PlaintextKeyring}"
if [[ -x "/Users/asuad/.gemini/users/user1/.local/bin/colab" ]]; then
    export HOME="/Users/asuad/.gemini/users/user1"
    COLAB_BIN="/Users/asuad/.gemini/users/user1/.local/bin/colab"
elif command -v colab >/dev/null 2>&1; then
    COLAB_BIN="$(command -v colab)"
else
    echo "错误：未找到 colab CLI。" >&2
    exit 1
fi

echo "=== [1/3] 创建 / 连接 Colab GPU 会话 (${SESSION_NAME}, --gpu ${GPU_TARGET}) ==="
"${COLAB_BIN}" new -s "${SESSION_NAME}" --gpu "${GPU_TARGET}"

echo "=== [2/3] 挂载 Google Drive 至远端 /content/drive (请在浏览器完成一次授权) ==="
"${COLAB_BIN}" drivemount -s "${SESSION_NAME}" /content/drive

echo "=== [3/3] 初始化云盘目录 /content/drive/MyDrive/ssd_llm/{models,checkpoints,results,notebooks} ==="
"${COLAB_BIN}" exec -s "${SESSION_NAME}" -c "mkdir -p /content/drive/MyDrive/ssd_llm/{models,checkpoints,results,notebooks} && ls -la /content/drive/MyDrive/ssd_llm"

echo ""
echo "挂载就绪！现在可直接运行："
echo "  bash scripts/colab_cli_baseline.sh ${GPU_TARGET} --session ${SESSION_NAME}"
echo "实验全部结束后请记得释放计费实例："
echo "  ${COLAB_BIN} stop -s ${SESSION_NAME}"
