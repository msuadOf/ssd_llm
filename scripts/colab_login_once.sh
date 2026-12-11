#!/usr/bin/env bash
# ==============================================================================
# 一次性 Google Colab CLI 授权脚本（在本机系统终端 Terminal / iTerm2 运行一次即可）
#
# 作用：将 OAuth 刷新令牌保存在 Antigravity 沙箱可见的 keyrings.alt 存储中，
#       使授权码全程不经过聊天记录，授权完成后 Agent 即可全自动调用 colab CLI。
# ==============================================================================
set -euo pipefail

export HOME="/Users/asuad/.gemini/users/user1"
export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
COLAB_BIN="/Users/asuad/.gemini/users/user1/.local/bin/colab"

if [[ ! -x "${COLAB_BIN}" ]]; then
    echo "错误：未找到 ${COLAB_BIN}，请先等待 Agent 安装 google-colab-cli。" >&2
    exit 1
fi

echo "=== 正在启动 Google Colab CLI 一次性浏览器授权 ==="
echo "1. 按住 Cmd 点击下方输出的 https://accounts.google.com/... 链接在浏览器中登录并同意授权；"
echo "2. 将页面显示的授权码粘贴到下方 'Enter the authorization code:' 提示处回车；"
echo "3. 看到 Current balance (Compute Units 余额) 即代表授权成功！"
echo ""

"${COLAB_BIN}" usage
echo ""
"${COLAB_BIN}" sessions
echo ""
echo "=== 授权已持久化！现在回到对话框告诉助手『已登录』即可全自动开跑 Colab 基线 ==="
