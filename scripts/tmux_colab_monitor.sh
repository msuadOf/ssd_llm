#!/usr/bin/env bash
# ==============================================================================
# tmux 副窗格实时监控面板：每 15 秒刷新 Colab CU 消耗、活跃会话与本地回传日志进度
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${SCRIPT_DIR}/bin:/opt/homebrew/bin:/usr/local/bin:/Users/asuad/.local/bin:$PATH"
KEYRING_FILE="/Users/asuad/.gemini/users/user1/.local/share/python_keyring/keyring_pass.cfg"

while true; do
    clear
    echo "================ Colab L4 & Baseline 实时监控 ($(date '+%H:%M:%S')) ================"
    if [[ -f "${KEYRING_FILE}" ]] && grep -q "google-colab-cli" "${KEYRING_FILE}" 2>/dev/null; then
        echo "[Colab 算力余额与实时费率]"
        colab usage 2>&1 || true
        echo ""
        echo "[Colab 活跃实例列表]"
        colab sessions 2>&1 || true
    else
        echo "[等待授权] 请先在主窗格完成一次性 Google Colab OAuth 授权码粘贴..."
    fi

    echo ""
    echo "[本地 bench/results 最新回传结果]"
    LATEST_DIR="$(ls -td "${REPO_ROOT}"/bench/results/colab_* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${LATEST_DIR}" && -d "${LATEST_DIR}" ]]; then
        echo "目录: ${LATEST_DIR}"
        ls -lh "${LATEST_DIR}" | tail -n 8
        if [[ -f "${LATEST_DIR}/summary.md" ]]; then
            echo ""
            head -n 16 "${LATEST_DIR}/summary.md"
        fi
    else
        echo "暂未回传本地结果目录（远端运行完成后自动下载至 bench/results/）"
    fi
    sleep 15
done
