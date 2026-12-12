#!/usr/bin/env bash
# ==============================================================================
# 本地 Mac / 远程 Linux (/data2 服务器、4090 服务器) 与 Google Drive (MyDrive/ssd_llm/) 双向同步工具
#
# 依赖：rclone (macOS: `brew install rclone`；Ubuntu: `sudo apt install rclone` -> `rclone config` 配置名默认 `gdrive`)
#
# 用法：
#   bash scripts/drive_sync.sh status                           # 查看云盘 ssd_llm 目录内容与体积
#   bash scripts/drive_sync.sh pull-models /data2/ssd_llm/models # 从云盘拉取 .les.gguf 模型到服务器/外置SSD
#   bash scripts/drive_sync.sh push-models /data2/ssd_llm/models # 将服务器打包好的 .les.gguf 上传到云盘
#   bash scripts/drive_sync.sh pull-results                     # 将云盘全部实验归档同步回本地 bench/results/
#   bash scripts/drive_sync.sh push-results                     # 将本地 bench/results/ 同步备份到云盘
#   bash scripts/drive_sync.sh sync-checkpoints ./train/checkpoints
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive:ssd_llm}"
ACTION="${1:-status}"
TARGET_PATH="${2:-}"

if ! command -v rclone >/dev/null 2>&1; then
    echo "错误：未检测到 rclone。请先安装并配置 Google Drive 远端 (名称: gdrive)：" >&2
    echo "  macOS : brew install rclone && rclone config" >&2
    echo "  Linux : curl https://rclone.org/install.sh | sudo bash && rclone config" >&2
    exit 1
fi

case "${ACTION}" in
    status)
        echo "=== Google Drive (${RCLONE_REMOTE}) 目录概览 ==="
        rclone lsd "${RCLONE_REMOTE}"
        echo ""
        echo "--- models/ ---"
        rclone ls "${RCLONE_REMOTE}/models" || true
        echo ""
        echo "--- checkpoints/ ---"
        rclone ls "${RCLONE_REMOTE}/checkpoints" || true
        echo ""
        echo "--- results/ ---"
        rclone lsd "${RCLONE_REMOTE}/results" || true
        ;;
    pull-models)
        DEST="${TARGET_PATH:-${REPO_ROOT}/models}"
        mkdir -p "${DEST}"
        rclone copy --progress --transfers 4 "${RCLONE_REMOTE}/models" "${DEST}"
        ;;
    push-models)
        SRC="${TARGET_PATH:?请指定包含 .les.gguf 的本地/服务器模型目录路径}"
        rclone copy --progress --transfers 2 "${SRC}" "${RCLONE_REMOTE}/models" --include "*.gguf" --include "*.meta.json"
        ;;
    pull-results)
        DEST="${TARGET_PATH:-${REPO_ROOT}/bench/results}"
        mkdir -p "${DEST}"
        rclone copy --progress "${RCLONE_REMOTE}/results" "${DEST}"
        ;;
    push-results)
        SRC="${TARGET_PATH:-${REPO_ROOT}/bench/results}"
        rclone copy --progress "${SRC}" "${RCLONE_REMOTE}/results" --exclude ".gitkeep" --exclude "*.md.tmp"
        ;;
    sync-checkpoints)
        CKPT_DIR="${TARGET_PATH:-${REPO_ROOT}/train/checkpoints}"
        mkdir -p "${CKPT_DIR}"
        rclone copy --progress "${CKPT_DIR}" "${RCLONE_REMOTE}/checkpoints"
        ;;
    *)
        echo "未知子命令: ${ACTION}" >&2
        echo "支持子命令: status | pull-models | push-models | pull-results | push-results | sync-checkpoints" >&2
        exit 1
        ;;
esac
