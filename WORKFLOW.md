# GitHub + Google Drive 跨平台协同工作流说明

为彻底消除每次评测重新打包上传 `.tar.gz` 源码、重复从 HuggingFace 拉取 38 GB 源权重重跑量化打包的低效流程，项目采用 **GitHub 管轻量代码 + Google Drive (`MyDrive/ssd_llm/`) 管大模型与实验归档** 的双通道架构。

## 1. 职责边界

| 内容类型 | 唯一权威存储位置 | 同步工具与机制 |
| :--- | :--- | :--- |
| C++ 推理引擎、Python 训练/评测脚本、设计文档 | GitHub 远程仓库 (`origin`) | `git push` / `git clone` / `git fetch` + 精确 `commit SHA` 锁定 |
| `.les.gguf` 专家主序打包模型、`la2` 路由器 `.gguf` | Google Drive `MyDrive/ssd_llm/models/` | `scripts/prepare_les_model.py`（自动指纹校验 + 暂存至本地高速 SSD） |
| Stage A / Stage B 前瞻路由器训练检查点 | Google Drive `MyDrive/ssd_llm/checkpoints/` | Colab 云盘挂载直写 / 服务器 `scripts/drive_sync.sh` |
| 基准测试原始 `.log`、`sweep_*.txt`、`summary.csv/md` | Google Drive `MyDrive/ssd_llm/results/` | `colab_bench.sh` / `colab_cli_baseline.sh` 自动按 `commit SHA` 归档 |

> **关键防坑规则**：Google Drive FUSE 挂载路径（`/content/drive/...`）受网络带宽限流且不支持 Linux `O_DIRECT`。所有脚本均只在云盘做**冷存储与缓存复用**，推理前自动拷贝到算力节点本地 ext4/APFS NVMe SSD（如 Colab `/content/`），再开启 `LLAMA_MOE_F_NOCACHE=1 --direct-io`。

## 2. 本地 Mac 首次绑定 GitHub 远程仓库（仅需一次）

在本地终端进入 `/Users/asuad/workplace/graduation/code/ssd_llm` 执行：

```bash
# 方式 A：使用本机已登录的 gh CLI 自动创建私有仓库并推送 main 分支
bash scripts/setup_github_remote.sh

# 方式 B：创建公开仓库（Colab / 服务器可免 Token 直接 git clone）
bash scripts/setup_github_remote.sh --public

# 方式 C：绑定你在网页端建好的 GitHub 仓库地址
bash scripts/setup_github_remote.sh https://github.com/<你的用户名>/ssd_llm.git
```

## 3. Google Colab 两种运行路径

### 路径 A：本地终端 / `tmux` 命令行驱动（`colab` CLI）

1. 在本地交互终端运行一次会话创建与云盘挂载授权：
   ```bash
   bash scripts/colab_mount_session.sh L4 ssd-l4
   ```
2. 之后本机改完代码提交后，你或 `tmux` 中的 `agy` 直接运行：
   ```bash
   bash scripts/colab_cli_baseline.sh L4 --session ssd-l4
   ```
   脚本会自动将本地最新提交 `git push origin`，令远端实例从 GitHub 检出精确 `commit SHA`，从 `/content/drive/MyDrive/ssd_llm/models/` 秒级检测并暂存 `.les.gguf` 到 `/content/`（仅首次缺失时自动量化打包并永久回写云盘），跑完实验后将结果同时归档到云盘 `MyDrive/ssd_llm/results/` 与本机 `bench/results/`。
3. 当天实验全部结束后释放实例（或在上一条命令加 `--stop-after`）：
   ```bash
   colab stop -s ssd-l4
   ```

### 路径 B：Google Colab 网页端交互运行

在 Colab 网页端新建一个 L4 / A100 / T4 GPU Notebook，只需运行以下 3 行即可完成云盘挂载、GitHub 拉取编译、模型缓存暂存与 `O_DIRECT` 评测归档：

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<你的用户名>/ssd_llm.git /content/ssd_llm || git -C /content/ssd_llm pull --ff-only
!bash /content/ssd_llm/scripts/colab_bench.sh
```

## 4. `/data2` 服务器、4090 服务器与本地外置 SSD 同步

在 Linux 服务器或本地安装并配置 `rclone`（远端名设为 `gdrive`）后，直接通过 `scripts/drive_sync.sh` 与云盘交互：

```bash
# 查看云盘 ssd_llm 目录下的模型与实验结果列表
bash scripts/drive_sync.sh status

# 在 /data2 CPU 服务器离线打包好新模型后一键推上云盘供 Colab / 4090 复用
bash scripts/drive_sync.sh push-models /data2/home/baiyifan/data2/gra_workdir/models

# 在 4090 服务器或本地外置移动 SSD 拉取云盘已打包好的 .les.gguf
bash scripts/drive_sync.sh pull-models /path/to/local_nvme_models

# 将云盘所有历史实验结果同步回本机 bench/results/
bash scripts/drive_sync.sh pull-results
```
