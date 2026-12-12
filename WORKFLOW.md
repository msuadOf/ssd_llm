# GitHub + Google Drive 跨平台协同工作流说明

项目采用 **GitHub 统一托管全部代码与 Colab `.ipynb` 工作簿 + Google Drive (`MyDrive/ssd_llm/`) 仅存大模型权重与实验结果** 的架构：

- **Colab 直接连 GitHub（不在云盘存 `.ipynb` 副本）**：Google Colab 原生支持直接连接你的 GitHub 账号（`文件 -> 打开笔记本 -> GitHub`，或直接访问 `https://colab.research.google.com/github/<你的用户名>/ssd_llm/blob/main/notebooks/colab_bench.ipynb`），在 Colab 网页端修改笔记本后也可直接 `在 GitHub 中保存副本 (Save a copy in GitHub)`，彻底避免云盘与 Git 仓库双端版本分裂。
- **云盘只存大体积二进制与实验归档**：`MyDrive/ssd_llm/models/`（`18.98 GiB` `.les.gguf` 与 `la2` 路由器权重）、`checkpoints/`、`results/`。

## 1. 职责边界

| 内容类型 | 唯一权威存储位置 | Colab / 服务器使用方式 |
| :--- | :--- | :--- |
| C++ 推理引擎、脚本、`notebooks/colab_bench.ipynb` | **GitHub (`origin`)** | Colab 原生直接打开 GitHub 上的 `.ipynb`；实例内 `git clone` / `git pull` 编译 C++ |
| `.les.gguf` 打包模型、`la2` 路由器 `.gguf` | **Google Drive `MyDrive/ssd_llm/models/`** | `prepare_les_model.py` 自动从云盘暂存至本地 `/content` SSD 跑 `O_DIRECT` |
| Stage A / Stage B 前瞻路由器训练检查点 | **Google Drive `MyDrive/ssd_llm/checkpoints/`** | Colab `drive.mount('/content/drive')` 直写 / 服务器 `rclone` 同步 |
| 基准测试 `.log`、`sweep_*.txt`、`summary.csv/md` | **Google Drive `MyDrive/ssd_llm/results/`** | `colab_bench.sh` 自动按 `commit SHA` 归档至云盘 |

> **关键细节说明（为什么 `notebooks/colab_bench.ipynb` 第 2 格还有一步 `git clone`）**：
> Colab 原生从 GitHub 打开 `notebooks/colab_bench.ipynb` 时，浏览器只会把该 `.ipynb` 文件本身加载进编辑器，**不会**自动把仓库里的 `src/`、`ggml/`、`CMakeLists.txt` 等 C++ 源文件克隆进虚拟机 `/content/` 目录。
> - 若仓库设为 **`--public`**（仓库仅含基于开源 `llama.cpp` 的纯代码，无任何权重或个人数据），Colab 打开 `.ipynb` 和虚拟机内 `git clone` **全程免密、零配置**；
> - 若设为 **`--private`**，Colab 网页端勾选 *Include private repos* 即可直接打开 `.ipynb`，虚拟机内拉取 C++ 源码则可在 Colab 左侧钥匙图标（Secrets）配置访问凭据。

## 2. 首次推上 GitHub（仅需一次）

在本地终端 `/Users/asuad/workplace/graduation/code/ssd_llm` 执行：

```bash
# 推荐：创建公开纯代码仓，自动将你的 GitHub 用户名写进 notebooks/colab_bench.ipynb 并输出 Colab 直连地址
bash scripts/setup_github_remote.sh --public

# 或创建私有代码仓
bash scripts/setup_github_remote.sh
```

推送完成后：
1. **Colab 原生直连 GitHub（最省心，无需本机挂 CLI 会话）**：直接点开脚本输出的 `https://colab.research.google.com/github/<你的用户名>/ssd_llm/blob/main/notebooks/colab_bench.ipynb`（或在 Colab 菜单点 `文件 -> 打开笔记本 -> GitHub` 选中该仓库），点 **全部运行** 即可一键完成 `drive.mount('/content/drive')`、拉取编译 C++、复用云盘模型并将结果写回 `MyDrive/ssd_llm/results/`。
2. **本地终端 / `tmux` CLI 驱动（可选）**：运行一次 `bash scripts/colab_mount_session.sh L4 ssd-l4` 后，可通过 `bash scripts/colab_cli_baseline.sh L4 --session ssd-l4` 命令行驱动。
3. **`/data2` 与 4090 服务器同步**：代码直接 `git pull`，模型与结果用 `bash scripts/drive_sync.sh pull-models` / `pull-results`。
