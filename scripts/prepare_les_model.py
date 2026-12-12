#!/usr/bin/env python3
"""
SSD-LLM 模型准备与云盘 (`MyDrive/ssd_llm/models/` 或 `rclone gdrive:ssd_llm/models/`) 强持久化同步工具

核心契约（杜绝无云盘时静默在临时盘反复重建）：
1. 默认强制要求云盘持久化通道就绪（挂载路径 `/content/drive/MyDrive/ssd_llm` 或 `rclone` 远端 `gdrive:ssd_llm`
   至少其一可读写）；若均不可用，立即报错退出（除非本地调试显式传入 `--allow-ephemeral-only`）。
2. 优先检查云盘 `models/<les_filename>` 是否已有打包并校验好的 `.les.gguf`：
   - 若命中云盘缓存：拉取至算力节点本地高速 SSD（如 `/content/`）并校验大小与首尾 4MiB SHA256 指纹；
3. 若云盘尚无该 `.les.gguf`（全局仅首次构建一次）：
   - 从 HuggingFace 拉取源模型并量化为统一专家量化类型；
   - 调用 `tools/moe/convert_les_gguf.py` 执行 `16 KiB` 页对齐 `pack` 与逐字节 `verify`；
   - 立即同步写回云盘 `models/` 并强校验远端文件字节数一致（失败即报错，绝不吞异常！）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def copy_with_progress(src: Path, dst: Path, chunk_bytes: int = 64 * 1024 * 1024) -> None:
    total = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.name + ".part")
    copied = 0
    t0 = time.time()
    last_log = t0

    print(f"[model-sync] 开始拷贝: {src} -> {dst} ({total / (1024 ** 3):.2f} GiB)", flush=True)
    with src.open("rb") as fsrc, tmp_dst.open("wb") as fdst:
        while True:
            buf = fsrc.read(chunk_bytes)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
            now = time.time()
            if now - last_log >= 5.0 or copied == total:
                elapsed = max(now - t0, 1e-6)
                mib_s = (copied / (1024 ** 2)) / elapsed
                pct = 100.0 * copied / max(total, 1)
                print(
                    f"  进度: {pct:5.1f}% ({copied / (1024 ** 3):.2f} / {total / (1024 ** 3):.2f} GiB, {mib_s:.1f} MiB/s)",
                    flush=True,
                )
                last_log = now
        fdst.flush()
        os.fsync(fdst.fileno())

    os.replace(tmp_dst, dst)
    elapsed = max(time.time() - t0, 1e-6)
    print(
        f"[model-sync] 拷贝完成: {dst} ({total / (1024 ** 3):.2f} GiB, 耗时 {elapsed:.1f}s, "
        f"均速 {(total / (1024 ** 2)) / elapsed:.1f} MiB/s)",
        flush=True,
    )


def compute_fast_fingerprint(path: Path, sample_bytes: int = 4 * 1024 * 1024) -> dict:
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        head = f.read(sample_bytes)
        h.update(head)
        if size > sample_bytes:
            f.seek(max(0, size - sample_bytes))
            h.update(f.read(sample_bytes))
    return {
        "filename": path.name,
        "size_bytes": size,
        "head_tail_4mib_sha256": h.hexdigest(),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def rclone_available(rclone_remote: str) -> bool:
    if shutil.which("rclone") is None:
        return False
    prefix = rclone_remote.split(":", 1)[0] + ":"
    try:
        remotes = [r.strip() for r in subprocess.check_output(["rclone", "listremotes"], text=True, timeout=15).splitlines()]
        return prefix in remotes
    except Exception:
        return False


def rclone_remote_file_size(remote_file: str) -> int:
    try:
        out = subprocess.check_output(["rclone", "size", "--json", remote_file], text=True, timeout=30)
        data = json.loads(out)
        if int(data.get("count", 0)) >= 1:
            return int(data.get("bytes", 0))
    except Exception:
        pass
    return -1


def verify_against_meta(local_file: Path, meta_file: Path) -> None:
    if not meta_file.exists():
        return
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    cur_fp = compute_fast_fingerprint(local_file)
    if (
        meta.get("size_bytes") != cur_fp["size_bytes"]
        or meta.get("head_tail_4mib_sha256") != cur_fp["head_tail_4mib_sha256"]
    ):
        raise RuntimeError(f"模型指纹校验不匹配: {local_file} vs {meta_file}")
    print(f"[model-sync] 模型指纹校验通过 ({cur_fp['head_tail_4mib_sha256'][:16]}...)", flush=True)


def persist_to_cloud(
    local_path: Path,
    fp: dict,
    drive_mounted: bool,
    drive_model_path: Path,
    drive_meta_path: Path,
    use_rclone: bool,
    rclone_models_dir: str,
) -> None:
    local_meta = local_path.with_name(f"{local_path.name}.meta.json")
    local_meta.write_text(json.dumps(fp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if drive_mounted:
        print(f"[model-sync] 正在归档至挂载 Google Drive: {drive_model_path}", flush=True)
        copy_with_progress(local_path, drive_model_path)
        shutil.copy2(local_meta, drive_meta_path)
        if drive_model_path.stat().st_size != local_path.stat().st_size:
            raise RuntimeError("挂载云盘归档后文件大小不一致！")
        print(f"[model-sync] 已确认归档至挂载云盘: {drive_model_path}", flush=True)
    elif use_rclone:
        remote_model = f"{rclone_models_dir}/{local_path.name}"
        remote_meta = f"{rclone_models_dir}/{local_meta.name}"
        print(f"[model-sync] 正在通过 rclone 归档至云盘: {remote_model}", flush=True)
        subprocess.run(["rclone", "mkdir", rclone_models_dir], check=True)
        subprocess.run(["rclone", "copyto", "-P", str(local_path), remote_model], check=True)
        subprocess.run(["rclone", "copyto", str(local_meta), remote_meta], check=True)
        rem_bytes = rclone_remote_file_size(remote_model)
        if rem_bytes != local_path.stat().st_size:
            raise RuntimeError(
                f"rclone 归档校验失败: 远端大小 {rem_bytes} != 本地大小 {local_path.stat().st_size}"
            )
        print(f"[model-sync] rclone 云盘归档校验通过 ({rem_bytes / (1024 ** 3):.2f} GiB)!", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="准备 .les.gguf 模型并强制与 Google Drive / rclone 同步")
    ap.add_argument("--repo-dir", type=Path, required=True, help="ssd_llm 仓库根目录")
    ap.add_argument("--build-dir", type=Path, default=None, help="CMake 编译目录（含 bin/llama-quantize）")
    ap.add_argument("--local-path", type=Path, default=Path("/content/Qwen3.6-35B-A3B-q4k.les.gguf"),
                    help="本地高速 SSD 上的目标 .les.gguf 路径")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/ssd_llm"),
                    help="Google Drive 挂载根目录")
    ap.add_argument("--rclone-remote", default="gdrive:ssd_llm",
                    help="未挂载 FUSE Drive 时使用的 rclone 云盘根路径")
    ap.add_argument("--hf-repo", default="bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", help="源 GGUF HuggingFace 仓库")
    ap.add_argument("--hf-q8-file", default="Qwen_Qwen3.6-35B-A3B-Q8_0.gguf", help="源高精度 GGUF 文件名")
    ap.add_argument("--hf-imatrix", default="Qwen_Qwen3.6-35B-A3B-imatrix.gguf", help="重要性矩阵文件名（无则留空）")
    ap.add_argument("--quant-preset", default="Q4_K_M", help="主干非专家张量量化预设")
    ap.add_argument("--expert-type", default="q4_k", help="路由专家统一量化类型")
    ap.add_argument("--align", type=int, default=16384, help="LES 打包页对齐字节数（默认 16384）")
    ap.add_argument("--min-valid-gib", type=float, default=2.5, help="有效模型最小体积阈值 (GiB)")
    ap.add_argument("--allow-ephemeral-only", action="store_true",
                    help="仅限本地测试：允许无云盘挂载也无 rclone 时在本地磁盘单独构建")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    build_dir = (args.build_dir or (repo_dir / "build-cuda")).resolve()
    local_path = args.local_path.resolve()
    min_bytes = int(args.min_valid_gib * (1024 ** 3))

    # 强制先跑云盘连通性预检（含自动安装 rclone 与 3 次重试）
    preflight_py = repo_dir / "scripts" / "colab_preflight.py"
    if preflight_py.exists() and not args.allow_ephemeral_only:
        pf_cmd = [
            sys.executable, str(preflight_py),
            "--drive-root", str(args.drive_root),
            "--rclone-remote", args.rclone_remote,
            "--fast-dir", str(local_path.parent),
        ]
        if subprocess.run(pf_cmd, check=False).returncode != 0:
            raise RuntimeError("云盘环境预检未通过，拒绝在无持久化保障的临时盘上构建模型！")

    drive_mounted = args.drive_root.parent.exists() and os.access(args.drive_root.parent, os.W_OK)
    use_rclone = (not drive_mounted) and rclone_available(args.rclone_remote)

    if not drive_mounted and not use_rclone and not args.allow_ephemeral_only:
        raise RuntimeError(
            f"未检测到挂载云盘 ({args.drive_root}) 且 rclone ({args.rclone_remote}) 不可用；"
            "已按固定工作流规范停止，请先挂载云盘或部署 rclone 配置！"
        )

    drive_models_dir = args.drive_root / "models"
    drive_model_path = drive_models_dir / local_path.name
    drive_meta_path = drive_models_dir / f"{local_path.name}.meta.json"
    rclone_models_dir = f"{args.rclone_remote.rstrip('/')}/models"

    if drive_mounted:
        for sub in ("models", "checkpoints", "results", "bin_cache"):
            (args.drive_root / sub).mkdir(parents=True, exist_ok=True)
        print(f"[model-sync] 存储后端: Google Drive 挂载 ({args.drive_root})", flush=True)
    elif use_rclone:
        print(f"[model-sync] 存储后端: rclone 直连云盘 ({args.rclone_remote})", flush=True)

    # 1. 本地高速 SSD 已有模型 -> 若云盘缺失则立即补归档至云盘
    if local_path.exists() and local_path.stat().st_size >= min_bytes:
        print(f"[model-sync] 本地 SSD 已就绪: {local_path} ({local_path.stat().st_size / (1024 ** 3):.2f} GiB)", flush=True)
        cloud_has = (
            (drive_mounted and drive_model_path.exists() and drive_model_path.stat().st_size == local_path.stat().st_size)
            or (use_rclone and rclone_remote_file_size(f"{rclone_models_dir}/{local_path.name}") == local_path.stat().st_size)
        )
        if (drive_mounted or use_rclone) and not cloud_has:
            print("[model-sync] 云盘尚无此模型副本，立即补归档至云盘 models/ ...", flush=True)
            persist_to_cloud(
                local_path, compute_fast_fingerprint(local_path),
                drive_mounted, drive_model_path, drive_meta_path, use_rclone, rclone_models_dir,
            )
        return 0

    # 2. 检查挂载云盘或 rclone 云盘是否已缓存该模型
    if drive_mounted and drive_model_path.exists() and drive_model_path.stat().st_size >= min_bytes:
        verify_against_meta(drive_model_path, drive_meta_path)
        print("[model-sync] 命中挂载 Google Drive 缓存！正在暂存至本地 SSD ...", flush=True)
        copy_with_progress(drive_model_path, local_path)
        return 0

    if use_rclone:
        remote_model = f"{rclone_models_dir}/{local_path.name}"
        remote_meta = f"{rclone_models_dir}/{local_path.name}.meta.json"
        rem_size = rclone_remote_file_size(remote_model)
        if rem_size >= min_bytes:
            print(f"[model-sync] 命中 rclone 云盘缓存 ({rem_size / (1024 ** 3):.2f} GiB)！正在拉取至本地 SSD ...", flush=True)
            local_meta = local_path.with_name(f"{local_path.name}.meta.json")
            tmp_pull = local_path.with_name(local_path.name + ".part")
            subprocess.run(["rclone", "copyto", "-P", remote_model, str(tmp_pull)], check=True)
            os.replace(tmp_pull, local_path)
            subprocess.run(["rclone", "copyto", remote_meta, str(local_meta)], check=False)
            verify_against_meta(local_path, local_meta)
            return 0

    # 3. 云盘首次无缓存：构建一次并强制写回云盘持久化
    quantize_bin = build_dir / "bin" / "llama-quantize"
    if not quantize_bin.exists():
        raise FileNotFoundError(f"未找到 {quantize_bin}，请先编译 --target llama-quantize")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    from huggingface_hub import hf_hub_download

    work_root = local_path.parent
    raw_dir = work_root / "raw_hf_tmp"
    raw_dir.mkdir(parents=True, exist_ok=True)
    uniform_gguf = work_root / f"{local_path.stem}.plain_tmp.gguf"

    try:
        imatrix_p = None
        if args.hf_imatrix:
            print(f"[build 1/3] 从 HuggingFace 下载 imatrix: {args.hf_repo}/{args.hf_imatrix}", flush=True)
            imatrix_p = hf_hub_download(repo_id=args.hf_repo, filename=args.hf_imatrix, local_dir=str(raw_dir))

        print(f"[build 1/3] 从 HuggingFace 下载源模型: {args.hf_repo}/{args.hf_q8_file}", flush=True)
        q8_p = hf_hub_download(repo_id=args.hf_repo, filename=args.hf_q8_file, local_dir=str(raw_dir))

        print(f"[build 2/3] 量化为统一路由专家类型 ({args.expert_type}, 主干预设 {args.quant_preset}) ...", flush=True)
        q_cmd = [str(quantize_bin), "--allow-requantize", "--leave-output-tensor"]
        if imatrix_p:
            q_cmd.extend(["--imatrix", imatrix_p])
        q_cmd.extend([
            "--tensor-type", f"ffn_gate_exps={args.expert_type}",
            "--tensor-type", f"ffn_up_exps={args.expert_type}",
            "--tensor-type", f"ffn_down_exps={args.expert_type}",
            "--tensor-type", f"ffn_gate_up_exps={args.expert_type}",
            q8_p,
            str(uniform_gguf),
            args.quant_preset,
        ])
        subprocess.run(q_cmd, check=True)
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)

    conv_py = repo_dir / "tools" / "moe" / "convert_les_gguf.py"
    print(f"[build 3/3] 执行 convert_les_gguf.py pack (--align {args.align}) & verify -> {local_path}", flush=True)
    try:
        subprocess.run(
            [
                sys.executable, str(conv_py), "pack",
                "--model", str(uniform_gguf), "--out", str(local_path),
                "--align", str(args.align), "--force",
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(conv_py), "verify", "--model", str(uniform_gguf), "--packed", str(local_path)],
            check=True,
        )
    finally:
        if uniform_gguf.exists():
            uniform_gguf.unlink()

    fp = compute_fast_fingerprint(local_path)
    fp.update({"hf_repo": args.hf_repo, "quant_preset": args.quant_preset, "expert_type": args.expert_type, "align": args.align})

    if drive_mounted or use_rclone:
        persist_to_cloud(
            local_path, fp, drive_mounted, drive_model_path, drive_meta_path, use_rclone, rclone_models_dir
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
