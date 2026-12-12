#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CUDA 编译产物云盘持久化缓存器 (`scripts/colab_bin_cache.py`)

同一 Git 提交 + 同一 GPU SM 架构仅需在首台实例编译一次，自动将 `build-cuda` 内的可执行文件与动态库
归档为 `bin_cache/cuda_sm<cc>_<git_sha>_<targets_hash>.tar.gz` 存入 Google Drive / rclone 云盘；
后续或并行实例 5 秒内直接拉取恢复，彻底杜绝每次重开实例反复重编 C++/CUDA。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def detect_gpu_sm() -> str:
    if platform.system() != "Linux" or shutil.which("nvidia-smi") is None:
        return "cpu"
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    return out.strip().replace(".", "")


def detect_git_sha(repo_dir: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "--short=10", "HEAD"],
        text=True,
    ).strip()


def has_rclone(rclone_remote: str) -> bool:
    if shutil.which("rclone") is None:
        return False
    prefix = rclone_remote.split(":", 1)[0] + ":"
    try:
        rems = [r.strip() for r in subprocess.check_output(["rclone", "listremotes"], text=True, timeout=15).splitlines()]
        return prefix in rems
    except Exception:
        return False


def make_archive_name(repo_dir: Path, targets: list[str]) -> str:
    sm = detect_gpu_sm()
    sha = detect_git_sha(repo_dir)
    th = hashlib.sha256(",".join(sorted(targets)).encode()).hexdigest()[:8]
    return f"cuda_sm{sm}_{sha}_{th}.tar.gz"


def restore_cache(build_dir: Path, archive_name: str, drive_root: Path, rclone_remote: str, targets: list[str]) -> int:
    drive_mounted = drive_root.parent.exists() and os.access(drive_root.parent, os.W_OK)
    use_rclone = (not drive_mounted) and has_rclone(rclone_remote)

    local_tar = build_dir.parent / f".{archive_name}"
    pulled = False

    if drive_mounted:
        src = drive_root / "bin_cache" / archive_name
        if src.exists() and src.stat().st_size > 1024:
            shutil.copy2(src, local_tar)
            pulled = True
    elif use_rclone:
        rem = f"{rclone_remote.rstrip('/')}/bin_cache/{archive_name}"
        rc = subprocess.run(["rclone", "copyto", rem, str(local_tar)], check=False).returncode
        if rc == 0 and local_tar.exists() and local_tar.stat().st_size > 1024:
            pulled = True

    if not pulled:
        local_tar.unlink(missing_ok=True)
        return 1

    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(path=build_dir)
    finally:
        local_tar.unlink(missing_ok=True)

    for t in targets:
        p = build_dir / "bin" / t
        if not (p.exists() and os.access(p, os.X_OK)):
            print(f"[bin-cache] 缓存包缺少目标二进制 {p}，回退本地编译", flush=True)
            return 1

    print(f"[bin-cache] 命中云盘预编译二进制缓存: {archive_name} -> {build_dir}/bin", flush=True)
    return 0


def save_cache(build_dir: Path, archive_name: str, drive_root: Path, rclone_remote: str, targets: list[str]) -> int:
    for t in targets:
        p = build_dir / "bin" / t
        if not p.exists():
            raise FileNotFoundError(f"[bin-cache] 待归档目标不存在: {p}")

    local_tar = build_dir.parent / f".{archive_name}"
    with tarfile.open(local_tar, "w:gz") as tf:
        bin_dir = build_dir / "bin"
        if bin_dir.exists():
            for f in sorted(bin_dir.iterdir()):
                tf.add(f, arcname=f"bin/{f.name}")
        for so in sorted(build_dir.rglob("*.so*")):
            rel = so.relative_to(build_dir)
            if rel.parts[0] != "bin":
                tf.add(so, arcname=str(rel))

    drive_mounted = drive_root.parent.exists() and os.access(drive_root.parent, os.W_OK)
    use_rclone = (not drive_mounted) and has_rclone(rclone_remote)

    try:
        if drive_mounted:
            dst_dir = drive_root / "bin_cache"
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_tar, dst_dir / archive_name)
            print(f"[bin-cache] 已归档预编译二进制至挂载云盘: {dst_dir / archive_name}", flush=True)
        elif use_rclone:
            rem_dir = f"{rclone_remote.rstrip('/')}/bin_cache"
            subprocess.run(["rclone", "mkdir", rem_dir], check=True)
            subprocess.run(["rclone", "copyto", str(local_tar), f"{rem_dir}/{archive_name}"], check=True)
            print(f"[bin-cache] 已通过 rclone 归档预编译二进制: {rem_dir}/{archive_name}", flush=True)
    finally:
        local_tar.unlink(missing_ok=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CUDA 编译产物云盘缓存管理")
    ap.add_argument("action", choices=("restore", "save"))
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/ssd_llm"))
    ap.add_argument("--rclone-remote", default="gdrive:ssd_llm")
    ap.add_argument("--targets", nargs="+", required=True)
    args = ap.parse_args()

    repo_dir = args.repo_dir.resolve()
    build_dir = args.build_dir.resolve()
    archive_name = make_archive_name(repo_dir, args.targets)

    if args.action == "restore":
        return restore_cache(build_dir, archive_name, args.drive_root, args.rclone_remote, args.targets)
    return save_cache(build_dir, archive_name, args.drive_root, args.rclone_remote, args.targets)


if __name__ == "__main__":
    raise SystemExit(main())
