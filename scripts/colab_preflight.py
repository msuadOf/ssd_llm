#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SSD-LLM 算力节点严格环境预检门禁 (`scripts/colab_preflight.py`)

设计原则（Fail-Fast，严禁静默降级到临时盘盲跑）：
1. 硬件与本地高速盘门禁：校验 NVIDIA GPU、显存/系统内存阈值，以及本地工作盘 (`/content`) 具备足够空间且非 FUSE 网络盘；
2. 云盘持久化强门禁（最多自动重试 3 次挂载/连通，失败立即 `exit 1` 中止工作流）：
   - 方式 A：已挂载 Google Drive (`/content/drive/MyDrive/ssd_llm`)，实测写入-读取-删除探针文件；
   - 方式 B：`rclone` 远端 (`gdrive:ssd_llm`)，若存在 `rclone.conf` 但未装二进制则自动重试安装，
     随后执行远端真实写入-读取-校验-删除探针，并确保 `models/`、`checkpoints/`、`results/`、`bin_cache/` 四大目录就绪；
   - 若方式 A 与方式 B 均未就绪：直接报错退出（绝不退回本地临时盘白跑编译或重复下载模型！）。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


REQUIRED_SUBDIRS = ("models", "checkpoints", "results", "bin_cache")


def ensure_rclone_installed(retries: int = 3) -> bool:
    if shutil.which("rclone") is not None:
        return True
    if platform.system() != "Linux":
        return False

    for attempt in range(1, retries + 1):
        print(f"[preflight] 未检测到 rclone 可执行文件，正在尝试安装 ({attempt}/{retries}) ...", flush=True)
        rc = subprocess.run(
            "apt-get update -qq && apt-get install -y -qq rclone",
            shell=True,
            check=False,
        ).returncode
        if rc == 0 and shutil.which("rclone") is not None:
            return True
        subprocess.run(
            "curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /content/_rclone.zip && "
            "unzip -qo /content/_rclone.zip -d /content/_rclone_unz && "
            "cp /content/_rclone_unz/rclone-*-linux-amd64/rclone /usr/local/bin/rclone && "
            "chmod +x /usr/local/bin/rclone && rm -rf /content/_rclone.zip /content/_rclone_unz",
            shell=True,
            check=False,
        )
        if shutil.which("rclone") is not None:
            return True
        time.sleep(3 * attempt)
    return False


def verify_drive_mount(drive_root: Path, retries: int = 3) -> bool:
    parent = drive_root.parent
    for attempt in range(1, retries + 1):
        if parent.exists() and os.access(parent, os.W_OK):
            try:
                for sub in REQUIRED_SUBDIRS:
                    (drive_root / sub).mkdir(parents=True, exist_ok=True)
                probe = drive_root / f".preflight_probe_{os.getpid()}.json"
                token = f"ok_{time.time()}"
                probe.write_text(json.dumps({"probe": token}), encoding="utf-8")
                loaded = json.loads(probe.read_text(encoding="utf-8"))
                probe.unlink(missing_ok=True)
                if loaded.get("probe") == token:
                    return True
            except Exception as exc:
                print(f"[preflight] Google Drive 挂载目录读写探针失败 ({attempt}/{retries}): {exc}", flush=True)
        if attempt < retries:
            time.sleep(2 * attempt)
    return False


def verify_rclone_remote(rclone_remote: str, retries: int = 3) -> bool:
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    env_conf = os.environ.get("RCLONE_CONFIG", "")
    has_conf = rclone_conf.exists() or (bool(env_conf) and Path(env_conf).exists())
    if not has_conf and shutil.which("rclone") is None:
        return False

    if not ensure_rclone_installed(retries=retries):
        return False

    remote_prefix = rclone_remote.split(":", 1)[0] + ":"
    for attempt in range(1, retries + 1):
        try:
            remotes = subprocess.check_output(["rclone", "listremotes"], text=True, timeout=20).splitlines()
            if remote_prefix not in [r.strip() for r in remotes]:
                print(f"[preflight] rclone 未配置远端 '{remote_prefix}' (当前已配置: {remotes})", flush=True)
                return False

            for sub in REQUIRED_SUBDIRS:
                subprocess.run(
                    ["rclone", "mkdir", f"{rclone_remote.rstrip('/')}/{sub}"],
                    check=True,
                    timeout=30,
                )

            probe_name = f".preflight_probe_{os.getpid()}_{int(time.time())}.json"
            local_probe = Path(f"/content/{probe_name}") if Path("/content").is_dir() else Path(probe_name)
            local_readback = Path(str(local_probe) + ".back")
            remote_probe = f"{rclone_remote.rstrip('/')}/{probe_name}"
            payload = {"status": "ok", "ts": time.time(), "attempt": attempt}
            local_probe.write_text(json.dumps(payload), encoding="utf-8")

            try:
                subprocess.run(["rclone", "copyto", str(local_probe), remote_probe], check=True, timeout=45)
                subprocess.run(["rclone", "copyto", remote_probe, str(local_readback)], check=True, timeout=45)
                verified = json.loads(local_readback.read_text(encoding="utf-8"))
                subprocess.run(["rclone", "deletefile", remote_probe], check=False, timeout=30)
                if verified.get("ts") == payload["ts"]:
                    return True
            finally:
                local_probe.unlink(missing_ok=True)
                local_readback.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[preflight] rclone 云盘读写探针失败 ({attempt}/{retries}): {exc}", flush=True)
            if attempt < retries:
                time.sleep(4 * attempt)
    return False


def check_gpu_and_disk(require_gpu: bool, min_vram_gib: float, min_disk_gib: float, fast_dir: Path) -> dict:
    info: dict = {"platform": platform.system(), "fast_dir": str(fast_dir)}
    fast_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(fast_dir)
    free_gib = usage.free / (1024 ** 3)
    info["free_disk_gib"] = round(free_gib, 2)
    if free_gib < min_disk_gib:
        raise RuntimeError(
            f"[preflight 拦截] 本地高速盘 {fast_dir} 剩余空间不足: {free_gib:.2f} GiB (要求至少 {min_disk_gib:.1f} GiB)"
        )

    if platform.system() == "Linux":
        fstype = subprocess.check_output(["stat", "-f", "-c", "%T", str(fast_dir)], text=True).strip().lower()
        info["fstype"] = fstype
        if "fuse" in fstype or "nfs" in fstype:
            raise RuntimeError(
                f"[preflight 拦截] 本地高速盘目录 {fast_dir} 位于网络/FUSE 文件系统 ({fstype})，不支持真实 O_DIRECT！"
            )

    if require_gpu and platform.system() == "Linux":
        if shutil.which("nvidia-smi") is None:
            raise RuntimeError("[preflight 拦截] 未检测到 nvidia-smi，当前实例未挂载 NVIDIA GPU！")
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in gpu_out.split(",")]
        gpu_name, gpu_cc, vram_mib = parts[0], parts[1], float(parts[2])
        vram_gib = vram_mib / 1024.0
        info.update({"gpu_name": gpu_name, "gpu_cc": gpu_cc, "vram_gib": round(vram_gib, 2)})
        if vram_gib < min_vram_gib:
            raise RuntimeError(
                f"[preflight 拦截] 当前 GPU ({gpu_name}, {vram_gib:.2f} GiB) 低于要求的最小显存 {min_vram_gib:.1f} GiB！"
            )
    return info


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SSD-LLM 算力与云盘持久化强门禁预检")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/ssd_llm"))
    ap.add_argument("--rclone-remote", default="gdrive:ssd_llm")
    ap.add_argument("--fast-dir", type=Path, default=Path("/content") if Path("/content").is_dir() else Path.cwd())
    ap.add_argument("--require-gpu", action="store_true", help="要求存在 NVIDIA GPU (Linux)")
    ap.add_argument("--min-vram-gib", type=float, default=14.0, help="最小 GPU 显存阈值 (GiB)")
    ap.add_argument("--min-disk-gib", type=float, default=20.0, help="最小本地 SSD 可用空间 (GiB)")
    ap.add_argument("--retries", type=int, default=3, help="云盘连通性重试次数")
    ap.add_argument("--allow-local-only", action="store_true", help="仅限本地单测显式跳过云盘门禁")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    print("=== [Preflight 0] 开始执行运行环境与云盘持久化强门禁校验 ===", flush=True)
    hw = check_gpu_and_disk(
        require_gpu=args.require_gpu,
        min_vram_gib=args.min_vram_gib,
        min_disk_gib=args.min_disk_gib,
        fast_dir=args.fast_dir,
    )

    storage_backend = "none"
    if verify_drive_mount(args.drive_root, retries=args.retries):
        storage_backend = "drive_mount"
    elif verify_rclone_remote(args.rclone_remote, retries=args.retries):
        storage_backend = "rclone"
    elif not args.allow_local_only:
        print(
            "\n[preflight 致命错误] 云盘持久化未就绪！\n"
            f"  - Google Drive 挂载路径不可写: {args.drive_root}\n"
            f"  - rclone 远端不可读写        : {args.rclone_remote}\n"
            "已按严格工作流规范立即中止执行（拒绝在临时盘上盲跑重编译或重复拉取模型）。\n"
            "请先完成 `colab drivemount` 或将有效的 `rclone.conf` 部署至节点后再运行！",
            file=sys.stderr,
            flush=True,
        )
        return 1
    else:
        storage_backend = "local_only_override"

    hw["storage_backend"] = storage_backend
    hw["drive_root"] = str(args.drive_root)
    hw["rclone_remote"] = args.rclone_remote
    print(f"[Preflight 通过] {json.dumps(hw, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
