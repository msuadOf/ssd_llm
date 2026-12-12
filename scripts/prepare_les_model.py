#!/usr/bin/env python3
"""
SSD-LLM 模型准备与 Google Drive (MyDrive/ssd_llm/models/) 持久化缓存工具

核心职责：
1. 优先检查 Google Drive (`MyDrive/ssd_llm/models/<les_filename>`) 是否已有打包并校验好的 `.les.gguf`：
   - 若命中云盘缓存：流式拷贝至算力节点本地高速 SSD（如 Colab `/content/`，ext4 支持 Linux `O_DIRECT`），
     绝不直接在 Google Drive FUSE 挂载盘上运行 `--direct-io` 评测！
2. 若本地与云盘均无该 `.les.gguf`（仅首次构建）：
   - 从 HuggingFace 拉取源 GGUF (`Q8_0` + `imatrix`)；
   - 调用 `llama-quantize` 固定路由专家三族张量 (`ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`) 为统一量化类型；
   - 调用 `tools/moe/convert_les_gguf.py` 执行 `pack` 与逐字节 `verify`；
   - 若检测到已挂载 Google Drive，自动通过 `.part` 临时文件原子写回 `MyDrive/ssd_llm/models/` 供后续所有实验永久复用！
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
    """对超大 GGUF 记录文件大小 + 首尾 4MiB SHA256 指纹，秒级校验云盘文件完整性且不拖慢启动。"""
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="准备 .les.gguf 模型并与 Google Drive (MyDrive/ssd_llm/models) 同步")
    ap.add_argument("--repo-dir", type=Path, required=True, help="ssd_llm 仓库根目录")
    ap.add_argument("--build-dir", type=Path, default=None, help="CMake 编译目录（含 bin/llama-quantize）")
    ap.add_argument("--local-path", type=Path, default=Path("/content/Qwen3.6-35B-A3B-q4k.les.gguf"),
                    help="本地高速 SSD 上的目标 .les.gguf 路径")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/ssd_llm"),
                    help="Google Drive 上的 ssd_llm 根目录")
    ap.add_argument("--hf-repo", default="bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", help="源 GGUF HuggingFace 仓库")
    ap.add_argument("--hf-q8-file", default="Qwen_Qwen3.6-35B-A3B-Q8_0.gguf", help="源高精度 GGUF 文件名")
    ap.add_argument("--hf-imatrix", default="Qwen_Qwen3.6-35B-A3B-imatrix.gguf", help="重要性矩阵文件名（无则留空）")
    ap.add_argument("--quant-preset", default="Q4_K_M", help="主干非专家张量量化预设（如 Q4_K_M / Q3_K_M）")
    ap.add_argument("--expert-type", default="q4_k", help="路由专家统一量化类型（如 q4_k / q3_k）")
    ap.add_argument("--min-valid-gib", type=float, default=5.0, help="有效模型最小体积阈值 (GiB)")
    ap.add_argument("--skip-drive-save", action="store_true", help="构建后不回写到 Google Drive")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    build_dir = (args.build_dir or (repo_dir / "build-cuda")).resolve()
    local_path = args.local_path.resolve()
    min_bytes = int(args.min_valid_gib * (1024 ** 3))

    drive_mounted = args.drive_root.parent.exists() and os.access(args.drive_root.parent, os.W_OK)
    drive_models_dir = args.drive_root / "models"
    drive_model_path = drive_models_dir / local_path.name
    drive_meta_path = drive_models_dir / f"{local_path.name}.meta.json"

    if drive_mounted:
        for sub in ("models", "checkpoints", "results", "notebooks"):
            (args.drive_root / sub).mkdir(parents=True, exist_ok=True)
        print(f"[model-sync] 已检测到 Google Drive 工作区: {args.drive_root}", flush=True)
    else:
        print(f"[model-sync] 未检测到挂载路径 {args.drive_root.parent}，仅使用本地磁盘 {local_path.parent}", flush=True)

    # 1. 本地高速 SSD 已有模型
    if local_path.exists() and local_path.stat().st_size >= min_bytes:
        print(
            f"[model-sync] 本地 SSD 已就绪: {local_path} ({local_path.stat().st_size / (1024 ** 3):.2f} GiB)",
            flush=True,
        )
        if drive_mounted and not args.skip_drive_save and not drive_model_path.exists():
            print("[model-sync] Google Drive 中尚无该模型副本，正在归档至云盘 models/ ...", flush=True)
            copy_with_progress(local_path, drive_model_path)
            drive_meta_path.write_text(
                json.dumps(compute_fast_fingerprint(drive_model_path), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return 0

    # 2. Google Drive 命中已打包好的 .les.gguf -> 直接拷入本地高速 SSD
    if drive_mounted and drive_model_path.exists() and drive_model_path.stat().st_size >= min_bytes:
        if drive_meta_path.exists():
            meta = json.loads(drive_meta_path.read_text(encoding="utf-8"))
            cur_fp = compute_fast_fingerprint(drive_model_path)
            if (
                meta.get("size_bytes") != cur_fp["size_bytes"]
                or meta.get("head_tail_4mib_sha256") != cur_fp["head_tail_4mib_sha256"]
            ):
                raise RuntimeError(f"云盘模型指纹校验不匹配: {drive_model_path} vs {drive_meta_path}")
            print(f"[model-sync] 云盘模型指纹校验通过 ({cur_fp['head_tail_4mib_sha256'][:16]}...)", flush=True)

        print("[model-sync] 命中 Google Drive 缓存！正在暂存至本地 SSD 以启用真实 O_DIRECT ...", flush=True)
        copy_with_progress(drive_model_path, local_path)
        return 0

    # 3. 首次构建：HuggingFace 下载 -> 统一专家量化 -> convert_les_gguf.py pack & verify -> 存入云盘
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

        print(
            f"[build 2/3] 量化为统一路由专家类型 ({args.expert_type}, 主干预设 {args.quant_preset}) ...",
            flush=True,
        )
        q_cmd = [
            str(quantize_bin),
            "--allow-requantize",
            "--leave-output-tensor",
        ]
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
    print(f"[build 3/3] 执行 convert_les_gguf.py pack & 逐字节 verify -> {local_path}", flush=True)
    try:
        subprocess.run(
            [sys.executable, str(conv_py), "pack", "--model", str(uniform_gguf), "--out", str(local_path)],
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
    fp["hf_repo"] = args.hf_repo
    fp["quant_preset"] = args.quant_preset
    fp["expert_type"] = args.expert_type

    if drive_mounted and not args.skip_drive_save:
        print(f"[model-sync] 首次打包完成，正在永久归档至 Google Drive: {drive_model_path}", flush=True)
        copy_with_progress(local_path, drive_model_path)
        drive_meta_path.write_text(json.dumps(fp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[model-sync] 云盘模型元数据已写入: {drive_meta_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
