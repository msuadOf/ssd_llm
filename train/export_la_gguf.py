#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 Stage A / Stage B 训练收敛的 `LookaheadHeadBank` 检查点导出为跨平台通用 GGUF v3 (`la.gguf`)，
并可选直接调用 `tools/moe/convert_les_gguf.py attach --span S` 无损拼装进已有 `.les.gguf` 模型。

张量导出规范（与 C++ `qwen35moe.cpp` / `olmoe.cpp` 及 `convert_les_gguf.py` 100% 对齐）：
- 2 层瓶颈 MLP 模式 (`head_type == "mlp"`):
  - `blk.{l}.ffn_gate_inp_la_up.weight`   -> GGML ne = [n_embd, la_rank]
  - `blk.{l}.ffn_gate_inp_la_up.bias`     -> GGML ne = [la_rank] (若有)
  - `blk.{l}.ffn_gate_inp_la_down.weight` -> GGML ne = [la_rank, n_expert]
  - `blk.{l}.ffn_gate_inp_la_down.bias`   -> GGML ne = [n_expert] (若有)
- 1 层线性模式 (`head_type == "linear"`):
  - `blk.{l}.ffn_gate_inp_pred.weight`    -> GGML ne = [n_embd, n_expert]
  - `blk.{l}.ffn_gate_inp_pred.bias`      -> GGML ne = [n_expert] (若有)
"""
from __future__ import annotations

import argparse
import ctypes
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))

from la_heads import (  # noqa: E402
    BottleneckMLPLookaheadHead,
    LookaheadHeadBank,
    SingleLayerLookaheadHead,
)

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def _align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_predictor_gguf_stdlib(
    out_path: Path,
    arch: str,
    commit_span: int,
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """零 numpy/gguf-py 外部依赖的纯标准库 GGUF v3 写出器，确保在任何训练/推理环境中稳定导出。"""
    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _enc_str(f"{arch}_predictor")),
        ("general.name", GGUF_TYPE_STRING, _enc_str(f"{arch}-commit{commit_span}-lookahead")),
        ("les.moe.commit_span", GGUF_TYPE_UINT32, struct.pack("<I", int(commit_span))),
    ]

    meta = bytearray()
    meta += GGUF_MAGIC
    meta += struct.pack("<Iqq", GGUF_VERSION, len(tensors), len(kvs))
    for k, vtype, payload in kvs:
        meta += _enc_str(k)
        meta += struct.pack("<i", vtype)
        meta += payload

    offsets: List[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        offsets.append(cur)
        cur = _align_up(cur + len(raw), alignment)

    for (name, ne, gtype, _), off in zip(tensors, offsets):
        meta += _enc_str(name)
        meta += struct.pack("<I", len(ne))
        for d in ne:
            meta += struct.pack("<q", int(d))
        meta += struct.pack("<iQ", int(gtype), int(off))

    data_start = _align_up(len(meta), alignment)
    meta += b"\x00" * (data_start - len(meta))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(meta)
        pos = 0
        for (_, _, _, raw), off in zip(tensors, offsets):
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(raw)
            pos += len(raw)


def _tensor_to_ggml_bytes(t: torch.Tensor, use_f16: bool) -> Tuple[Tuple[int, ...], int, bytes]:
    """PyTorch Linear weight 形状为 [out_features, in_features]，内存按行连续：
    第 j 行即第 j 个输出通道对全部 in_features 的权重向量，这与 GGML `ne = (in_features, out_features)`
    （ne[0] = in_features 连续维、ne[1] = out_features 行维）的内存字节排布 100% 恒等！
    """
    t_cpu = t.detach().cpu().contiguous()
    if use_f16 and t_cpu.ndim >= 2:
        t_out = t_cpu.to(torch.float16)
        gtype = GGML_TYPE_F16
    else:
        t_out = t_cpu.to(torch.float32)
        gtype = GGML_TYPE_F32

    if t_out.ndim == 2:
        out_f, in_f = int(t_out.shape[0]), int(t_out.shape[1])
        ne: Tuple[int, ...] = (in_f, out_f)
    elif t_out.ndim == 1:
        ne = (int(t_out.shape[0]),)
    else:
        raise ValueError(f"Unsupported predictor tensor ndim={t_out.ndim}")

    # 直接通过 data_ptr 导出底层小端字节流，零 numpy 依赖且毫秒级完成
    nbytes = t_out.numel() * t_out.element_size()
    raw = ctypes.string_at(t_out.data_ptr(), nbytes) if nbytes > 0 else b""
    return ne, gtype, raw


def export_bank_to_gguf(bank: LookaheadHeadBank, out_path: Path, dtype: str = "f32") -> int:
    use_f16 = (dtype.lower() == "f16")
    records: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    for il in sorted(int(k) for k in bank.heads.keys()):
        head = bank.heads[str(il)]
        if isinstance(head, BottleneckMLPLookaheadHead):
            ne_u, gt_u, raw_u = _tensor_to_ggml_bytes(head.la_up.weight, use_f16)
            records.append((f"blk.{il}.ffn_gate_inp_la_up.weight", ne_u, gt_u, raw_u))
            if head.la_up.bias is not None:
                ne_ub, gt_ub, raw_ub = _tensor_to_ggml_bytes(head.la_up.bias, False)
                records.append((f"blk.{il}.ffn_gate_inp_la_up.bias", ne_ub, gt_ub, raw_ub))

            ne_d, gt_d, raw_d = _tensor_to_ggml_bytes(head.la_down.weight, use_f16)
            records.append((f"blk.{il}.ffn_gate_inp_la_down.weight", ne_d, gt_d, raw_d))
            if head.la_down.bias is not None:
                ne_db, gt_db, raw_db = _tensor_to_ggml_bytes(head.la_down.bias, False)
                records.append((f"blk.{il}.ffn_gate_inp_la_down.bias", ne_db, gt_db, raw_db))
        elif isinstance(head, SingleLayerLookaheadHead):
            ne_w, gt_w, raw_w = _tensor_to_ggml_bytes(head.proj.weight, use_f16)
            records.append((f"blk.{il}.ffn_gate_inp_pred.weight", ne_w, gt_w, raw_w))
            if head.proj.bias is not None:
                ne_b, gt_b, raw_b = _tensor_to_ggml_bytes(head.proj.bias, False)
                records.append((f"blk.{il}.ffn_gate_inp_pred.bias", ne_b, gt_b, raw_b))
        else:
            raise TypeError(f"Unknown head type at layer {il}: {type(head)}")

    write_predictor_gguf_stdlib(
        out_path=out_path,
        arch=bank.cfg.arch,
        commit_span=bank.cfg.commit_span,
        tensors=records,
    )
    return len(records)


def main() -> int:
    ap = argparse.ArgumentParser(description="将 LookaheadHeadBank (.pt) 导出为 la.gguf 并可选附加至 .les.gguf")
    ap.add_argument("--ckpt", required=True, help="Stage A 或 Stage B 训练保存的 .pt 检查点路径")
    ap.add_argument("--out", required=True, help="导出的 la.gguf 文件路径")
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32", help="权重存储精度（bias 恒为 f32）")
    ap.add_argument("--attach-to", default="", help="可选：待拼装的源 .les.gguf 文件路径")
    ap.add_argument("--attached-out", default="", help="可选：拼装完成后的目标 .les.gguf 输出路径")
    ap.add_argument("--replace-predictor", action="store_true", help="替换源 .les.gguf 中已有的预测头")
    args = ap.parse_args()

    bank, meta = LookaheadHeadBank.load_checkpoint(args.ckpt, map_location="cpu")
    out_gguf = Path(args.out).expanduser().resolve()
    n_tensors = export_bank_to_gguf(bank, out_gguf, dtype=args.dtype)
    sz_mib = out_gguf.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[export_la_gguf] arch={bank.cfg.arch} head={bank.cfg.head_type} span={bank.cfg.commit_span} "
        f"tensors={n_tensors} size={sz_mib:.2f} MiB -> {out_gguf} (meta={meta})"
    )

    if args.attach_to:
        if not args.attached_out:
            raise SystemExit("--attach-to 需要同时指定 --attached-out")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "tools" / "moe" / "convert_les_gguf.py"),
            "attach",
            "--packed", str(Path(args.attach_to).expanduser().resolve()),
            "--predictor", str(out_gguf),
            "--out", str(Path(args.attached_out).expanduser().resolve()),
            "--span", str(bank.cfg.commit_span),
            "--force",
        ]
        if args.replace_predictor:
            cmd.append("--replace-predictor")
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
