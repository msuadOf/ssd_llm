#!/usr/bin/env python3
"""MFlashKV-MoE（WP1 + WP2）零第三方依赖（纯 Python 标准库）端到端回归与一致性验证套件。

无需安装 numpy 等外部包即可在任意 macOS / Linux 环境直接运行，完整验证：
1. `16 KiB`（`16384 B`）页对齐 `.les.gguf` 打包布局与双层瓶颈 MLP 前瞻头（`la_up` / `la_down` + `les.moe.commit_span=2`）；
2. `olmoe` 与 `qwen35moe`（混合 Gated DeltaNet + Full Attention + 常驻 Shared Expert 提前发射）双架构；
3. 标准内联 GGUF Oracle vs `.les.gguf` 全驻留 `G0` vs 流式按需 `B0` vs `LFU-Aging` + Prefill 64-token 零 I/O 种子提升 `B1`
   vs 投机预取 `B2` vs 零回读同步置换 + 双水位拆波 `Wave-A/B (K_B=2)` 贪婪解码生成结果逐字一致；
4. 跨 2 层承诺前瞻 `Commit-2`（双层 MLP 前瞻头 + `probs_in` 旁路原生路由）：
   `G0 + Commit-2` vs `UMA-Direct + Commit-2 + Wave-A/B` vs `Discrete-Staged + Commit-2 + Wave-A/B`
   （含 `LLAMA_MOE_READ_DELAY_US=500` 并发在途 Join 延迟注入）贪婪解码生成结果逐字一致；
5. 系统级硬不变量断言：`--direct-io` 下 `majflt_decode == 0`、`pfskip == 0`、`dup_reads == 0`、
   `seeded > 0`、`inflight_joins > 0`，以及 `LLAMA_MOE_PROFILE_STAGES=1` + CSV 微秒级探针产物完整性。
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _discover_completion_bin() -> Path:
    if env_bin := os.environ.get("LLAMA_COMPLETION_BIN"):
        return Path(env_bin)
    for bdir in ("build-cuda", "build"):
        cand = REPO_ROOT / bdir / "bin" / "llama-completion"
        if cand.exists():
            return cand
    return REPO_ROOT / "build" / "bin" / "llama-completion"


COMPLETION_BIN = _discover_completion_bin()

# GGUF v3 & GGML 常量
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_I8 = 24
GGML_TYPE_NAME = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_I8: "I8",
}

TOKEN_NORMAL = 1
TOKEN_UNKNOWN = 2
TOKEN_CONTROL = 3
TOKEN_BYTE = 6


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


class MiniGGUFBuilder:
    """零依赖纯标准库 GGUF v3 写出器（直接以 GGML ne=[ne0, ne1, ...] 维度顺序登记）。"""

    def __init__(self, arch: str, alignment: int = 32) -> None:
        self.alignment = alignment
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
        self.add_str("general.architecture", arch)
        if alignment != 32:
            self.add_u32("general.alignment", alignment)

    @staticmethod
    def _enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, struct.pack("<I", v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, struct.pack("<f", v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, struct.pack("<b", 1 if v else 0)))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, self._enc_str(v)))

    def add_arr_str(self, k: str, vals: list[str]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_STRING, len(vals)) + b"".join(self._enc_str(x) for x in vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, body))

    def add_arr_f32(self, k: str, vals: list[float]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_FLOAT32, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, body))

    def add_arr_i32(self, k: str, vals: list[int]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, body))

    def add_tensor(self, name: str, ne: tuple[int, ...], gtype: int, raw: bytes) -> None:
        n_elem = 1
        for d in ne:
            n_elem *= d
        elem_sz = {GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_I8: 1}[gtype]
        assert len(raw) == n_elem * elem_sz, f"{name}: len={len(raw)} != {n_elem * elem_sz}"
        self.tensors.append((name, ne, gtype, raw))

    def write(self, path: Path) -> dict[str, int]:
        meta = bytearray()
        meta += GGUF_MAGIC
        meta += struct.pack("<Iqq", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vtype, payload in self.kvs:
            meta += self._enc_str(k)
            meta += struct.pack("<i", vtype)
            meta += payload

        offsets: list[int] = []
        cur_off = 0
        for _, _, _, raw in self.tensors:
            offsets.append(cur_off)
            cur_off = align_up(cur_off + len(raw), self.alignment)

        for (name, ne, gtype, _), off in zip(self.tensors, offsets):
            meta += self._enc_str(name)
            meta += struct.pack("<I", len(ne))
            for d in ne:
                meta += struct.pack("<q", d)
            meta += struct.pack("<iQ", gtype, off)

        data_start = align_up(len(meta), self.alignment)
        meta += b"\x00" * (data_start - len(meta))

        abs_offsets: dict[str, int] = {}
        with path.open("wb") as fp:
            fp.write(meta)
            pos = 0
            for (name, _, _, raw), off in zip(self.tensors, offsets):
                if off > pos:
                    fp.write(b"\x00" * (off - pos))
                    pos = off
                abs_offsets[name] = data_start + pos
                fp.write(raw)
                pos += len(raw)
        return abs_offsets


def add_byte_vocab(b: MiniGGUFBuilder, n_vocab: int = 260) -> None:
    tokens = ["<unk>", "<s>", "</s>", "<pad>"]
    scores = [0.0, 0.0, 0.0, 0.0]
    ttypes = [TOKEN_UNKNOWN, TOKEN_CONTROL, TOKEN_CONTROL, TOKEN_CONTROL]
    for i in range(n_vocab - 4):
        if 33 <= i <= 126:
            tok = chr(i)
        elif i == 32:
            tok = "\u2581"
        else:
            tok = f"<0x{i:02X}>"
        tokens.append(tok)
        scores.append(-float(i) * 0.01)
        ttypes.append(TOKEN_BYTE if tok.startswith("<0x") else TOKEN_NORMAL)

    b.add_str("tokenizer.ggml.model", "llama")
    b.add_arr_str("tokenizer.ggml.tokens", tokens)
    b.add_arr_f32("tokenizer.ggml.scores", scores)
    b.add_arr_i32("tokenizer.ggml.token_type", ttypes)
    b.add_u32("tokenizer.ggml.bos_token_id", 1)
    b.add_u32("tokenizer.ggml.eos_token_id", 2)
    b.add_u32("tokenizer.ggml.padding_token_id", 3)
    b.add_u32("tokenizer.ggml.unknown_token_id", 0)
    b.add_bool("tokenizer.ggml.add_bos_token", True)


def make_f32_bytes(rng: random.Random, ne: tuple[int, ...], scale: float = 0.06, const: float | None = None) -> bytes:
    n = 1
    for d in ne:
        n *= d
    if const is not None:
        vals = [const] * n
    else:
        vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(n)]
    return struct.pack(f"<{n}f", *vals)


def make_f16_bytes(rng: random.Random, ne: tuple[int, ...], scale: float = 0.06) -> bytes:
    n = 1
    for d in ne:
        n *= d
    vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(n)]
    return struct.pack(f"<{n}e", *vals)


def interleave_expert_families(families: list[tuple[str, tuple[int, ...], int, bytes]], n_expert: int) -> tuple[bytes, int, list[dict]]:
    """将一层的专家族按 expert-major 交织为单块连续 I8 载体，并产出 les.moe.layout 元数据。"""
    chunks_per_fam: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    offset_in_exp = 0
    for fam_name, ne, gtype, raw in families:
        assert ne[-1] == n_expert
        bpe = len(raw) // n_expert
        assert bpe % 32 == 0
        chunks_per_fam.append((fam_name, ne[:2], gtype, bpe, raw))
        offset_in_exp += bpe
    stride = offset_in_exp

    out = bytearray(n_expert * stride)
    meta_tensors = []
    cur_off = 0
    for fam_name, ne2, gtype, bpe, raw in chunks_per_fam:
        meta_tensors.append({
            "tensor_family": fam_name,
            "offset_in_expert": cur_off,
            "bytes_per_expert": bpe,
            "type": GGML_TYPE_NAME[gtype],
            "ne": [ne2[0], ne2[1]],
        })
        for e in range(n_expert):
            dst_lo = e * stride + cur_off
            src_lo = e * bpe
            out[dst_lo:dst_lo + bpe] = raw[src_lo:src_lo + bpe]
        cur_off += bpe
    return bytes(out), stride, meta_tensors


def build_olmoe_fixtures(plain_path: Path, les_path: Path, la2_les_path: Path) -> dict[str, int]:
    rng = random.Random(20261212)
    arch = "olmoe"
    n_vocab, n_layer, n_embd, n_ff = 260, 6, 64, 128
    n_head, n_head_kv, n_expert, n_used, la_rank = 4, 4, 16, 6, 32

    def init_header(b: MiniGGUFBuilder) -> None:
        b.add_str("general.name", "tiny-olmoe-verify")
        b.add_u32(f"{arch}.context_length", 256)
        b.add_u32(f"{arch}.embedding_length", n_embd)
        b.add_u32(f"{arch}.block_count", n_layer)
        b.add_u32(f"{arch}.feed_forward_length", n_ff)
        b.add_u32(f"{arch}.attention.head_count", n_head)
        b.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
        b.add_u32(f"{arch}.expert_count", n_expert)
        b.add_u32(f"{arch}.expert_used_count", n_used)
        b.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
        b.add_f32(f"{arch}.rope.freq_base", 10000.0)
        add_byte_vocab(b, n_vocab)

    resident: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (n_embd, n_vocab), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_vocab))),
        ("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
        ("output.weight", (n_embd, n_vocab), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_vocab))),
    ]
    experts_by_layer: dict[int, list[tuple[str, tuple[int, ...], int, bytes]]] = {}
    la_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    for il in range(n_layer):
        resident.extend([
            (f"blk.{il}.attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
            (f"blk.{il}.attn_q.weight", (n_embd, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_embd))),
            (f"blk.{il}.attn_k.weight", (n_embd, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_embd))),
            (f"blk.{il}.attn_v.weight", (n_embd, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_embd))),
            (f"blk.{il}.attn_output.weight", (n_embd, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_embd))),
            (f"blk.{il}.attn_q_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
            (f"blk.{il}.attn_k_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
            (f"blk.{il}.ffn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
            (f"blk.{il}.ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_expert), scale=0.45)),
        ])
        experts_by_layer[il] = [
            ("ffn_gate_exps", (n_embd, n_ff, n_expert), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_ff, n_expert))),
            ("ffn_up_exps", (n_embd, n_ff, n_expert), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_ff, n_expert))),
            ("ffn_down_exps", (n_ff, n_embd, n_expert), GGML_TYPE_F16, make_f16_bytes(rng, (n_ff, n_embd, n_expert))),
        ]
        la_tensors.extend([
            (f"blk.{il}.ffn_gate_inp_la_up.weight", (n_embd, la_rank), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, la_rank), scale=0.35)),
            (f"blk.{il}.ffn_gate_inp_la_up.bias", (la_rank,), GGML_TYPE_F32, make_f32_bytes(rng, (la_rank,), scale=0.05)),
            (f"blk.{il}.ffn_gate_inp_la_down.weight", (la_rank, n_expert), GGML_TYPE_F32, make_f32_bytes(rng, (la_rank, n_expert), scale=0.45)),
            (f"blk.{il}.ffn_gate_inp_la_down.bias", (n_expert,), GGML_TYPE_F32,
             struct.pack(f"<{n_expert}f", *[-0.8 + 1.6 * e / (n_expert - 1) for e in range(n_expert)])),
        ])

    # 1. 标准内联 GGUF（非 LES 黄金参照）
    bp = MiniGGUFBuilder(arch, alignment=32)
    init_header(bp)
    for name, ne, gt, raw in resident:
        bp.add_tensor(name, ne, gt, raw)
    for il in range(n_layer):
        for fam, ne, gt, raw in experts_by_layer[il]:
            bp.add_tensor(f"blk.{il}.{fam}.weight", ne, gt, raw)
    bp.write(plain_path)

    # 2. 16 KiB 对齐的 .les.gguf（含无预测头版与挂载双层 MLP + span=2 版）
    layout_layers = []
    carriers: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for il in range(n_layer):
        packed_bytes, stride, meta_tensors = interleave_expert_families(experts_by_layer[il], n_expert)
        cname = f"blk.{il}.moe_exps_packed.weight"
        carriers.append((cname, (stride, 1, 1, n_expert), GGML_TYPE_I8, packed_bytes))
        layout_layers.append({
            "layer": il,
            "n_expert": n_expert,
            "n_expert_used": n_used,
            "n_ff_exp": n_ff,
            "groups": [{
                "expert_begin": 0,
                "expert_count": n_expert,
                "expert_stride": stride,
                "tensor_name": cname,
                "tensors": meta_tensors,
            }],
        })
    layout = {
        "layout": "expert_major_packed",
        "alignment": 16384,
        "defaults": {"n_expert_used": n_used},
        "layers": layout_layers,
    }

    for out_p, with_la in ((les_path, False), (la2_les_path, True)):
        bl = MiniGGUFBuilder(arch, alignment=16384)
        init_header(bl)
        bl.add_u32("les.moe.version", 1)
        bl.add_arr_str("les.moe.requires", ["moe.expert_major_packed_v1"])
        bl.add_str("les.moe.pipeline", "LES1.0")
        bl.add_str("les.moe.layout", json.dumps(layout, separators=(",", ":")))
        if with_la:
            bl.add_u32("les.moe.commit_span", 2)
        for name, ne, gt, raw in resident:
            bl.add_tensor(name, ne, gt, raw)
        if with_la:
            for name, ne, gt, raw in la_tensors:
                bl.add_tensor(name, ne, gt, raw)
        for name, ne, gt, raw in carriers:
            bl.add_tensor(name, ne, gt, raw)
        abs_offs = bl.write(out_p)

    return abs_offs


def build_qwen35moe_fixtures(plain_path: Path, les_path: Path, la2_les_path: Path) -> dict[str, int]:
    rng = random.Random(20261213)
    arch = "qwen35moe"
    n_vocab, n_layer, n_embd, n_ff_exp, n_ff_shexp = 260, 4, 64, 128, 128
    n_head, n_head_kv, head_dim, n_expert, n_used, la_rank = 4, 4, 16, 16, 6, 32
    ssm_d_conv, ssm_d_state, ssm_n_group, ssm_dt_rank = 4, 16, 4, 4
    key_dim = ssm_d_state * ssm_n_group
    val_dim = ssm_d_state * ssm_dt_rank
    conv_dim = key_dim * 2 + val_dim

    def init_header(b: MiniGGUFBuilder) -> None:
        b.add_str("general.name", "tiny-qwen35moe-verify")
        b.add_u32(f"{arch}.context_length", 256)
        b.add_u32(f"{arch}.embedding_length", n_embd)
        b.add_u32(f"{arch}.block_count", n_layer)
        b.add_u32(f"{arch}.feed_forward_length", n_ff_exp * n_used)
        b.add_u32(f"{arch}.expert_feed_forward_length", n_ff_exp)
        b.add_u32(f"{arch}.expert_shared_feed_forward_length", n_ff_shexp)
        b.add_u32(f"{arch}.attention.head_count", n_head)
        b.add_u32(f"{arch}.attention.head_count_kv", n_head_kv)
        b.add_u32(f"{arch}.attention.key_length", head_dim)
        b.add_u32(f"{arch}.attention.value_length", head_dim)
        b.add_u32(f"{arch}.rope.dimension_count", head_dim)
        b.add_arr_i32(f"{arch}.rope.dimension_sections", [4, 4, 4, 4])
        b.add_u32(f"{arch}.ssm.conv_kernel", ssm_d_conv)
        b.add_u32(f"{arch}.ssm.inner_size", val_dim)
        b.add_u32(f"{arch}.ssm.state_size", ssm_d_state)
        b.add_u32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
        b.add_u32(f"{arch}.ssm.group_count", ssm_n_group)
        b.add_u32(f"{arch}.expert_count", n_expert)
        b.add_u32(f"{arch}.expert_used_count", n_used)
        b.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
        b.add_f32(f"{arch}.rope.freq_base", 10000.0)
        add_byte_vocab(b, n_vocab)

    resident: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (n_embd, n_vocab), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_vocab))),
        ("output_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
        ("output.weight", (n_embd, n_vocab), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_vocab))),
    ]
    experts_by_layer: dict[int, list[tuple[str, tuple[int, ...], int, bytes]]] = {}
    la_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    for il in range(n_layer):
        resident.extend([
            (f"blk.{il}.attn_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
            (f"blk.{il}.post_attention_norm.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), const=1.0)),
        ])
        is_recurrent = ((il + 1) % 4 != 0)
        if not is_recurrent:
            resident.extend([
                (f"blk.{il}.attn_q.weight", (n_embd, head_dim * n_head * 2), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, head_dim * n_head * 2))),
                (f"blk.{il}.attn_k.weight", (n_embd, head_dim * n_head_kv), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, head_dim * n_head_kv))),
                (f"blk.{il}.attn_v.weight", (n_embd, head_dim * n_head_kv), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, head_dim * n_head_kv))),
                (f"blk.{il}.attn_output.weight", (head_dim * n_head, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (head_dim * n_head, n_embd))),
                (f"blk.{il}.attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_bytes(rng, (head_dim,), const=1.0)),
                (f"blk.{il}.attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, make_f32_bytes(rng, (head_dim,), const=1.0)),
            ])
        else:
            resident.extend([
                (f"blk.{il}.attn_qkv.weight", (n_embd, conv_dim), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, conv_dim))),
                (f"blk.{il}.attn_gate.weight", (n_embd, val_dim), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, val_dim))),
                (f"blk.{il}.ssm_conv1d.weight", (ssm_d_conv, conv_dim), GGML_TYPE_F32, make_f32_bytes(rng, (ssm_d_conv, conv_dim))),
                (f"blk.{il}.ssm_dt.bias", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_bytes(rng, (ssm_dt_rank,), const=0.1)),
                (f"blk.{il}.ssm_a", (ssm_dt_rank,), GGML_TYPE_F32, make_f32_bytes(rng, (ssm_dt_rank,), const=-1.0)),
                (f"blk.{il}.ssm_beta.weight", (n_embd, ssm_dt_rank), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, ssm_dt_rank))),
                (f"blk.{il}.ssm_alpha.weight", (n_embd, ssm_dt_rank), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, ssm_dt_rank))),
                (f"blk.{il}.ssm_norm.weight", (ssm_d_state,), GGML_TYPE_F32, make_f32_bytes(rng, (ssm_d_state,), const=1.0)),
                (f"blk.{il}.ssm_out.weight", (val_dim, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (val_dim, n_embd))),
            ])

        resident.extend([
            (f"blk.{il}.ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, n_expert), scale=0.45)),
            (f"blk.{il}.ffn_gate_inp_shexp.weight", (n_embd,), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd,), scale=0.2)),
            (f"blk.{il}.ffn_gate_shexp.weight", (n_embd, n_ff_shexp), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_ff_shexp))),
            (f"blk.{il}.ffn_up_shexp.weight", (n_embd, n_ff_shexp), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_ff_shexp))),
            (f"blk.{il}.ffn_down_shexp.weight", (n_ff_shexp, n_embd), GGML_TYPE_F16, make_f16_bytes(rng, (n_ff_shexp, n_embd))),
        ])
        # 采用合并 ffn_gate_up_exps 验证 Wave-A/B 对融合专家族的拆波支持
        experts_by_layer[il] = [
            ("ffn_gate_up_exps", (n_embd, n_ff_exp * 2, n_expert), GGML_TYPE_F16, make_f16_bytes(rng, (n_embd, n_ff_exp * 2, n_expert))),
            ("ffn_down_exps", (n_ff_exp, n_embd, n_expert), GGML_TYPE_F16, make_f16_bytes(rng, (n_ff_exp, n_embd, n_expert))),
        ]
        la_tensors.extend([
            (f"blk.{il}.ffn_gate_inp_la_up.weight", (n_embd, la_rank), GGML_TYPE_F32, make_f32_bytes(rng, (n_embd, la_rank), scale=0.35)),
            (f"blk.{il}.ffn_gate_inp_la_down.weight", (la_rank, n_expert), GGML_TYPE_F32, make_f32_bytes(rng, (la_rank, n_expert), scale=0.45)),
        ])

    bp = MiniGGUFBuilder(arch, alignment=32)
    init_header(bp)
    for name, ne, gt, raw in resident:
        bp.add_tensor(name, ne, gt, raw)
    for il in range(n_layer):
        for fam, ne, gt, raw in experts_by_layer[il]:
            bp.add_tensor(f"blk.{il}.{fam}.weight", ne, gt, raw)
    bp.write(plain_path)

    layout_layers = []
    carriers: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for il in range(n_layer):
        packed_bytes, stride, meta_tensors = interleave_expert_families(experts_by_layer[il], n_expert)
        cname = f"blk.{il}.moe_exps_packed.weight"
        carriers.append((cname, (stride, 1, 1, n_expert), GGML_TYPE_I8, packed_bytes))
        layout_layers.append({
            "layer": il,
            "n_expert": n_expert,
            "n_expert_used": n_used,
            "n_ff_exp": n_ff_exp * 2,
            "groups": [{
                "expert_begin": 0,
                "expert_count": n_expert,
                "expert_stride": stride,
                "tensor_name": cname,
                "tensors": meta_tensors,
            }],
        })
    layout = {
        "layout": "expert_major_packed",
        "alignment": 16384,
        "defaults": {"n_expert_used": n_used},
        "layers": layout_layers,
    }

    for out_p, with_la in ((les_path, False), (la2_les_path, True)):
        bl = MiniGGUFBuilder(arch, alignment=16384)
        init_header(bl)
        bl.add_u32("les.moe.version", 1)
        bl.add_arr_str("les.moe.requires", ["moe.expert_major_packed_v1"])
        bl.add_str("les.moe.pipeline", "LES1.0")
        bl.add_str("les.moe.layout", json.dumps(layout, separators=(",", ":")))
        if with_la:
            bl.add_u32("les.moe.commit_span", 2)
        for name, ne, gt, raw in resident:
            bl.add_tensor(name, ne, gt, raw)
        if with_la:
            for name, ne, gt, raw in la_tensors:
                bl.add_tensor(name, ne, gt, raw)
        for name, ne, gt, raw in carriers:
            bl.add_tensor(name, ne, gt, raw)
        abs_offs = bl.write(out_p)

    return abs_offs


_CACHED_GPU_ARGS: list[str] | None = None


def detect_gpu_args(probe_model: Path) -> list[str]:
    """优先使用硬件 GPU（Metal / CUDA / Vulkan -ngl 99）；若运行在禁用 IOKit 的受限沙盒则自动回退 CPU 统一内存后端。"""
    global _CACHED_GPU_ARGS
    if _CACHED_GPU_ARGS is not None:
        return _CACHED_GPU_ARGS
    probe_cmd = [
        str(COMPLETION_BIN), "-m", str(probe_model),
        "-p", "hi", "-n", "1", "-c", "64", "-ngl", "99", "-fit", "off",
        "--no-conversation", "--simple-io",
    ]
    res = subprocess.run(probe_cmd, capture_output=True, text=True, encoding="latin1")
    if res.returncode == 0:
        _CACHED_GPU_ARGS = ["-ngl", "99", "-fit", "off"]
        print("  [INFO] 硬件 GPU 加速可用，启用 `-ngl 99 -fit off`")
    else:
        _CACHED_GPU_ARGS = ["-ngl", "0", "-fit", "off", "-dev", "none"]
        print("  [INFO] 当前处于 IOKit 受限沙盒，自动切换 `-ngl 0 -fit off -dev none` 统一内存后端验证全部流水线")
    return _CACHED_GPU_ARGS


def run_completion(model_path: Path, prompt: str, slot_bank: int,
                   extra_args: list[str] | None = None,
                   extra_env: dict[str, str] | None = None) -> tuple[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("LLAMA_MOE_"):
            del env[k]
    if extra_env:
        env.update(extra_env)

    gpu_args = detect_gpu_args(model_path)
    cmd = [
        str(COMPLETION_BIN),
        "-m", str(model_path),
        "-p", prompt,
        "-n", "12",
        "--temp", "0",
        "--seed", "42",
        "-c", "256",
        *gpu_args,
        "--no-conversation",
        "--simple-io",
        "--direct-io",
    ]
    if slot_bank > 0:
        cmd.extend(["--moe-slot-bank", str(slot_bank)])
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="latin1")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr


def parse_prof_summary(stderr_text: str) -> dict[str, str]:
    m = re.search(r"\[les\] prof-summary\[([^\]]+)\]: (.*)", stderr_text)
    if not m:
        raise AssertionError(f"Missing [les] prof-summary in stderr:\n{stderr_text[-2000:]}")
    out = {"transport": m.group(1)}
    for kv in re.findall(r"([a-zA-Z0-9_]+)=([0-9.a-zA-Z_/-]+)", m.group(2)):
        out[kv[0]] = kv[1]
    return out


def verify_arch(tmp_dir: Path, arch_name: str, builder_fn) -> dict:
    print(f"\n=== [验证架构: {arch_name}] ===")
    plain_gguf = tmp_dir / f"{arch_name}_plain.gguf"
    les_gguf = tmp_dir / f"{arch_name}.les.gguf"
    la2_gguf = tmp_dir / f"{arch_name}_la2.les.gguf"

    abs_offs = builder_fn(plain_gguf, les_gguf, la2_gguf)
    carrier_offs = [v for k, v in abs_offs.items() if k.endswith(".moe_exps_packed.weight")]
    assert carrier_offs and all(off % 16384 == 0 for off in carrier_offs), f"Carrier misaligned: {carrier_offs}"
    print(f"  [PASS] 16 KiB 页边界对齐校验通过 (first_carrier_off={min(carrier_offs)}, mod 16384 == 0)")

    # >70 字符提示词 -> >70 个 token，充分覆盖 64-token Prefill 尾部零 I/O 种子提升滑动窗口
    prompt = "MFlashKV_MoE_SSD_resident_zero_page_fault_pipeline_verification_prompt_2026!"

    # 1. 原生路由全矩阵对拍：Plain GGUF vs LES G0 vs B0 vs B1 (LFU+Seed) vs B2 vs Wave-A/B (K_B=2)
    out_plain, _ = run_completion(plain_gguf, prompt, slot_bank=0)
    out_g0, _ = run_completion(les_gguf, prompt, slot_bank=0,
                               extra_env={"LLAMA_MOE_LOOKAHEAD_PREFETCH": "0"})
    out_b0, _ = run_completion(les_gguf, prompt, slot_bank=16,
                               extra_env={"LLAMA_MOE_DECODE_WINDOW": "0",
                                          "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0",
                                          "LLAMA_MOE_PROFILE_STAGES": "1"})
    out_b1, err_b1 = run_completion(les_gguf, prompt, slot_bank=16,
                                    extra_env={"LLAMA_MOE_DECODE_WINDOW": "9",
                                               "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0",
                                               "LLAMA_MOE_PROFILE_STAGES": "1"})
    out_b2, _ = run_completion(les_gguf, prompt, slot_bank=16,
                               extra_env={"LLAMA_MOE_DECODE_WINDOW": "9",
                                          "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1",
                                          "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "4",
                                          "LLAMA_MOE_PROFILE_STAGES": "1"})
    out_wab, _ = run_completion(les_gguf, prompt, slot_bank=16,
                                extra_env={"LLAMA_MOE_DECODE_WINDOW": "9",
                                           "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1",
                                           "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "4",
                                           "LLAMA_MOE_MATMUL_SPLIT": "2",
                                           "LLAMA_MOE_READ_DELAY_US": "400",
                                           "LLAMA_MOE_PROFILE_STAGES": "1"})

    assert out_plain == out_g0, f"{arch_name} Plain != G0:\n{out_plain!r}\n{out_g0!r}"
    assert out_plain == out_b0, f"{arch_name} Plain != B0:\n{out_plain!r}\n{out_b0!r}"
    assert out_plain == out_b1, f"{arch_name} Plain != B1:\n{out_plain!r}\n{out_b1!r}"
    assert out_plain == out_b2, f"{arch_name} Plain != B2:\n{out_plain!r}\n{out_b2!r}"
    assert out_plain == out_wab, f"{arch_name} Plain != Wave-A/B:\n{out_plain!r}\n{out_wab!r}"
    print("  [PASS] 原生路由全矩阵逐字一致 (Plain GGUF == LES G0 == B0 == B1 == B2 == Wave-A/B)")

    prof_b1 = parse_prof_summary(err_b1)
    assert int(prof_b1["seeded"]) > 0, f"Prefill 64-token 种子提升未生效: {prof_b1}"
    assert int(prof_b1["majflt_decode"]) == 0, f"检测到解码主缺页: {prof_b1}"
    print(f"  [PASS] Prefill 64-token 零 I/O 种子提升生效 (seeded={prof_b1['seeded']}, majflt_decode=0)")

    # 2. 跨 2 层承诺前瞻 Commit-2（双层 MLP 前瞻头 + probs_in 旁路）：
    #    G0 vs UMA-Direct vs Discrete-Staged（注入 500us 延迟压测在途 Join 与 pread || H2D 微流水）
    csv_uma = tmp_dir / f"{arch_name}_prof_uma.csv"
    csv_stg = tmp_dir / f"{arch_name}_prof_staged.csv"

    out_c2_g0, _ = run_completion(
        la2_gguf, prompt, slot_bank=0,
        extra_args=["--moe-predictor"],
        extra_env={"LLAMA_MOE_LOOKAHEAD_PREFETCH": "0"},
    )
    out_c2_uma, err_c2_uma = run_completion(
        la2_gguf, prompt, slot_bank=16,
        extra_args=["--moe-predictor"],
        extra_env={
            "LLAMA_MOE_DECODE_WINDOW": "9",
            "LLAMA_MOE_LAYER_WINDOWS": "0:11,1:10",
            "LLAMA_MOE_MATMUL_SPLIT": "2",
            "LLAMA_MOE_READ_DELAY_US": "500",
            "LLAMA_MOE_PROFILE_STAGES": "1",
            "LLAMA_MOE_PROFILE_CSV": str(csv_uma),
        },
    )
    out_c2_stg, err_c2_stg = run_completion(
        la2_gguf, prompt, slot_bank=16,
        extra_args=["--moe-predictor"],
        extra_env={
            "LLAMA_MOE_TRANSPORT": "staged",
            "LLAMA_MOE_DECODE_WINDOW": "9",
            "LLAMA_MOE_LAYER_WINDOWS": "0:11,1:10",
            "LLAMA_MOE_MATMUL_SPLIT": "2",
            "LLAMA_MOE_READ_DELAY_US": "500",
            "LLAMA_MOE_PROFILE_STAGES": "1",
            "LLAMA_MOE_PROFILE_CSV": str(csv_stg),
        },
    )

    assert out_c2_g0 == out_c2_uma, f"{arch_name} Commit-2 G0 != UMA-Direct:\n{out_c2_g0!r}\n{out_c2_uma!r}"
    assert out_c2_g0 == out_c2_stg, f"{arch_name} Commit-2 G0 != Discrete-Staged:\n{out_c2_g0!r}\n{out_c2_stg!r}"
    print("  [PASS] Commit-2 (双层 MLP 前瞻头 + Wave-A/B + 偏斜层配额) 跨 G0 / UMA-Direct / Discrete-Staged 逐字一致")

    prof_uma = parse_prof_summary(err_c2_uma)
    prof_stg = parse_prof_summary(err_c2_stg)
    for label, p in (("UMA-Direct", prof_uma), ("Discrete-Staged", prof_stg)):
        assert int(p["pfskip"]) == 0, f"{label} pfskip != 0: {p}"
        assert int(p["dup_reads"]) == 0, f"{label} dup_reads != 0: {p}"
        assert int(p["majflt_decode"]) == 0, f"{label} majflt_decode != 0: {p}"
        assert int(p["pf_sub"]) > 0, f"{label} pf_sub == 0: {p}"
    assert "transport=uma-direct-preadv" in err_c2_uma
    assert "transport=discrete-staged-h2d-subpipe" in err_c2_stg

    with csv_uma.open() as fp:
        rows_uma = list(csv.DictReader(fp))
    with csv_stg.open() as fp:
        rows_stg = list(csv.DictReader(fp))
    assert len(rows_uma) > 0 and len(rows_stg) > 0, "Profile CSV rows empty"

    print(f"  [PASS] UMA-Direct 审计: hits={prof_uma['hits']} joins={prof_uma['inflight_joins']} "
          f"sync_miss={prof_uma['sync_miss']} pf_sub={prof_uma['pf_sub']} pfskip=0 dup_reads=0 majflt=0")
    print(f"  [PASS] Discrete-Staged 审计: hits={prof_stg['hits']} joins={prof_stg['inflight_joins']} "
          f"sync_miss={prof_stg['sync_miss']} pf_sub={prof_stg['pf_sub']} pfskip=0 dup_reads=0 majflt=0")
    return {"arch": arch_name, "uma": prof_uma, "staged": prof_stg}


def main() -> int:
    if not COMPLETION_BIN.exists():
        raise SystemExit(f"Missing binary: {COMPLETION_BIN} (build first)")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ssd_llm_wp12_verify_"))
    try:
        r_olmoe = verify_arch(tmp_dir, "olmoe", build_olmoe_fixtures)
        r_qwen = verify_arch(tmp_dir, "qwen35moe", build_qwen35moe_fixtures)
        print("\n=== [ALL WP1 + WP2 VERIFICATION CHECKS PASSED] ===")
        print(json.dumps([r_olmoe, r_qwen], indent=2, ensure_ascii=False))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
