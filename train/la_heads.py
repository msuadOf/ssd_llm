#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SSD-LLM (MFlashKV-MoE) WP3：跨 S 层承诺式前瞻路由头（LookaheadHeadBank）、
两阶段自蒸馏损失函数与 HuggingFace MoE 冻结主干钩子适配器。

覆盖架构：
- OLMoE (`OlmoeForCausalLM`)
- Qwen2-MoE / Qwen3-MoE / Qwen3.5-MoE / Qwen3.6-MoE（含混合 Gated DeltaNet + Full Attention + Shared Expert）
- MiniCPM-MoE / Mixtral 等标准 `gate` + `experts` MoE 解码层

核心约束（严格对齐 DESIGN.md 第 7 节）：
- 100% 冻结原模型全部词嵌入、注意力/SSM、归一化、共享专家、原生路由器与路由专家权重；
- 仅训练轻量级跨 S 层前瞻头（单层 Linear 或带 SiLU 瓶颈的两层 MLP），导出数十 MiB 的 `la.gguf`
  并无损附加至已有量化 `.les.gguf` 模型。
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class LookaheadConfig:
    arch: str = "qwen35moe"
    n_layer: int = 40
    n_embd: int = 2048
    n_expert: int = 256
    n_expert_used: int = 8
    commit_span: int = 2
    head_type: str = "mlp"        # "mlp" (2-layer SiLU bottleneck) 或 "linear" (1-layer)
    la_rank: int = 256            # 仅 head_type == "mlp" 时生效
    bias: bool = True
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    dense_lead_layers: int = 0    # 前若干稠密层不设 MoE 路由器（如 DeepSeek/MiniCPM 变体）

    def target_layers(self) -> List[int]:
        lo = max(self.commit_span, self.dense_lead_layers)
        return [il for il in range(lo, self.n_layer) if (il - self.commit_span) >= 0]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LookaheadConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


class SingleLayerLookaheadHead(nn.Module):
    """单层线性前瞻路由头，对应 GGUF 张量 `blk.{l}.ffn_gate_inp_pred.{weight,bias}`。"""

    def __init__(self, n_embd: int, n_expert: int, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(n_embd, n_expert, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class BottleneckMLPLookaheadHead(nn.Module):
    """两层 SiLU 瓶颈前瞻路由头，严格对应 C++ 图算子：
    `h = silu(la_up(x) + la_up_b); logits = la_down(h) + la_down_b`
    GGUF 张量命名：
    - `blk.{l}.ffn_gate_inp_la_up.{weight,bias}`
    - `blk.{l}.ffn_gate_inp_la_down.{weight,bias}`
    """

    def __init__(self, n_embd: int, la_rank: int, n_expert: int, bias: bool = True) -> None:
        super().__init__()
        self.la_up = nn.Linear(n_embd, la_rank, bias=bias)
        self.la_down = nn.Linear(la_rank, n_expert, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.la_down(F.silu(self.la_up(x)))


class LookaheadHeadBank(nn.Module):
    """管理全模型所有目标层 `l >= S` 的跨层承诺前瞻头集合。"""

    def __init__(self, cfg: LookaheadConfig) -> None:
        super().__init__()
        if cfg.commit_span < 1 or cfg.commit_span > 4:
            raise ValueError(f"commit_span must be in [1, 4], got {cfg.commit_span}")
        if cfg.head_type not in ("mlp", "linear"):
            raise ValueError(f"head_type must be 'mlp' or 'linear', got {cfg.head_type!r}")
        self.cfg = cfg
        self.heads = nn.ModuleDict()
        for il in cfg.target_layers():
            if cfg.head_type == "mlp":
                head: nn.Module = BottleneckMLPLookaheadHead(
                    cfg.n_embd, cfg.la_rank, cfg.n_expert, bias=cfg.bias
                )
            else:
                head = SingleLayerLookaheadHead(cfg.n_embd, cfg.n_expert, bias=cfg.bias)
            self.heads[str(il)] = head

    def has_target(self, target_layer: int) -> bool:
        return str(target_layer) in self.heads

    def forward_layer(self, target_layer: int, pre_moe_src_hidden: torch.Tensor) -> torch.Tensor:
        head = self.heads[str(target_layer)]
        orig_dtype = pre_moe_src_hidden.dtype
        param_dtype = next(head.parameters()).dtype
        out = head(pre_moe_src_hidden.to(param_dtype))
        return out.to(orig_dtype) if orig_dtype == torch.float32 else out.float()

    @torch.no_grad()
    def warm_init_from_native_routers(self, router_weights: Dict[int, torch.Tensor]) -> None:
        """利用目标层原生路由器权重做热启动初始化：
        - Linear 模式：直接复制原生路由器权重；
        - MLP 模式：对原生路由器做截断 SVD 低秩分解初始化，大幅加速 Stage A 收敛。
        """
        for key, head in self.heads.items():
            il = int(key)
            w = router_weights.get(il)
            if w is None:
                continue
            w_f32 = w.detach().float()  # [n_expert, n_embd]
            if isinstance(head, SingleLayerLookaheadHead):
                head.proj.weight.copy_(w_f32.to(head.proj.weight.device, head.proj.weight.dtype))
                if head.proj.bias is not None:
                    head.proj.bias.zero_()
            elif isinstance(head, BottleneckMLPLookaheadHead):
                # 由于中间经过 SiLU(u) ≈ 0.5 * u（零点一阶近似斜率为 0.5），采用 SVD 低秩近似作温和热启动
                rank = head.la_up.out_features
                u, s, vh = torch.linalg.svd(w_f32, full_matrices=False)
                r_eff = min(rank, s.numel())
                head.la_up.weight.zero_()
                head.la_down.weight.zero_()
                s_sqrt = torch.sqrt(s[:r_eff]).unsqueeze(1)
                up_init = vh[:r_eff, :] * s_sqrt                    # [r_eff, n_embd]
                down_init = (u[:, :r_eff] * s_sqrt.T) * 1.4         # 补偿 SiLU 压缩系数
                head.la_up.weight[:r_eff, :].copy_(
                    up_init.to(head.la_up.weight.device, head.la_up.weight.dtype)
                )
                head.la_down.weight[:, :r_eff].copy_(
                    down_init.to(head.la_down.weight.device, head.la_down.weight.dtype)
                )
                if head.la_up.bias is not None:
                    head.la_up.bias.zero_()
                if head.la_down.bias is not None:
                    head.la_down.bias.zero_()

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "config": self.cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, map_location: str | torch.device = "cpu") -> Tuple["LookaheadHeadBank", Dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = LookaheadConfig.from_dict(payload["config"])
        bank = cls(cfg)
        bank.load_state_dict(payload["state_dict"], strict=True)
        return bank, payload.get("meta", {})


# ---------------------------------------------------------------------------------------------
# Stage A & Stage B 损失函数与路由评价指标（对齐 DESIGN.md 7.1 & 7.2）
# ---------------------------------------------------------------------------------------------

def stage_a_layer_loss(
    la_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    top_k: int,
    lambda_topk: float = 0.5,
    temperature: float = 1.0,
    margin: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """单层路由分布蒸馏损失：
    L_StageA(l) = KL(p_orig || p_LA) + lambda_topk * L_TopK(p_orig, p_LA)

    其中 L_TopK 由两项构成：
    1. Top-k 焦点交叉熵：对教师选中的 Top-k 专家集合赋予截断归一化软目标权重；
    2. Top-k 边界排序铰链损失：要求学生对教师 Top-k 最低专家的打分高于第 (k+1) 名专家至少 `margin`，
       直接对齐推理期的 Top-k 离散选集命中率（Recall@k）。
    """
    z_s = la_logits.float().reshape(-1, la_logits.size(-1))
    z_t = teacher_logits.float().reshape(-1, teacher_logits.size(-1)).detach()

    inv_t = 1.0 / max(temperature, 1e-4)
    log_p_s = F.log_softmax(z_s * inv_t, dim=-1)
    p_t = F.softmax(z_t * inv_t, dim=-1)
    kl_full = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature * temperature)

    k = min(top_k, z_t.size(-1))
    t_topk_vals, t_topk_idx = torch.topk(z_t, k=k, dim=-1)
    t_topk_probs = F.softmax(t_topk_vals * inv_t, dim=-1)
    s_at_t_topk = torch.gather(log_p_s, dim=-1, index=t_topk_idx)
    topk_ce = -(t_topk_probs * s_at_t_topk).sum(dim=-1).mean()

    if k < z_t.size(-1):
        # 取教师非 Top-k 中的最高竞争者（第 k+1 名与前 4 个边界负样本）构建成对 margin 排序损失
        neg_k = min(k + 4, z_t.size(-1))
        _, t_neg_all = torch.topk(z_t, k=neg_k, dim=-1)
        hard_neg_idx = t_neg_all[:, k:]                          # [N, <=4]
        s_pos_min = torch.gather(z_s, -1, t_topk_idx).min(dim=-1, keepdim=True).values
        s_neg_vals = torch.gather(z_s, -1, hard_neg_idx)
        rank_hinge = F.relu(margin - (s_pos_min - s_neg_vals)).mean()
    else:
        rank_hinge = z_s.new_zeros(())

    topk_loss = topk_ce + rank_hinge
    total = kl_full + lambda_topk * topk_loss

    with torch.no_grad():
        s_topk_idx = torch.topk(z_s, k=k, dim=-1).indices
        # 向量化计算精确 Recall@k = |TopK(z_t) ∩ TopK(z_s)| / k
        n_exp = z_t.size(-1)
        t_mask = torch.zeros((z_t.size(0), n_exp), dtype=torch.bool, device=z_t.device)
        s_mask = torch.zeros_like(t_mask)
        t_mask.scatter_(1, t_topk_idx, True)
        s_mask.scatter_(1, s_topk_idx, True)
        recall = (t_mask & s_mask).sum(dim=-1).float().mean().item() / float(k)

    return total, {
        "loss": float(total.detach().item()),
        "kl": float(kl_full.detach().item()),
        "topk_loss": float(topk_loss.detach().item()),
        "recall_at_k": recall,
    }


def sparse_teacher_kl_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """基于离线缓存 Teacher Top-K（默认 K=128）稀疏输出分布的精确 KL 散度：
    将词表划分为「Top-K 显式桶 + 剩余尾部聚合桶（1 - sum_{i in TopK} P_t(i)）」，
    在无需驻留教师模型、且无需存全词表 float32 张量的前提下保持严格概率归一（KL >= 0）。
    """
    # student_logits: [B, T, V], teacher_topk_ids: [B, T, K], teacher_topk_logprobs: [B, T, K]
    z_s = student_logits.float()
    if temperature != 1.0:
        z_s = z_s / temperature
    log_p_s_full = F.log_softmax(z_s, dim=-1)  # [B, T, V]

    idx = teacher_topk_ids.long()
    t_log_p = teacher_topk_logprobs.float()
    if temperature != 1.0:
        # 缓存存储的是 T=1 的 log_prob（对 Top-128 近似重标度并包含余项桶）
        t_p_raw = torch.exp(t_log_p / temperature)
        t_p = t_p_raw / t_p_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        t_log_p = torch.log(t_p.clamp_min(1e-12))
    else:
        t_p = torch.exp(t_log_p)

    s_log_p_topk = torch.gather(log_p_s_full, dim=-1, index=idx)  # [B, T, K]

    # Top-K 部分 KL: sum_i P_t(i) * (log P_t(i) - log P_s(i))
    kl_head = (t_p * (t_log_p - s_log_p_topk)).sum(dim=-1)        # [B, T]

    # 尾部剩余概率质量桶: P_tail = max(0, 1 - sum TopK)
    t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=0.0, max=1.0)
    s_head_mass = torch.exp(s_log_p_topk).sum(dim=-1).clamp(max=1.0 - 1e-7)
    s_tail = (1.0 - s_head_mass).clamp_min(1e-7)
    kl_tail = torch.where(
        t_tail > 1e-6,
        t_tail * (torch.log(t_tail.clamp_min(1e-7)) - torch.log(s_tail)),
        torch.zeros_like(t_tail),
    )

    kl_tok = (kl_head + kl_tail) * (temperature * temperature)
    if valid_mask is not None:
        m = valid_mask.float()
        return (kl_tok * m).sum() / m.sum().clamp_min(1.0)
    return kl_tok.mean()


# ---------------------------------------------------------------------------------------------
# HuggingFace MoE 冻结主干结构探测与 Stage A / Stage B 无侵入钩子适配器
# ---------------------------------------------------------------------------------------------

ARCH_MAP = {
    "olmoe": "olmoe",
    "qwen2_moe": "qwen2moe",
    "qwen3_moe": "qwen3moe",
    "qwen3_5_moe": "qwen35moe",
    "qwen3_5_moe_text": "qwen35moe",
    "qwen3_6_moe": "qwen35moe",
    "qwen3_6_moe_text": "qwen35moe",
    "qwen35moe": "qwen35moe",
    "minicpm_moe": "minicpm5_moe",
    "minicpm5_moe": "minicpm5_moe",
}


@dataclasses.dataclass
class MoELayerHandles:
    layer_idx: int
    block: nn.Module
    pre_moe_norm: nn.Module
    moe_block: nn.Module
    router_gate: nn.Module


def detect_hf_moe_layers(model: nn.Module) -> Tuple[List[MoELayerHandles], LookaheadConfig]:
    """自动识别 HuggingFace MoE 模型各层的 `post_attention_layernorm`、`mlp/block_sparse_moe` 与 `gate`。"""
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = getattr(inner, "language_model")
        inner = getattr(inner, "model", inner)
    layers_seq = getattr(inner, "layers", None)
    if layers_seq is None:
        raise RuntimeError("无法在模型上定位 `model.layers` 解码层序列")

    handles: List[MoELayerHandles] = []
    n_embd = 0
    n_expert = 0

    for il, blk in enumerate(layers_seq):
        norm = (
            getattr(blk, "post_attention_layernorm", None)
            or getattr(blk, "ffn_norm", None)
            or getattr(blk, "pre_feedforward_layernorm", None)
        )
        moe = (
            getattr(blk, "mlp", None)
            or getattr(blk, "block_sparse_moe", None)
            or getattr(blk, "feed_forward", None)
        )
        if norm is None or moe is None:
            continue
        gate = getattr(moe, "gate", None) or getattr(moe, "router", None)
        if gate is None:
            continue
        gate_linear = getattr(gate, "wg", gate) if not hasattr(gate, "weight") else gate
        if not hasattr(gate_linear, "weight"):
            continue
        w = gate_linear.weight
        n_expert, n_embd = int(w.shape[0]), int(w.shape[1])
        handles.append(MoELayerHandles(
            layer_idx=il,
            block=blk,
            pre_moe_norm=norm,
            moe_block=moe,
            router_gate=gate,
        ))

    if not handles:
        raise RuntimeError("模型中未检测到包含路由门控 (gate/router) 的稀疏 MoE 层")

    hf_cfg = getattr(model, "config", None)
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    raw_model_type = str(getattr(text_cfg, "model_type", "qwen35moe")).lower()
    gguf_arch = ARCH_MAP.get(raw_model_type, raw_model_type)
    n_used = int(
        getattr(text_cfg, "num_experts_per_tok", 0)
        or getattr(text_cfg, "num_selected_experts", 0)
        or getattr(text_cfg, "top_k", 0)
        or 8
    )
    norm_topk = bool(getattr(text_cfg, "norm_topk_prob", True))
    scale = float(getattr(text_cfg, "routed_scaling_factor", 1.0))
    dense_lead = handles[0].layer_idx

    la_cfg = LookaheadConfig(
        arch=gguf_arch,
        n_layer=len(layers_seq),
        n_embd=n_embd,
        n_expert=n_expert,
        n_expert_used=n_used,
        norm_topk_prob=norm_topk,
        routed_scaling_factor=scale,
        dense_lead_layers=dense_lead,
    )
    return handles, la_cfg


def freeze_backbone_parameters(model: nn.Module) -> int:
    """100% 冻结原模型全部参数并切换至 eval 模式，返回冻结总参数量。"""
    model.eval()
    total = 0
    for p in model.parameters():
        p.requires_grad_(False)
        total += p.numel()
    return total


def extract_native_router_weights(handles: Iterable[MoELayerHandles]) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for h in handles:
        g = h.router_gate
        w = getattr(g, "weight", None)
        if w is None and hasattr(g, "wg"):
            w = g.wg.weight
        if w is not None:
            out[h.layer_idx] = w.detach().cpu().float()
    return out


class StageAParallelCapture:
    """Stage A 单次前向全层并行采集器：
    一次 `torch.no_grad()` 原模型前向即可同时捕获：
    - 每层 MoE 输入归一化后的特征 `pre_moe_hidden[l]`（即 C++ 图中的 `ffn_norm` 输出 `cur`）
    - 每层原生路由器的未归一化输出 `native_router_logits[l]`
    """

    def __init__(self, handles: List[MoELayerHandles]) -> None:
        self.handles = handles
        self.pre_moe_hidden: Dict[int, torch.Tensor] = {}
        self.native_router_logits: Dict[int, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> "StageAParallelCapture":
        self.clear()
        for h in self.handles:
            il = h.layer_idx

            def _norm_hook(_mod: nn.Module, _inp: Any, out: Any, layer_id: int = il) -> None:
                t = out[0] if isinstance(out, tuple) else out
                self.pre_moe_hidden[layer_id] = t.detach()

            def _gate_hook(_mod: nn.Module, inp: Any, out: Any, layer_id: int = il) -> None:
                # 优先直接用输入特征与原生 gate 线性权重计算未归一化的 raw router_logits [N, E]，
                # 避免 transformers 5.x TopKRouter (如 OlmoeTopKRouter) 在返回值中已做完 softmax 导致二次 softmax。
                w = getattr(_mod, "weight", None)
                b = getattr(_mod, "bias", None)
                if w is None and hasattr(_mod, "wg"):
                    w = getattr(_mod.wg, "weight", None)
                    b = getattr(_mod.wg, "bias", None)
                if w is not None and len(inp) > 0 and isinstance(inp[0], torch.Tensor):
                    x_in = inp[0].detach()
                    self.native_router_logits[layer_id] = F.linear(
                        x_in.reshape(-1, int(w.shape[1])).float(),
                        w.detach().float(),
                        b.detach().float() if b is not None else None,
                    )
                elif isinstance(out, torch.Tensor) and out.shape[-1] == self._n_exp(layer_id):
                    self.native_router_logits[layer_id] = out.detach().float()
                elif isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor) and out[0].shape[-1] == self._n_exp(layer_id):
                    self.native_router_logits[layer_id] = out[0].detach().float()

            self._hooks.append(h.pre_moe_norm.register_forward_hook(_norm_hook))
            self._hooks.append(h.router_gate.register_forward_hook(_gate_hook))
        return self

    def _n_exp(self, layer_id: int) -> int:
        for h in self.handles:
            if h.layer_idx == layer_id:
                w = getattr(h.router_gate, "weight", None)
                if w is None and hasattr(h.router_gate, "wg"):
                    w = getattr(h.router_gate.wg, "weight", None)
                return int(w.shape[0]) if w is not None else -1
        return -1

    def clear(self) -> None:
        self.pre_moe_hidden.clear()
        self.native_router_logits.clear()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()
        self.clear()


def _classify_router_probe_item(item: torch.Tensor, top_k: int, n_exp: int) -> Tuple[str, torch.dtype, int]:
    if item.dtype in (torch.int16, torch.int32, torch.int64):
        return ("topk_idx", item.dtype, item.ndim)
    if item.shape[-1] == top_k and top_k != n_exp:
        return ("topk_weights", item.dtype, item.ndim)
    if item.shape[-1] == n_exp:
        p_f = item.detach().float()
        nz = int((p_f != 0).sum().item())
        s = float(p_f.sum().item())
        nonneg = bool((p_f >= 0).all().item())
        if nz == top_k and top_k < n_exp:
            return ("sparse_full_weights", item.dtype, item.ndim)
        if nonneg and abs(s - 1.0) < 1e-3:
            return ("full_probs", item.dtype, item.ndim)
        return ("full_logits", item.dtype, item.ndim)
    return ("full_logits", item.dtype, item.ndim)


@contextlib.contextmanager
def committed_routing_context(
    handles: List[MoELayerHandles],
    bank: LookaheadHeadBank,
    capture_stage_a_reg: bool = True,
):
    """Stage B 跨 S 层承诺路由（Commit-S）端到端前向注入上下文：
    同时无缝兼容 transformers 4.x (`nn.Linear` gate) 与 transformers 5.x (`OlmoeTopKRouter` /
    `Qwen3MoeTopKRouter` 等返回 `(probs_or_logits, topk_scores, topk_indices)` 的自定义路由模块)。
    """
    span = bank.cfg.commit_span
    committed_logits: Dict[int, torch.Tensor] = {}
    native_logits_for_reg: Dict[int, torch.Tensor] = {}
    router_specs: Dict[int, Any] = {}
    hooks: List[torch.utils.hooks.RemovableHandle] = []
    saved_forwards: List[Tuple[nn.Module, Callable[..., Any]]] = []

    handle_by_idx = {h.layer_idx: h for h in handles}

    try:
        for h in handles:
            il = h.layer_idx
            tgt = il + span
            if bank.has_target(tgt) and tgt in handle_by_idx:
                def _src_norm_hook(_mod: nn.Module, _inp: Any, out: Any, target_il: int = tgt) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    committed_logits[target_il] = bank.forward_layer(target_il, t.detach())

                hooks.append(h.pre_moe_norm.register_forward_hook(_src_norm_hook))

        for h in handles:
            il = h.layer_idx
            if not bank.has_target(il):
                continue
            gate_mod = h.router_gate
            orig_fwd = gate_mod.forward
            saved_forwards.append((gate_mod, orig_fwd))

            def _make_patched_gate_fwd(layer_id: int, g_mod: nn.Module, orig_fn: Callable[..., Any]):
                def _patched_fwd(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
                    z_la = committed_logits.get(layer_id)
                    if z_la is None:
                        return orig_fn(hidden_states, *args, **kwargs)

                    if capture_stage_a_reg:
                        with torch.no_grad():
                            w = getattr(g_mod, "weight", None)
                            b = getattr(g_mod, "bias", None)
                            if w is None and hasattr(g_mod, "wg"):
                                w = getattr(g_mod.wg, "weight", None)
                                b = getattr(g_mod.wg, "bias", None)
                            if w is not None:
                                native_logits_for_reg[layer_id] = F.linear(
                                    hidden_states.detach().reshape(-1, int(w.shape[1])).float(),
                                    w.detach().float(),
                                    b.detach().float() if b is not None else None,
                                )

                    if isinstance(g_mod, nn.Linear):
                        flat_z = z_la.reshape(hidden_states.shape[:-1] + (z_la.shape[-1],))
                        return flat_z.to(hidden_states.dtype)

                    n_exp = int(z_la.shape[-1])
                    k = int(getattr(g_mod, "top_k", bank.cfg.n_expert_used))
                    norm_prob = bool(getattr(g_mod, "norm_topk_prob", bank.cfg.norm_topk_prob))

                    spec = router_specs.get(layer_id)
                    if spec is None:
                        with torch.no_grad():
                            sample = hidden_states[:1] if hidden_states.ndim == 2 else hidden_states[:1, :1]
                            probe = orig_fn(sample, *args, **kwargs)
                            if isinstance(probe, torch.Tensor):
                                spec = ("tensor", _classify_router_probe_item(probe.reshape(-1, probe.shape[-1])[:1], k, n_exp))
                            elif isinstance(probe, tuple):
                                spec = (
                                    "tuple",
                                    tuple(
                                        _classify_router_probe_item(p.reshape(-1, p.shape[-1])[:1], k, n_exp)
                                        for p in probe
                                    ),
                                )
                            else:
                                spec = ("fallback", None)
                            router_specs[layer_id] = spec

                    z_2d = z_la.reshape(-1, n_exp).float()
                    probs = F.softmax(z_2d, dim=-1)
                    topk_weights, topk_idx = torch.topk(probs, k=k, dim=-1)
                    if norm_prob:
                        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

                    def _build_item(item_spec: Tuple[str, torch.dtype, int]) -> torch.Tensor:
                        kind, dt, nd = item_spec
                        if kind == "topk_idx":
                            t_out = topk_idx.to(dt)
                        elif kind == "topk_weights":
                            t_out = topk_weights.to(dt)
                        elif kind == "sparse_full_weights":
                            t_out = torch.zeros_like(probs).scatter_(1, topk_idx, topk_weights).to(dt)
                        elif kind == "full_probs":
                            t_out = probs.to(dt)
                        else:
                            t_out = z_2d.to(dt)
                        if nd == 3 and hidden_states.ndim == 3:
                            t_out = t_out.reshape(hidden_states.shape[0], hidden_states.shape[1], t_out.shape[-1])
                        return t_out

                    if spec[0] == "tensor":
                        return _build_item(spec[1])
                    if spec[0] == "tuple":
                        return tuple(_build_item(s_i) for s_i in spec[1])
                    return z_2d.to(hidden_states.dtype)

                return _patched_fwd

            gate_mod.forward = _make_patched_gate_fwd(il, gate_mod, orig_fwd)  # type: ignore[method-assign]

        yield committed_logits, native_logits_for_reg
    finally:
        for mod, fn in saved_forwards:
            mod.forward = fn  # type: ignore[method-assign]
        for hk in hooks:
            hk.remove()
        committed_logits.clear()
        native_logits_for_reg.clear()
