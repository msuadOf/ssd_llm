#include "models.h"
#include "llama-kv-cache.h"
#include "llama-moe-experts.h"
#include "llama-moe-slot.h"

void llama_model_olmoe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
    switch (hparams.n_layer) {
        case 16: type = LLM_TYPE_A1_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_olmoe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t dec_c = moe_decode_window();
    const int64_t k_pf  = moe_prefetch_slots();
    const std::vector<int32_t> layer_c = moe_layer_windows();
    const bool dec_enabled = dec_c > 0 && !layer_c.empty();
    auto width_of = [&](int moe_idx) -> int64_t {
        if (!dec_enabled || moe_idx < 0 || moe_idx >= (int) layer_c.size()) {
            return 0;
        }
        return (int64_t) layer_c[(size_t) moe_idx] + k_pf;
    };
    const int64_t prefill_cap = moe_slot_bank_size();
    const char * pp_env = getenv("LLAMA_MOE_PREFILL_PINGPONG");
    const bool pf_pingpong = moe_slot_bank_enabled() && !(pp_env && pp_env[0] == '0') && (prefill_cap >= (int64_t) n_expert);
    const int64_t pf_banks = pf_pingpong ? 2 : 1;

    const llm_tensor fam_ids[4] = {
        LLM_TENSOR_FFN_GATE_UP_EXPS, LLM_TENSOR_FFN_GATE_EXPS,
        LLM_TENSOR_FFN_UP_EXPS,      LLM_TENSOR_FFN_DOWN_EXPS,
    };
    std::map<size_t, std::vector<int>> groups[4];
    for (int il = 0; il < (int) n_layer; ++il) {
        for (int fi = 0; fi < 4; ++fi) {
            const auto * e = moe_experts_entry(tn(fam_ids[fi], "weight", il).str().c_str());
            if (e) {
                groups[fi][e->bytes_per_expert].push_back(il);
            }
        }
    }
    std::map<std::string, int64_t> group_slots;
    for (int fi = 0; fi < 4; ++fi) {
        for (const auto & kv : groups[fi]) {
            int64_t group_total = 0;
            for (int il : kv.second) {
                group_total += width_of(il);
            }
            const int64_t grp_pf = (kv.second.size() > 1 ? pf_banks : 1) * prefill_cap;
            group_slots[tn(fam_ids[fi], "weight", kv.second.front()).str()] =
                dec_enabled ? (grp_pf + group_total) : grp_pf;
        }
    }
    auto slots_for = [&](const LLM_TN_IMPL & name) -> int64_t {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_cap : it->second;
    };

    auto create_routed_tensor = [&](const LLM_TN_IMPL & tensor_name,
                                    const std::initializer_list<int64_t> & dims,
                                    int flags) -> ggml_tensor * {
        if (!moe_slot_bank_enabled()) {
            if (const auto * packed = moe_packed_entry(tensor_name.str().c_str())) {
                return create_packed_expert_view(ml, tensor_name, dims, *packed);
            }
            return create_tensor(tensor_name, dims, flags);
        }

        const bool required = !(flags & TENSOR_NOT_REQUIRED);
        ggml_tensor * tensor = create_tensor_own_alloc(
            ml, tensor_name, dims, flags | TENSOR_NOT_REQUIRED);
        const auto * entry = moe_experts_entry(tensor_name.str().c_str());
        if (!tensor && entry) {
            tensor = create_expert_tensor_from_manifest(ml, tensor_name, dims, entry->type);
        }
        if (!tensor) {
            if (required) {
                throw std::runtime_error(format(
                    "routed tensor '%s' is in neither the GGUF nor the MoE experts",
                    tensor_name.str().c_str()));
            }
            return tensor;
        }
        if (!entry) {
            throw std::runtime_error(format(
                "MoE experts is missing routed tensor '%s'", tensor_name.str().c_str()));
        }
        if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) n_expert) {
            throw std::runtime_error(format(
                "expert tensor '%s' byte size mismatch: tensor=%zu experts=%zu",
                tensor_name.str().c_str(), ggml_nbytes(tensor),
                entry->bytes_per_expert * (size_t) n_expert));
        }
        ml.virtualize_expert_tensor(
            tensor, n_expert, slots_for(tensor_name), entry->type, entry->bytes_per_expert);
        return tensor;
    };

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_gqa}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp        = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,      "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_gate_inp_pred   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_PRED, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_inp_pred_b = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_PRED, "bias",   i), {n_expert},         TENSOR_NOT_REQUIRED);
        if (const ggml_tensor * la_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_GATE_INP_LA_UP, "weight", i).str().c_str())) {
            const int64_t la_rank = la_meta->ne[1];
            if (la_rank > 0) {
                layer.ffn_gate_inp_la_up     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_LA_UP,   "weight", i), {n_embd,  la_rank }, TENSOR_NOT_REQUIRED);
                layer.ffn_gate_inp_la_up_b   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_LA_UP,   "bias",   i), {la_rank          }, TENSOR_NOT_REQUIRED);
                layer.ffn_gate_inp_la_down   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_LA_DOWN, "weight", i), {la_rank, n_expert}, TENSOR_NOT_REQUIRED);
                layer.ffn_gate_inp_la_down_b = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_LA_DOWN, "bias",   i), {n_expert         }, TENSOR_NOT_REQUIRED);
            }
        }

        if (n_expert == 0) {
            throw std::runtime_error("n_expert must be > 0");
        }
        if (n_expert_used == 0) {
            throw std::runtime_error("n_expert_used must be > 0");
        }

        // MoE branch (supports both fused gate_up_exps and separate gate/up)
        layer.ffn_down_exps = create_routed_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff, n_embd, n_expert}, 0);
        layer.ffn_gate_up_exps = create_routed_tensor(
            tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, n_ff * 2, n_expert}, TENSOR_NOT_REQUIRED);
        if (!layer.ffn_gate_up_exps) {
            layer.ffn_gate_exps = create_routed_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff, n_expert}, 0);
            layer.ffn_up_exps   = create_routed_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff, n_expert}, 0);
        }
    }

    if (moe_slot_bank_enabled()) {
        struct fam_t {
            ggml_tensor * llama_layer::* pf;
            ggml_tensor * llama_layer::* pf_dec;
        };
        const fam_t fams[4] = {
            { &llama_layer::ffn_gate_up_exps, &llama_layer::ffn_gate_up_exps_dec },
            { &llama_layer::ffn_gate_exps,    &llama_layer::ffn_gate_exps_dec    },
            { &llama_layer::ffn_up_exps,      &llama_layer::ffn_up_exps_dec      },
            { &llama_layer::ffn_down_exps,    &llama_layer::ffn_down_exps_dec    },
        };

        size_t resident = 0;
        int n_win = 0;
        int n_grp = 0;
        for (int fi = 0; fi < 4; ++fi) {
            for (const auto & kv : groups[fi]) {
                const std::vector<int> & members = kv.second;
                if (members.empty()) {
                    continue;
                }
                ggml_tensor * base = layers[members.front()].*fams[fi].pf;
                if (!base) {
                    continue;
                }
                const auto * e = moe_experts_entry(ggml_get_name(base));
                if (!e || e->bytes_per_expert == 0) {
                    throw std::runtime_error(format(
                        "MoE base '%s' has no usable experts entry", ggml_get_name(base)));
                }
                resident += ggml_nbytes(base);
                n_grp++;

                const int64_t grp_pf_banks = (members.size() > 1) ? pf_banks : 1;
                for (size_t j = 1; j < members.size(); ++j) {
                    ggml_tensor * t = layers[members[j]].*fams[fi].pf;
                    if (t) {
                        ml.alias_expert_slot_tensor(t, base);
                        if (grp_pf_banks == 2 && (members[j] & 1) == 1) {
                            t->view_offs = (size_t) prefill_cap * e->bytes_per_expert;
                        }
                    }
                }
                for (size_t j = 0; j < members.size(); ++j) {
                    auto & L = layers[members[j]];
                    if (j == 0) {
                        const std::string orig = ggml_get_name(base);
                        ggml_set_name(base, (orig + ".base").c_str());
                        const int64_t pf0_off = (grp_pf_banks == 2 && (members[0] & 1) == 1) ? prefill_cap : 0;
                        L.*fams[fi].pf = ml.window_expert_slot_tensor(
                            orig.c_str(), base, pf0_off, prefill_cap, e->bytes_per_expert);
                    }
                    n_win++;
                    if (dec_enabled) {
                        const std::string n2 = format("%s.dec", ggml_get_name(L.*fams[fi].pf));
                        int64_t off = grp_pf_banks * prefill_cap;
                        for (size_t k2 = 0; k2 < j; ++k2) {
                            off += width_of(members[k2]);
                        }
                        const int64_t wj = width_of(members[j]);
                        L.*fams[fi].pf_dec = ml.window_expert_slot_tensor(
                            n2.c_str(), base, off, wj, e->bytes_per_expert);
                    }
                }
            }
        }
        LLAMA_LOG_INFO("%s: OLMoE bank %d groups, %.2f MiB resident; %d prefill windows%s\n",
            __func__, n_grp, resident / 1024.0 / 1024.0, n_win,
            dec_enabled ? format(", %d decode windows (c=%d)", n_win, (int) dec_c).c_str() : "");
    }
}

std::unique_ptr<llm_graph_context> llama_model_olmoe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_olmoe::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llama_kv_ssd_runtime * kv_ssd = (inp_attn && inp_attn->mctx) ? inp_attn->mctx->get_kv_ssd() : nullptr;

    const int commit_s = model.moe_commit_span();
    const bool commit_prefill = []() {
        const char * e = std::getenv("LLAMA_MOE_COMMIT_PREFILL");
        return e && *e && e[0] != '0';
    }();
    const bool commit_active  = (commit_s > 0) && (moe_decode_phase || ubatch.n_tokens == 1 || commit_prefill);
    const bool use_trained_la = model.moe_expert_predictor_enabled();
    std::vector<ggml_tensor *> committed_logits((size_t) std::max<int64_t>(0, n_layer), nullptr);

    auto build_lookahead_logits = [&](ggml_tensor * x, int target) -> ggml_tensor * {
        const auto & tgt = model.layers[target];
        ggml_tensor * logits = nullptr;
        if (use_trained_la && tgt.ffn_gate_inp_la_up && tgt.ffn_gate_inp_la_down) {
            ggml_tensor * h = build_lora_mm(tgt.ffn_gate_inp_la_up, x);
            if (tgt.ffn_gate_inp_la_up_b) {
                h = ggml_add(ctx0, h, tgt.ffn_gate_inp_la_up_b);
            }
            h = ggml_silu(ctx0, h);
            logits = build_lora_mm(tgt.ffn_gate_inp_la_down, h);
            if (tgt.ffn_gate_inp_la_down_b) {
                logits = ggml_add(ctx0, logits, tgt.ffn_gate_inp_la_down_b);
            }
        } else if (use_trained_la && tgt.ffn_gate_inp_pred) {
            logits = build_lora_mm(tgt.ffn_gate_inp_pred, x);
            if (tgt.ffn_gate_inp_pred_b) {
                logits = ggml_add(ctx0, logits, tgt.ffn_gate_inp_pred_b);
            }
        } else {
            logits = build_lora_mm(tgt.ffn_gate_inp, x);
        }
        if (hparams.expert_router_f32) {
            ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        }
        return logits;
    };

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
            cb(Qcur, "Qcur", il);

            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
            cb(Kcur, "Kcur", il);

            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
            cb(Vcur, "Vcur", il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, NULL, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            if (committed_logits[(size_t) il]) {
                committed_logits[(size_t) il] = ggml_get_rows(ctx0, committed_logits[(size_t) il], inp_out_ids);
            }
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // 同源 l - S pre-MoE 提前检索与 P0 SSD-KV 预取（复用常驻小头 attn_norm + wq + attn_q_norm + RoPE，零新增参数）
        if (kv_ssd && ubatch.n_tokens == 1 && kv_ssd->commit_span() > 0) {
            const int kv_tgt = il + kv_ssd->commit_span();
            if (kv_tgt < n_layer && kv_ssd->has_layer(kv_tgt) && model.layers[kv_tgt].wq != nullptr) {
                const auto & KVL = model.layers[kv_tgt];
                ggml_tensor * q_la_in = build_norm(ffn_inp, KVL.attn_norm, NULL, LLM_NORM_RMS, il);
                ggml_tensor * Q_la = build_lora_mm(KVL.wq, q_la_in, KVL.wq_s);
                if (KVL.attn_q_norm) {
                    Q_la = build_norm(Q_la, KVL.attn_q_norm, NULL, LLM_NORM_RMS, il);
                }
                Q_la = ggml_reshape_3d(ctx0, Q_la, n_embd_head, n_head, n_tokens);
                Q_la = ggml_rope_ext(
                        ctx0, Q_la, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                if (inp_attn && inp_attn->self_k_rot) {
                    Q_la = llama_mul_mat_hadamard(ctx0, Q_la, *inp_attn->self_k_rot);
                }
                if (ggml_tensor * la_node = kv_ssd->build_lookahead_node(ctx0, Q_la, il, kv_tgt)) {
                    cb(la_node, "kv_ssd_commit_la", il);
                    ggml_build_forward_expand(gf, la_node);
                }
            }
        }

        // MoE branch
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * lookahead_next = nullptr;
        int lookahead_target = -1;
        if (commit_active && il + commit_s < n_layer && model.layers[il + commit_s].ffn_gate_inp != nullptr) {
            lookahead_target = il + commit_s;
            ggml_tensor * la_logits = build_lookahead_logits(cur, lookahead_target);
            cb(la_logits, "commit_router_logits", il);
            committed_logits[(size_t) lookahead_target] = la_logits;
            ggml_build_forward_expand(gf, la_logits);
            if (moe_slots && moe_slots->lookahead_prefetch_enabled() && ubatch.n_tokens == 1) {
                ggml_tensor * la_probs = ggml_soft_max(ctx0, la_logits);
                lookahead_next = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, la_probs, n_expert_used));
                cb(lookahead_next, "commit_topk", il);
                ggml_build_forward_expand(gf, lookahead_next);
            }
        } else if (moe_slots && moe_slots->lookahead_prefetch_enabled() && ubatch.n_tokens == 1 &&
                   il + 1 < n_layer && model.layers[il + 1].ffn_gate_inp != nullptr) {
            lookahead_target = il + 1;
            ggml_tensor * prefetch_logits = build_lookahead_logits(cur, lookahead_target);
            cb(prefetch_logits, "prefetch_router_logits", il);
            lookahead_next = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, prefetch_logits, moe_slots->lookahead_prefetch_depth()));
            cb(lookahead_next, "prefetch_topk", il);
            ggml_build_forward_expand(gf, lookahead_next);
        }
        if (moe_slots) {
            moe_slots->set_lookahead_pred(lookahead_next, lookahead_target);
        }

        const auto & L = model.layers[il];
        ggml_tensor * p_up   = moe_decode_phase && L.ffn_up_exps_dec      ? L.ffn_up_exps_dec      : L.ffn_up_exps;
        ggml_tensor * p_gate = moe_decode_phase && L.ffn_gate_exps_dec    ? L.ffn_gate_exps_dec    : L.ffn_gate_exps;
        ggml_tensor * p_down = moe_decode_phase && L.ffn_down_exps_dec    ? L.ffn_down_exps_dec    : L.ffn_down_exps;
        ggml_tensor * p_gu   = moe_decode_phase && L.ffn_gate_up_exps_dec ? L.ffn_gate_up_exps_dec : L.ffn_gate_up_exps;

        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                p_up,
                p_gate,
                p_down,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il,
                committed_logits[(size_t) il],
                p_gu);
        cb(cur, "ffn_moe_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
