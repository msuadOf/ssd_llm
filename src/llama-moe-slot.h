#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>

struct llama_model;

class llama_moe_slot_runtime {
public:
    explicit llama_moe_slot_runtime(const llama_model & model);
    ~llama_moe_slot_runtime();

    bool uses_layer(int layer) const;
    bool lookahead_prefetch_enabled() const;
    int  lookahead_prefetch_depth() const;
    /// 承诺前瞻跨度 S（0 = 原生路由 B0/B1/B2；1..4 = 第 l-S 层承诺前瞻决策并旁路第 l 层原生路由）。
    int  commit_span() const;
    /// 每层 decode 窗口宽度（slot 数）。0 = 未启用按层窗口。
    int  decode_window() const;
    /// 窗口覆盖的最大批宽（行数）。必须与建图期 `moe_decode_phase` 使用同一判据。
    int  window_max_rows() const;

    static void map_custom_deferred(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
                                    int ith, int nth, void * userdata);

    // 0 = off (no lookahead prefetch). 1..16 = predicted experts per layer.
    void set_lookahead_prefetch_depth(int depth);
    // 注册在当前层同步点附带投递的前瞻专家张量；target_layer < 0 时默认投递给 layer + 1（B2），
    // Commit-S 模式下显式传入 il + S。
    void set_lookahead_pred(ggml_tensor * pred_ids, int target_layer = -1);

    /// 供无路由专家的前导稠密层（如 minicpm5_moe 前导层）向 target_layer 投递前瞻计划的轻量节点。
    ggml_tensor * build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer);

    /// Per-context state for trained expert predictor with _prev hidden bank.
    ggml_tensor * predictor_state(int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft);
    uint64_t & predictor_step();

    /// 传统 [n_expert_used, n_tokens] 槽位映射算子（不重排顺序）。
    ggml_tensor * build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer);

    /// 零回读同步置换槽位映射算子：输出连续双平面 I32 [n_expert_used, n_tokens, 2]，
    /// 平面 0 为重排后的 `permuted_slot_ids`（已就绪专家排前段 Wave-A，在途/缺失排尾段 Wave-B），
    /// 平面 1 为对应 `perm_idx`，供 GPU 侧 `ggml_get_rows(weights, perm_idx)` 同步重排门控权重。
    ggml_tensor * build_slot_and_perm_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer);

    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_out,
                 const ggml_tensor * lookahead_pred = nullptr, int lookahead_target = -1);

    void add_process_ns(int64_t ns);

    struct counters {
        int64_t process;    // 整个 process() 回调累计纳秒
        int64_t readids;    // 回读 expert_ids 纳秒
        int64_t install;    // 关键路径等待/安装纳秒（Wave-A 水位等待）
        int64_t writeids;   // 写回 slot_ids (+ perm_idx) 纳秒
        int64_t h2d;        // 独立显存后端 Pinned Host -> Device 上传累计纳秒
        int64_t miss;       // 真正触发读盘的专家次数
        int64_t bytes;      // 真正从磁盘读取的字节数
        int64_t unique;     // 各层请求专家并集大小之和
    };
    counters counters_snapshot() const;

    /// Wave-B 双水位门控（2*seq+2）：等待在 Wave-A GPU 计算期间并发传输的尾段专家全部就绪。
    void process_deferred(int layer);
    ggml_tensor * build_deferred_trigger(ggml_context * ctx, ggml_tensor * slot_ids,
                                         ggml_tensor * dep, int layer);
    int  matmul_split() const;

    void park_expert_memory();
    void ensure_unparked();
    void prewarm_experts();

private:
    static void map_custom_lookahead_only(
        ggml_tensor * dst,
        const ggml_tensor * pred,
        int ith,
        int nth,
        void * userdata);
    static void map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata);
    static void map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata);
    static void custom_slot_and_perm(
        ggml_tensor * dst,
        int ith,
        int nth,
        void * userdata);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
