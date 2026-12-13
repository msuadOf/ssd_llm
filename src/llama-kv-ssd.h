#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
struct llama_hparams;
struct llama_ubatch;
class llama_io_write_i;
class llama_io_read_i;

// 跨模块（MFlashKV SSD-KV 流与 MoE 专家流）共享物理 NVMe SSD 的 EDF 三级优先级仲裁器：
//   P0 (最高优先级): 16 KiB 耦合 KV 历史块按需/前瞻读取（截止期在当前/目标层 SparseAttn 前）
//   P1 (次高优先级): 256 KiB 切片式 MoE 专家块读取（截止期在目标层 Shared+WaveA 后，切片边界主动礼让并协处理 P0）
//   P2 (后台低优先级): 16 KiB 封口 KV 尾页顺序追加写（仅在 P0 空闲间隙或写缓冲高水位触发）
class llama_ssd_io_arbiter {
public:
    static llama_ssd_io_arbiter & instance();

    bool edf_enabled() const;
    size_t moe_slice_bytes() const;

    void on_p0_enqueue(uint32_t count = 1);
    void on_p0_complete(uint32_t count = 1);
    uint32_t p0_pending() const;

    void register_p0_helper(void * owner, std::function<bool()> helper_fn);
    void unregister_p0_helper(void * owner);

    // P1 MoE 读盘线程在每个 256 KiB 切片边界调用：若存在排队中的 P0 KV 读请求，
    // 立即代执行 P0 16 KiB 页读取直至排空（消除大专家块造成的 NVMe 队头阻塞），返回抢占次数。
    uint32_t yield_or_help_p0();

    void on_p1_slice();
    void on_p2_write();

    uint64_t hol_preempts() const;
    uint64_t p1_slices() const;
    uint64_t p2_writes() const;
    void reset_counters();

private:
    llama_ssd_io_arbiter();

    bool edf_on_ = true;
    size_t slice_bytes_ = 262144; // 默认 256 KiB (16 x 16 KiB)
    std::atomic<uint32_t> p0_pending_{0};
    std::atomic<uint64_t> hol_preempts_{0};
    std::atomic<uint64_t> p1_slices_{0};
    std::atomic<uint64_t> p2_writes_{0};

    mutable std::mutex helper_mtx_;
    void * helper_owner_ = nullptr;
    std::function<bool()> helper_fn_;
};

// MFlashKV 式直通 SSD 稀疏 KV 存储与跨层前瞻运行时：
//   1. 逻辑上下文 [0, virtual_kv_size) 与设备物理活跃窗口 [0, phys_kv_size) 解耦，常驻内存严格 O(1)；
//   2. KvPage16K 耦合 [K_block | V_block] 16 KiB 对齐页直通 kv_arena.bin（O_DIRECT / F_NOCACHE，0 VMA）；
//   3. 常驻 4:1 Softmax-Pooled（及消融用 AvgPool / RecencyOnly）INT8 低比特 KV 索引；
//   4. 跨层唯一全局精确 LRU 热页池（GlobalExactLruKvPool，支持 per_layer 消融对照）+ 设备槽位标签原位复用；
//   5. 同源 l - S pre-MoE 提前检索 P0 预取 + build_attn 内 QKV/RoPE 后延迟门控（Gate-KV）+ P2 封块顺序追加写。
class llama_kv_ssd_runtime {
public:
    static bool enabled_from_env();
    static uint32_t max_ubatch_from_env();

    llama_kv_ssd_runtime(
        const llama_model & model,
        const llama_hparams & hparams,
        uint32_t virtual_kv_size,
        uint32_t max_ubatch);
    ~llama_kv_ssd_runtime();

    uint32_t virtual_kv_size() const;
    uint32_t phys_kv_size() const;
    uint32_t block_tokens() const;
    int32_t  commit_span() const;
    bool     has_layer(int32_t il) const;

    void bind_layer(int32_t il, int32_t ikv, ggml_tensor * k, ggml_tensor * v);
    void finalize_setup();

    void clear();
    void on_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // 持久化前缀预热快照接口：已封口历史 KV 页直接保留在 SSD kv_arena.bin（0 内存冗余），
    // 会话快照仅序列化 O(1) 紧凑物理活跃窗口 + 4:1 INT8 常驻索引与水位元数据。
    void state_write(llama_io_write_i & io) const;
    bool state_read(llama_io_read_i & io);

    // 在每个 ubatch 进入建图/输入填充前调用：收割已满封口块入 4:1 索引与 P2 顺序写队列，滑动局部尾窗，
    // 并在 Prefill -> Decode 切换点执行尾部查询并集热启动（Dual Tail Seeding）。
    void prepare_ubatch(const llama_ubatch & ubatch);
    bool will_slide_on_ubatch(const llama_ubatch & ubatch) const;
    bool needs_sync_on_ubatch(const llama_ubatch & ubatch) const;

    int64_t map_logical_pos_to_phys(llama_pos pos) const;

    void fill_kq_mask_f16(ggml_fp16_t * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void fill_kq_mask_f32(float * dst, const llama_ubatch * ubatch, bool causal_attn) const;

    // 挂接在源层 src_il (= target_il - commit_span) 进入 MoE 前：使用已重投影并做完 RoPE 的前瞻查询 q_la
    // 扫描 target_il 的 4:1 Softmax-Pooled 常驻索引，拍板 Top-k_b 块并发起 P0 异步 SSD 预取。
    ggml_tensor * build_lookahead_node(
        ggml_context * ctx,
        ggml_tensor * q_la,
        int32_t src_il,
        int32_t target_il);

    // 挂接在目标层 il 完成 QKV + RoPE + cpy_k/cpy_v 后、build_attn_mha 之前：
    // 等待 P0 预取票据就绪（或首层/无前瞻模式现场检索），以原位标签差分方式将活跃块装入设备窗口。
    ggml_tensor * build_gate_node(
        ggml_context * ctx,
        ggml_tensor * q_cur,
        int32_t il);

private:
    static void map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * q_la,
        int ith,
        int nth,
        void * userdata);

    static void map_custom_gate(
        ggml_tensor * dst,
        const ggml_tensor * q_cur,
        int ith,
        int nth,
        void * userdata);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
