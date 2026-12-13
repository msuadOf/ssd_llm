#include "llama-kv-ssd.h"

#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t kKvPageAlign = 16384; // 统一 16 KiB 物理页/O_DIRECT 对齐

static int64_t kv_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t kv_current_majflt() {
#ifdef _WIN32
    return 0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_majflt > 0) {
        return (uint64_t) ru.ru_majflt;
    }
    return 0;
#endif
}

static size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static void * aligned_alloc_16k(size_t nbytes) {
    const size_t sz = align_up_sz(std::max<size_t>(nbytes, kKvPageAlign), kKvPageAlign);
    void * ptr = nullptr;
#ifdef _WIN32
    ptr = _aligned_malloc(sz, kKvPageAlign);
#else
    if (posix_memalign(&ptr, kKvPageAlign, sz) != 0) {
        ptr = nullptr;
    }
#endif
    if (!ptr) {
        throw std::runtime_error("failed to allocate 16 KiB-aligned KV SSD buffer");
    }
    std::memset(ptr, 0, sz);
    return ptr;
}

static void aligned_free_16k(void * ptr) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

static void kv_ssd_log(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[kv-ssd] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[kv-ssd] %s\n", buf);
}

static ggml_backend_buffer_t resolve_buf(const ggml_tensor * t) {
    const ggml_tensor * cur = t;
    while (cur && !cur->buffer && cur->view_src) {
        cur = cur->view_src;
    }
    return cur ? cur->buffer : nullptr;
}

static uint8_t * resolve_uma_ptr(ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = resolve_buf(t);
    if (!buf) {
        return nullptr;
    }
    if (ggml_backend_buffer_is_host_addressable(buf) && t->data != nullptr) {
        return (uint8_t *) t->data;
    }
    return nullptr;
}

static int env_int(const char * name, int def_val, int min_v, int max_v) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return def_val;
    }
    const int v = std::atoi(s);
    return std::max(min_v, std::min(max_v, v));
}

static bool env_bool(const char * name, bool def_val) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return def_val;
    }
    return s[0] != '0' && std::strcmp(s, "false") != 0 && std::strcmp(s, "off") != 0;
}

enum class kv_index_mode : uint8_t {
    kSoftmaxPool = 0, // MFlashKV 4:1 查询探针加权 Softmax Pool + 子组 Max 打分（默认）
    kAvgPool     = 1, // 消融 A3：4:1 均匀均值池化
    kRecencyOnly = 2, // 消融 A3：仅保留 Sink + 最近滑窗，不检索远端历史块
};

enum class kv_pool_policy : uint8_t {
    kGlobalExactLru = 0, // 跨层单一全局精确 LRU 池（默认）
    kPerLayerStatic = 1, // 消融 A4：按层静态均分槽位池
};

enum class kv_write_mode : uint8_t {
    kCoalesced = 0, // 满 B_tok 封口后经 P2 异步顺序追加写（默认，16x 写聚合）
    kPerToken  = 1, // 消融 A6：每步解码同步写尾页（暴露 16x 写放大与读写干扰）
};

enum class pool_slot_state : uint8_t {
    kFree     = 0,
    kInFlight = 1,
    kReady    = 2,
};

} // namespace

// ============================================================================
// llama_ssd_io_arbiter 实现
// ============================================================================

llama_ssd_io_arbiter::llama_ssd_io_arbiter() {
    edf_on_ = env_bool("LLAMA_SSD_EDF_ENABLE", true);
    const int slice_kb = env_int("LLAMA_MOE_IO_SLICE_KB", 256, 0, 16384);
    if (slice_kb <= 0) {
        slice_bytes_ = 0;
    } else {
        slice_bytes_ = align_up_sz((size_t) slice_kb * 1024, kKvPageAlign);
    }
}

llama_ssd_io_arbiter & llama_ssd_io_arbiter::instance() {
    static llama_ssd_io_arbiter inst;
    return inst;
}

bool llama_ssd_io_arbiter::edf_enabled() const {
    return env_bool("LLAMA_SSD_EDF_ENABLE", edf_on_);
}

size_t llama_ssd_io_arbiter::moe_slice_bytes() const {
    const char * s = std::getenv("LLAMA_MOE_IO_SLICE_KB");
    if (s && *s) {
        const int kb = std::atoi(s);
        return kb <= 0 ? 0 : align_up_sz((size_t) kb * 1024, kKvPageAlign);
    }
    return slice_bytes_;
}

void llama_ssd_io_arbiter::on_p0_enqueue(uint32_t count) {
    if (count > 0) {
        p0_pending_.fetch_add(count, std::memory_order_acq_rel);
    }
}

void llama_ssd_io_arbiter::on_p0_complete(uint32_t count) {
    if (count > 0) {
        p0_pending_.fetch_sub(count, std::memory_order_acq_rel);
    }
}

uint32_t llama_ssd_io_arbiter::p0_pending() const {
    return p0_pending_.load(std::memory_order_acquire);
}

void llama_ssd_io_arbiter::register_p0_helper(void * owner, std::function<bool()> helper_fn) {
    std::lock_guard<std::mutex> lk(helper_mtx_);
    helper_owner_ = owner;
    helper_fn_    = std::move(helper_fn);
}

void llama_ssd_io_arbiter::unregister_p0_helper(void * owner) {
    std::lock_guard<std::mutex> lk(helper_mtx_);
    if (helper_owner_ == owner) {
        helper_owner_ = nullptr;
        helper_fn_    = nullptr;
    }
}

uint32_t llama_ssd_io_arbiter::yield_or_help_p0() {
    if (!edf_enabled() || p0_pending() == 0) {
        return 0;
    }
    std::function<bool()> fn;
    {
        std::lock_guard<std::mutex> lk(helper_mtx_);
        fn = helper_fn_;
    }
    uint32_t helped = 0;
    if (fn) {
        while (p0_pending() > 0 && helped < 8) {
            if (!fn()) {
                break;
            }
            helped++;
            hol_preempts_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (helped == 0 && p0_pending() > 0) {
        hol_preempts_.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::yield();
    }
    return helped;
}

void llama_ssd_io_arbiter::on_p1_slice() {
    p1_slices_.fetch_add(1, std::memory_order_relaxed);
}

void llama_ssd_io_arbiter::on_p2_write() {
    p2_writes_.fetch_add(1, std::memory_order_relaxed);
}

uint64_t llama_ssd_io_arbiter::hol_preempts() const {
    return hol_preempts_.load(std::memory_order_relaxed);
}

uint64_t llama_ssd_io_arbiter::p1_slices() const {
    return p1_slices_.load(std::memory_order_relaxed);
}

uint64_t llama_ssd_io_arbiter::p2_writes() const {
    return p2_writes_.load(std::memory_order_relaxed);
}

void llama_ssd_io_arbiter::reset_counters() {
    hol_preempts_.store(0, std::memory_order_relaxed);
    p1_slices_.store(0, std::memory_order_relaxed);
    p2_writes_.store(0, std::memory_order_relaxed);
}

// ============================================================================
// llama_kv_ssd_runtime::impl 实现
// ============================================================================

struct llama_kv_ssd_runtime::impl {
    struct node_userdata {
        llama_kv_ssd_runtime * runtime   = nullptr;
        int32_t                src_il    = -1;
        int32_t                target_il = -1;
    };

    struct p0_ticket {
        int32_t  pool_slot = -1;
        uint64_t gen       = 0;
        int32_t  block_id  = -1;
    };

    struct p0_read_req {
        int32_t   ikv       = -1;
        int32_t   block_id  = -1;
        int32_t   pool_slot = -1;
        uint64_t  gen       = 0;
        uint8_t * dst_ptr   = nullptr;
    };

    struct p2_write_req {
        int32_t              ikv      = -1;
        int32_t              block_id = -1;
        std::vector<uint8_t> payload; // S_page 对齐字节副本（同时充当刷盘前写缓冲转发源）
    };

    struct kv_layer_desc {
        int32_t       il            = -1;
        int32_t       ikv           = -1;
        ggml_tensor * k             = nullptr;
        ggml_tensor * v             = nullptr;
        uint8_t *     k_uma         = nullptr;
        uint8_t *     v_uma         = nullptr;
        ggml_type     type_k        = GGML_TYPE_F16;
        ggml_type     type_v        = GGML_TYPE_F16;
        uint32_t      n_head_q      = 0;
        uint32_t      n_head_kv     = 0;
        uint32_t      head_dim_k    = 0;
        uint32_t      n_embd_k_gqa  = 0;
        uint32_t      n_embd_v_gqa  = 0;
        size_t        row_k_bytes   = 0;
        size_t        row_v_bytes   = 0;
        size_t        block_k_bytes = 0;
        size_t        block_v_bytes = 0;

        // 4:1 Softmax-Pooled 常驻逐头低比特索引（默认全维保真，按 KV 头独立量化缩放）
        uint32_t              d_per_head     = 0;
        uint32_t              d_idx          = 0;
        std::vector<uint32_t> head_dim_offs; // [d_per_head] -> [0, head_dim_k) 头内维度偏移
        std::vector<float>    q_probe;       // [d_idx] EMA 在线查询探针
        std::vector<float>    k_bg_ema;      // [d_idx] EMA 背景 Key 质心（用于计算新颖度显著性）
        bool                  q_probe_inited = false;
        bool                  k_bg_inited    = false;
        int32_t               n_sealed_blocks = 0; // 已封口的历史块总数（相对 b >= sink_blocks 的逻辑块号存放在 block_id = sink_blocks + idx）
        std::vector<int8_t>   idx_codes;     // [n_sealed_hist * n_subgroups * d_idx]
        std::vector<float>    idx_scales;    // [n_sealed_hist * n_subgroups * n_head_kv]

        // 设备活跃窗口 Region 1 [sink_tok, sink_tok + topk_tok) 的原位块号标签表
        std::vector<int32_t>  dev_slot_to_block; // [topk_blocks], -1 = 空
        std::vector<uint64_t> dev_slot_age;      // [topk_blocks]
        std::vector<float>    dev_slot_salience; // [topk_blocks], Prefill 期零读盘原位高显著块维护
        uint64_t              dev_age_clock = 0;

        // Prefill 尾部查询选中的热块频次统计（用于 Dual Tail Warm-Up）
        std::unordered_map<int32_t, uint32_t> prefill_seed_freq;

        // 跨层 Commit-S 预取计划与票据（由 src_il 写入、target_il Gate-KV 消费）
        std::mutex             plan_mtx;
        bool                   has_committed_plan = false;
        std::vector<int32_t>   committed_blocks;
        std::vector<p0_ticket> committed_tickets;
    };

    const llama_model   & model;
    const llama_hparams & hparams;

    uint32_t virtual_kv_size = 0;
    uint32_t max_ubatch      = 512;
    uint32_t block_tokens    = 16; // B_tok (4 的整数倍)
    uint32_t n_subgroups     = 4;  // B_tok / 4
    uint32_t sink_blocks     = 4;  // 64 tokens
    uint32_t topk_blocks     = 64; // 1024 tokens
    uint32_t tail_blocks     = 8;  // 128 tokens
    uint32_t sink_tok        = 64;
    uint32_t topk_tok        = 1024;
    uint32_t tail_keep_tok   = 128;
    uint32_t tail_cap_tok    = 784;
    uint32_t tail_off_tok    = 1088;
    uint32_t phys_kv_size    = 2048;
    int32_t  commit_s        = 2;
    uint32_t index_dim_cap   = 2048;
    uint32_t prefill_seed_w  = 128;

    kv_index_mode  idx_mode   = kv_index_mode::kSoftmaxPool;
    kv_pool_policy pool_pol   = kv_pool_policy::kGlobalExactLru;
    kv_write_mode  write_mode = kv_write_mode::kCoalesced;

    std::vector<int32_t>       il_to_ikv;
    std::deque<kv_layer_desc>  kv_layers;
    std::vector<node_userdata> la_ud;
    std::vector<node_userdata> gate_ud;

    // 序列位置水位（单流/主序列）
    llama_pos tail_base_pos         = 64; // Region 2 起点对应的逻辑位置（恒为 block_tokens 整数倍且 >= sink_tok）
    llama_pos committed_pos_end     = 0;  // 上一批次已写入完成的逻辑位置上界 (max_pos + 1)
    llama_pos cur_ubatch_min        = 0;
    llama_pos cur_ubatch_max        = -1;
    uint32_t  cur_ubatch_ntok       = 0;
    bool      cur_ubatch_has_output = true;
    bool      in_decode_phase       = false;
    bool      seed_done         = false;
    uint64_t  decode_steps      = 0;
    uint64_t  majflt_decode_0   = 0;
    std::atomic<uint64_t> majflt_decode_delta{0};

    // SSD Arena 文件（kv_arena.bin）
    std::string arena_path;
    bool        keep_arena    = false;
    int         fd_buffered   = -1;
    int         fd_direct     = -1;
    bool        use_direct_fd = false;
    size_t      page_stride   = kKvPageAlign; // 每个 KvPage16K 在磁盘与全局池中的对齐步长

    // 跨层全局精确 LRU 热页池（GlobalExactLruKvPool）
    uint8_t *                    pool_raw       = nullptr;
    bool                         pool_mlocked   = false;
    int32_t                      n_pool_slots   = 0;
    mutable std::mutex           pool_mtx;
    std::condition_variable      pool_cv;
    uint64_t                     pool_clock     = 0;
    uint64_t                     pool_gen_seq   = 0;
    std::vector<uint64_t>        slot_key;      // (uint64_t(ikv) << 32) | uint32_t(block_id), UINT64_MAX = unmapped
    std::vector<pool_slot_state> slot_state;
    std::vector<uint64_t>        slot_gen;
    std::vector<uint64_t>        slot_lru_tick;
    std::vector<uint64_t>        slot_pin_step;
    std::unordered_map<uint64_t, int32_t> page_to_slot;
    std::unordered_map<uint64_t, bool>    page_on_ssd;

    // P0 高优先级 KV 读取线程池
    int                         n_p0_threads = 2;
    mutable std::mutex          p0_mtx;
    std::condition_variable     p0_cv;
    std::condition_variable     p0_idle_cv;
    std::deque<p0_read_req>     p0_queue;
    size_t                      p0_active = 0;
    bool                        p0_stop   = false;
    std::vector<std::thread>    p0_workers;

    // P2 低优先级顺序追加写回线程 + 写缓冲转发字典
    mutable std::mutex                            p2_mtx;
    std::condition_variable                       p2_cv;
    std::condition_variable                       p2_idle_cv;
    std::deque<p2_write_req>                      p2_queue;
    std::unordered_map<uint64_t, std::vector<uint8_t>> p2_inflight_map;
    bool                                          p2_active = false;
    bool                                          p2_stop   = false;
    size_t                                        p2_high_wat = 256;
    std::thread                                   p2_worker;

    // 探针统计计数器
    std::atomic<uint64_t> st_dev_reuse_hits{0};  // 已驻留设备窗口 Region 1 原位零拷贝命中
    std::atomic<uint64_t> st_pool_hits{0};       // 命中 GlobalExactLruKvPool 内存池
    std::atomic<uint64_t> st_inflight_joins{0};  // 命中跨层 P0 在途读取票据
    std::atomic<uint64_t> st_sync_misses{0};     // 目标层现场触发 P0 同步读
    std::atomic<uint64_t> st_p0_reads{0};        // P0 实际物理读盘页数
    std::atomic<uint64_t> st_p0_read_bytes{0};   // P0 实际物理读盘字节
    std::atomic<uint64_t> st_p2_writes{0};       // P2 实际物理写盘页数
    std::atomic<uint64_t> st_p2_write_bytes{0};  // P2 实际物理写盘字节
    std::atomic<int64_t>  st_pread_ns{0};
    std::atomic<int64_t>  st_pwrite_ns{0};
    std::atomic<int64_t>  st_gate_wait_ns{0};    // Gate-KV 暴露等待耗时
    std::atomic<int64_t>  st_index_scan_ns{0};   // 4:1 索引检索打分耗时
    std::atomic<uint64_t> st_gate_layers{0};
    std::atomic<uint64_t> st_seeded_blocks{0};
    std::atomic<uint64_t> st_max_block_written{0};

    static uint64_t make_page_key(int32_t ikv, int32_t block_id) {
        return ((uint64_t) (uint32_t) ikv << 32) | (uint64_t) (uint32_t) block_id;
    }

    impl(const llama_model & m, const llama_hparams & hp, uint32_t v_kv_size, uint32_t max_ub) :
        model(m), hparams(hp), virtual_kv_size(v_kv_size) {

        max_ubatch     = std::max<uint32_t>(1, std::min<uint32_t>(max_ub, max_ubatch_from_env()));
        block_tokens   = (uint32_t) env_int("LLAMA_KV_SSD_BLOCK_TOKENS", 16, 4, 256);
        block_tokens   = (block_tokens / 4) * 4; // 强制 4 的整数倍以支持 4:1 池化
        n_subgroups    = block_tokens / 4;
        sink_blocks    = (uint32_t) env_int("LLAMA_KV_SSD_SINK_BLOCKS", 4, 1, 64);
        topk_blocks    = (uint32_t) env_int("LLAMA_KV_SSD_TOPK_BLOCKS", 64, 4, 1024);
        tail_blocks    = (uint32_t) env_int("LLAMA_KV_SSD_TAIL_BLOCKS", 8, 2, 128);
        commit_s       = env_int("LLAMA_KV_SSD_COMMIT_SPAN", 2, 0, 4);
        index_dim_cap  = (uint32_t) env_int("LLAMA_KV_SSD_INDEX_DIM", 2048, 32, 8192);
        prefill_seed_w = (uint32_t) env_int("LLAMA_KV_SSD_PREFILL_SEED", 128, 0, 2048);
        n_p0_threads   = env_int("LLAMA_KV_SSD_IO_THREADS", 2, 1, 16);
        p2_high_wat    = (size_t) env_int("LLAMA_KV_SSD_WRITE_HIGH_WAT", 256, 16, 8192);
        keep_arena     = env_bool("LLAMA_KV_SSD_KEEP_ARENA", false);

        if (const char * im = std::getenv("LLAMA_KV_SSD_INDEX_MODE")) {
            if (std::strcmp(im, "avg_pool") == 0 || std::strcmp(im, "avg") == 0) {
                idx_mode = kv_index_mode::kAvgPool;
            } else if (std::strcmp(im, "recency_only") == 0 || std::strcmp(im, "recency") == 0) {
                idx_mode = kv_index_mode::kRecencyOnly;
            } else {
                idx_mode = kv_index_mode::kSoftmaxPool;
            }
        }
        if (const char * pp = std::getenv("LLAMA_KV_SSD_POOL_POLICY")) {
            if (std::strcmp(pp, "per_layer") == 0 || std::strcmp(pp, "static") == 0) {
                pool_pol = kv_pool_policy::kPerLayerStatic;
            }
        }
        if (const char * wm = std::getenv("LLAMA_KV_SSD_WRITE_MODE")) {
            if (std::strcmp(wm, "per_token") == 0 || std::strcmp(wm, "sync") == 0) {
                write_mode = kv_write_mode::kPerToken;
            }
        }

        sink_tok      = sink_blocks * block_tokens;
        topk_tok      = topk_blocks * block_tokens;
        tail_keep_tok = tail_blocks * block_tokens;
        tail_off_tok  = sink_tok + topk_tok;
        tail_cap_tok  = tail_keep_tok + max_ubatch + 2 * block_tokens;
        phys_kv_size  = GGML_PAD(tail_off_tok + tail_cap_tok, 256u);
        // 若逻辑上下文原本就很小，不必比 virtual_kv_size 更大（但保留至少 256 对齐）
        if (virtual_kv_size < phys_kv_size) {
            phys_kv_size = GGML_PAD(std::max<uint32_t>(virtual_kv_size, tail_off_tok + 2 * block_tokens), 256u);
        }

        tail_base_pos = (llama_pos) sink_tok;
        il_to_ikv.assign(hparams.n_layer, -1);
        la_ud.resize(hparams.n_layer);
        gate_ud.resize(hparams.n_layer);
    }

    ~impl() {
        llama_ssd_io_arbiter::instance().unregister_p0_helper(this);
        stop_workers();
        report_summary();
        close_arena();
        if (pool_raw) {
#ifndef _WIN32
            if (pool_mlocked) {
                munlock(pool_raw, (size_t) n_pool_slots * page_stride);
            }
#endif
            aligned_free_16k(pool_raw);
            pool_raw = nullptr;
        }
    }

    void bind_layer(int32_t il, int32_t ikv, ggml_tensor * k, ggml_tensor * v) {
        if (il < 0 || (uint32_t) il >= hparams.n_layer || !k || !v) {
            return;
        }
        if ((int32_t) kv_layers.size() <= ikv) {
            kv_layers.resize((size_t) ikv + 1);
        }
        il_to_ikv[(size_t) il] = ikv;

        auto & L = kv_layers[(size_t) ikv];
        L.il            = il;
        L.ikv           = ikv;
        L.k             = k;
        L.v             = v;
        L.k_uma         = resolve_uma_ptr(k);
        L.v_uma         = resolve_uma_ptr(v);
        L.type_k        = k->type;
        L.type_v        = v->type;
        L.n_head_q      = hparams.n_head(il);
        L.n_head_kv     = hparams.n_head_kv(il);
        L.head_dim_k    = hparams.n_embd_head_k(il);
        L.n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
        L.n_embd_v_gqa  = hparams.n_embd_v_gqa(il);
        L.row_k_bytes   = ggml_row_size(k->type, L.n_embd_k_gqa);
        L.row_v_bytes   = ggml_row_size(v->type, L.n_embd_v_gqa);
        L.block_k_bytes = (size_t) block_tokens * L.row_k_bytes;
        L.block_v_bytes = (size_t) block_tokens * L.row_v_bytes;

        // 逐 KV 头构建对称保相维度映射（默认全维保留 RoPE 旋转相位，每头独立量化）
        const uint32_t cap_per_head = std::max<uint32_t>(1, index_dim_cap / std::max<uint32_t>(1, L.n_head_kv));
        L.d_per_head = std::min<uint32_t>(L.head_dim_k, cap_per_head);
        L.d_idx      = L.n_head_kv * L.d_per_head;
        L.head_dim_offs.resize(L.d_per_head);
        for (uint32_t j = 0; j < L.d_per_head; ++j) {
            L.head_dim_offs[j] = (j * L.head_dim_k) / L.d_per_head;
        }
        L.q_probe.assign(L.d_idx, 0.0f);
        L.k_bg_ema.assign(L.d_idx, 0.0f);
        L.dev_slot_to_block.assign(topk_blocks, -1);
        L.dev_slot_age.assign(topk_blocks, 0);
        L.dev_slot_salience.assign(topk_blocks, -1.0f);
    }

    void finalize_setup(llama_kv_ssd_runtime * outer) {
        size_t max_raw_block = 0;
        for (auto & L : kv_layers) {
            L.k_uma = resolve_uma_ptr(L.k);
            L.v_uma = resolve_uma_ptr(L.v);
            max_raw_block = std::max(max_raw_block, L.block_k_bytes + L.block_v_bytes);
        }
        page_stride = align_up_sz(std::max<size_t>(max_raw_block, kKvPageAlign), kKvPageAlign);

        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            gate_ud[il] = { outer, (int32_t) il, (int32_t) il };
            const int32_t tgt = (int32_t) il + commit_s;
            la_ud[il]   = { outer, (int32_t) il, (tgt < (int32_t) hparams.n_layer) ? tgt : -1 };
        }

        // 初始化 GlobalExactLruKvPool（最小槽位数仅需容纳在途跨层窗口 commit_s+2 层，并满足分层消融下每层至少 2 槽）
        const int pool_mb = env_int("LLAMA_KV_SSD_POOL_MB", 256, 4, 32768);
        const size_t pool_bytes_req = (size_t) pool_mb * 1024ull * 1024ull;
        const int32_t min_pipeline_slots = (std::max<int32_t>(1, commit_s) + 2) * (int32_t) (topk_blocks + 2);
        const int32_t min_slots = std::max<int32_t>({ min_pipeline_slots, (int32_t) kv_layers.size() * 2, 32 });
        n_pool_slots = std::max<int32_t>(min_slots, (int32_t) (pool_bytes_req / page_stride));
        const size_t actual_pool_bytes = (size_t) n_pool_slots * page_stride;

        pool_raw = (uint8_t *) aligned_alloc_16k(actual_pool_bytes);
#ifndef _WIN32
        if (env_bool("LLAMA_MOE_MLOCK", true)) {
            if (mlock(pool_raw, actual_pool_bytes) == 0) {
                pool_mlocked = true;
            }
        }
#endif
        slot_key.assign((size_t) n_pool_slots, UINT64_MAX);
        slot_state.assign((size_t) n_pool_slots, pool_slot_state::kFree);
        slot_gen.assign((size_t) n_pool_slots, 0);
        slot_lru_tick.assign((size_t) n_pool_slots, 0);
        slot_pin_step.assign((size_t) n_pool_slots, 0);

        open_arena();
        start_workers();

        llama_ssd_io_arbiter::instance().register_p0_helper(this, [this]() {
            return execute_one_p0_from_helper();
        });

        const char * mode_str = idx_mode == kv_index_mode::kSoftmaxPool ? "4:1-softmax-pool"
                              : (idx_mode == kv_index_mode::kAvgPool ? "4:1-avg-pool" : "recency-only");
        kv_ssd_log("init virtual_ctx=%u phys_window=%u (%.1fx device-KV compression) kv_layers=%zu "
                   "block_tok=%u page_stride=%zuB (16K-aligned) sink=%u topk=%u tail=%u commit_span=%d "
                   "index=%s(d=%u) pool=%s(%d slots, %.1f MiB, mlock=%s) write=%s edf=%s(slice=%zuKiB) arena=%s",
                   virtual_kv_size, phys_kv_size,
                   (double) virtual_kv_size / (double) std::max<uint32_t>(1, phys_kv_size),
                   kv_layers.size(), block_tokens, page_stride,
                   sink_blocks, topk_blocks, tail_blocks, commit_s,
                   mode_str, kv_layers.empty() ? 0u : kv_layers[0].d_idx,
                   pool_pol == kv_pool_policy::kGlobalExactLru ? "global-lru" : "per-layer",
                   (int) n_pool_slots, (double) actual_pool_bytes / (1024.0 * 1024.0),
                   pool_mlocked ? "on" : "off",
                   write_mode == kv_write_mode::kCoalesced ? "p2-coalesced" : "per-token-sync",
                   llama_ssd_io_arbiter::instance().edf_enabled() ? "on" : "off",
                   llama_ssd_io_arbiter::instance().moe_slice_bytes() / 1024,
                   arena_path.c_str());
    }

    void open_arena() {
        const char * dir = std::getenv("LLAMA_KV_SSD_DIR");
        if (!dir || !*dir) {
            dir = std::getenv("TMPDIR");
        }
        if (!dir || !*dir) {
            dir = "/tmp";
        }
        std::string base_dir(dir);
        while (base_dir.size() > 1 && base_dir.back() == '/') {
            base_dir.pop_back();
        }
#ifdef _WIN32
        const int pid = _getpid();
#else
        const int pid = (int) getpid();
#endif
        static std::atomic<uint32_t> arena_seq{0};
        const uint32_t id = ++arena_seq;
        bool explicit_arena = false;
        if (const char * explicit_file = std::getenv("LLAMA_KV_SSD_FILE"); explicit_file && *explicit_file) {
            arena_path = explicit_file;
            explicit_arena = true;
        } else {
            arena_path = base_dir + "/ssd_llm_kv_" + std::to_string(pid) + "_" + std::to_string(id) + ".arena";
        }
        const bool trunc_arena = !explicit_arena || !keep_arena || env_bool("LLAMA_KV_SSD_TRUNCATE_ARENA", false);

#ifdef _WIN32
        fd_buffered = _open(arena_path.c_str(), _O_CREAT | (trunc_arena ? _O_TRUNC : 0) | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        fd_buffered = open(arena_path.c_str(), O_CREAT | (trunc_arena ? O_TRUNC : 0) | O_RDWR | O_CLOEXEC, 0600);
        if (fd_buffered >= 0) {
#ifdef F_NOCACHE
            if (env_bool("LLAMA_KV_SSD_DIRECT_IO", true)) {
                (void) fcntl(fd_buffered, F_NOCACHE, 1);
            }
#endif
#if defined(__linux__) && defined(O_DIRECT)
            if (env_bool("LLAMA_KV_SSD_DIRECT_IO", true)) {
                fd_direct = open(arena_path.c_str(), O_RDWR | O_CLOEXEC | O_DIRECT);
                if (fd_direct >= 0) {
                    use_direct_fd = true;
                }
            }
#endif
        }
#endif
        if (fd_buffered < 0) {
            throw std::runtime_error("failed to create KV SSD arena file '" + arena_path + "': " + std::strerror(errno));
        }
    }

    void close_arena() {
        if (fd_direct >= 0 && fd_direct != fd_buffered) {
#ifdef _WIN32
            _close(fd_direct);
#else
            close(fd_direct);
#endif
            fd_direct = -1;
        }
        if (fd_buffered >= 0) {
#ifdef _WIN32
            _close(fd_buffered);
#else
            close(fd_buffered);
#endif
            fd_buffered = -1;
        }
        if (!keep_arena && !arena_path.empty()) {
            std::remove(arena_path.c_str());
        }
    }

    void start_workers() {
        p0_stop = false;
        p2_stop = false;
        p0_workers.reserve((size_t) n_p0_threads);
        for (int i = 0; i < n_p0_threads; ++i) {
            p0_workers.emplace_back([this]() { p0_worker_loop(); });
        }
        p2_worker = std::thread([this]() { p2_worker_loop(); });
    }

    void stop_workers() {
        drain_p0();
        drain_p2();
        {
            std::lock_guard<std::mutex> lk(p0_mtx);
            p0_stop = true;
        }
        p0_cv.notify_all();
        for (auto & t : p0_workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        p0_workers.clear();

        {
            std::lock_guard<std::mutex> lk(p2_mtx);
            p2_stop = true;
        }
        p2_cv.notify_all();
        if (p2_worker.joinable()) {
            p2_worker.join();
        }
    }

    void drain_p0() {
        std::unique_lock<std::mutex> lk(p0_mtx);
        p0_idle_cv.wait(lk, [&] { return p0_queue.empty() && p0_active == 0; });
    }

    void drain_p2() {
        std::unique_lock<std::mutex> lk(p2_mtx);
        p2_idle_cv.wait(lk, [&] { return p2_queue.empty() && !p2_active; });
    }

    size_t arena_offset_of(int32_t ikv, int32_t block_id) const {
        const size_t n_lkv = std::max<size_t>(1, kv_layers.size());
        const size_t hist_idx = (size_t) std::max<int32_t>(0, block_id - (int32_t) sink_blocks);
        return (hist_idx * n_lkv + (size_t) ikv) * page_stride;
    }

    void raw_pwrite_page(int32_t ikv, int32_t block_id, const uint8_t * aligned_src) {
        const size_t off = arena_offset_of(ikv, block_id);
        const int active_fd = use_direct_fd ? fd_direct : fd_buffered;
        const int64_t t0 = kv_now_ns();
        size_t done = 0;
        while (done < page_stride) {
#ifdef _WIN32
            _lseeki64(active_fd, (int64_t) (off + done), SEEK_SET);
            const ssize_t r = _write(active_fd, aligned_src + done, (unsigned int) (page_stride - done));
#else
            ssize_t r = pwrite(active_fd, aligned_src + done, page_stride - done, (off_t) (off + done));
            if (r < 0 && use_direct_fd && (errno == EINVAL || errno == EOPNOTSUPP)) {
                r = pwrite(fd_buffered, aligned_src + done, page_stride - done, (off_t) (off + done));
            }
#endif
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                throw std::runtime_error("KV SSD pwrite failed: " + std::string(std::strerror(errno)));
            }
            done += (size_t) r;
        }
        const int64_t dt = kv_now_ns() - t0;
        st_pwrite_ns.fetch_add(dt, std::memory_order_relaxed);
        st_p2_writes.fetch_add(1, std::memory_order_relaxed);
        st_p2_write_bytes.fetch_add(page_stride, std::memory_order_relaxed);
        llama_ssd_io_arbiter::instance().on_p2_write();

        uint64_t prev_max = st_max_block_written.load(std::memory_order_relaxed);
        const uint64_t end_byte = off + page_stride;
        while (end_byte > prev_max &&
               !st_max_block_written.compare_exchange_weak(prev_max, end_byte, std::memory_order_relaxed)) {
        }
    }

    void raw_pread_page(int32_t ikv, int32_t block_id, uint8_t * aligned_dst) {
        const uint64_t pkey = make_page_key(ikv, block_id);
        // 优先检查 P2 尚未刷盘的写缓冲队列，保障 100% 写后读一致性
        {
            std::lock_guard<std::mutex> lk(p2_mtx);
            auto it = p2_inflight_map.find(pkey);
            if (it != p2_inflight_map.end() && it->second.size() >= page_stride) {
                std::memcpy(aligned_dst, it->second.data(), page_stride);
                return;
            }
        }

        const size_t off = arena_offset_of(ikv, block_id);
        const int active_fd = use_direct_fd ? fd_direct : fd_buffered;
        const int64_t t0 = kv_now_ns();
        size_t done = 0;
        while (done < page_stride) {
#ifdef _WIN32
            _lseeki64(active_fd, (int64_t) (off + done), SEEK_SET);
            const ssize_t r = _read(active_fd, aligned_dst + done, (unsigned int) (page_stride - done));
#else
            ssize_t r = pread(active_fd, aligned_dst + done, page_stride - done, (off_t) (off + done));
            if (r < 0 && use_direct_fd && (errno == EINVAL || errno == EOPNOTSUPP)) {
                r = pread(fd_buffered, aligned_dst + done, page_stride - done, (off_t) (off + done));
            }
#endif
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                throw std::runtime_error("KV SSD pread failed at offset " + std::to_string(off + done) +
                                         ": " + std::string(std::strerror(errno)));
            }
            done += (size_t) r;
        }
        const int64_t dt = kv_now_ns() - t0;
        st_pread_ns.fetch_add(dt, std::memory_order_relaxed);
        st_p0_reads.fetch_add(1, std::memory_order_relaxed);
        st_p0_read_bytes.fetch_add(page_stride, std::memory_order_relaxed);
    }

    void complete_p0_req(const p0_read_req & req) {
        bool ok = true;
        try {
            raw_pread_page(req.ikv, req.block_id, req.dst_ptr);
        } catch (const std::exception & e) {
            kv_ssd_log("P0 读取异常 ikv=%d block=%d: %s", (int) req.ikv, (int) req.block_id, e.what());
            ok = false;
        }
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            if (req.pool_slot >= 0 && req.pool_slot < n_pool_slots &&
                slot_gen[(size_t) req.pool_slot] == req.gen) {
                if (ok) {
                    slot_state[(size_t) req.pool_slot] = pool_slot_state::kReady;
                } else {
                    const uint64_t k = slot_key[(size_t) req.pool_slot];
                    slot_key[(size_t) req.pool_slot]   = UINT64_MAX;
                    slot_state[(size_t) req.pool_slot] = pool_slot_state::kFree;
                    auto it = page_to_slot.find(k);
                    if (it != page_to_slot.end() && it->second == req.pool_slot) {
                        page_to_slot.erase(it);
                    }
                }
            }
        }
        pool_cv.notify_all();
        llama_ssd_io_arbiter::instance().on_p0_complete(1);
    }

    bool execute_one_p0_from_helper() {
        p0_read_req req;
        {
            std::lock_guard<std::mutex> lk(p0_mtx);
            if (p0_queue.empty()) {
                return false;
            }
            req = p0_queue.front();
            p0_queue.pop_front();
            p0_active++;
        }
        complete_p0_req(req);
        {
            std::lock_guard<std::mutex> lk(p0_mtx);
            p0_active--;
            if (p0_queue.empty() && p0_active == 0) {
                p0_idle_cv.notify_all();
            }
        }
        return true;
    }

    void p0_worker_loop() {
        for (;;) {
            p0_read_req req;
            {
                std::unique_lock<std::mutex> lk(p0_mtx);
                p0_cv.wait(lk, [&] { return p0_stop || !p0_queue.empty(); });
                if (p0_stop && p0_queue.empty()) {
                    return;
                }
                req = p0_queue.front();
                p0_queue.pop_front();
                p0_active++;
            }
            complete_p0_req(req);
            {
                std::lock_guard<std::mutex> lk(p0_mtx);
                p0_active--;
                if (p0_queue.empty() && p0_active == 0) {
                    p0_idle_cv.notify_all();
                }
            }
        }
    }

    void p2_worker_loop() {
        void * aligned_bounce = aligned_alloc_16k(page_stride);
        for (;;) {
            p2_write_req req;
            {
                std::unique_lock<std::mutex> lk(p2_mtx);
                p2_cv.wait(lk, [&] { return p2_stop || !p2_queue.empty(); });
                if (p2_stop && p2_queue.empty()) {
                    break;
                }
                // EDF 空闲避让：若 P0 有紧急读请求且写队列未达高水位，短暂避让 50us 防止写盘阻塞读盘
                if (llama_ssd_io_arbiter::instance().edf_enabled() &&
                    llama_ssd_io_arbiter::instance().p0_pending() > 0 &&
                    p2_queue.size() < p2_high_wat && !p2_stop) {
                    lk.unlock();
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    continue;
                }
                req = std::move(p2_queue.front());
                p2_queue.pop_front();
                p2_active = true;
            }

            std::memcpy(aligned_bounce, req.payload.data(), page_stride);
            try {
                raw_pwrite_page(req.ikv, req.block_id, (const uint8_t *) aligned_bounce);
            } catch (const std::exception & e) {
                kv_ssd_log("P2 写入异常 ikv=%d block=%d: %s", (int) req.ikv, (int) req.block_id, e.what());
            }

            const uint64_t pkey = make_page_key(req.ikv, req.block_id);
            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                page_on_ssd[pkey] = true;
            }
            {
                std::lock_guard<std::mutex> lk(p2_mtx);
                p2_inflight_map.erase(pkey);
                p2_active = false;
                if (p2_queue.empty()) {
                    p2_idle_cv.notify_all();
                }
            }
        }
        aligned_free_16k(aligned_bounce);
    }

    uint8_t * pool_slot_ptr(int32_t slot) const {
        return pool_raw + (size_t) slot * page_stride;
    }

    void layer_slot_bounds(int32_t ikv, int32_t & lo, int32_t & hi) const {
        if (pool_pol == kv_pool_policy::kGlobalExactLru || kv_layers.size() <= 1) {
            lo = 0;
            hi = n_pool_slots;
            return;
        }
        const int32_t per = std::max<int32_t>(1, n_pool_slots / (int32_t) kv_layers.size());
        lo = ikv * per;
        hi = (ikv + 1 == (int32_t) kv_layers.size()) ? n_pool_slots : std::min<int32_t>(n_pool_slots, lo + per);
    }

    int32_t allocate_pool_slot_locked(std::unique_lock<std::mutex> & lk, int32_t ikv, uint64_t cur_pin_floor) {
        int32_t lo = 0, hi = n_pool_slots;
        layer_slot_bounds(ikv, lo, hi);

        for (int32_t s = lo; s < hi; ++s) {
            if (slot_state[(size_t) s] == pool_slot_state::kFree) {
                return s;
            }
        }

        auto pick_lru = [&](bool respect_pin) -> int32_t {
            int32_t  best = -1;
            uint64_t best_tick = UINT64_MAX;
            for (int32_t s = lo; s < hi; ++s) {
                if (slot_state[(size_t) s] != pool_slot_state::kReady) {
                    continue;
                }
                if (respect_pin && slot_pin_step[(size_t) s] >= cur_pin_floor) {
                    continue;
                }
                if (slot_lru_tick[(size_t) s] < best_tick) {
                    best_tick = slot_lru_tick[(size_t) s];
                    best      = s;
                }
            }
            return best;
        };

        int32_t victim = pick_lru(true);
        if (victim < 0) {
            victim = pick_lru(false);
        }
        if (victim < 0) {
            pool_cv.wait(lk, [&] {
                for (int32_t s = lo; s < hi; ++s) {
                    if (slot_state[(size_t) s] != pool_slot_state::kInFlight) {
                        return true;
                    }
                }
                return false;
            });
            for (int32_t s = lo; s < hi; ++s) {
                if (slot_state[(size_t) s] == pool_slot_state::kFree) {
                    return s;
                }
            }
            victim = pick_lru(false);
        }

        if (victim >= 0 && slot_key[(size_t) victim] != UINT64_MAX) {
            page_to_slot.erase(slot_key[(size_t) victim]);
            slot_key[(size_t) victim] = UINT64_MAX;
        }
        return victim;
    }

    // 读取设备张量连续行区间 [cell_start, cell_start + n_cells)
    static void read_device_rows(const ggml_tensor * t, const uint8_t * uma, size_t row_bytes,
                                 uint32_t cell_start, uint32_t n_cells, uint8_t * dst) {
        const size_t off = (size_t) cell_start * row_bytes;
        const size_t len = (size_t) n_cells * row_bytes;
        if (len == 0) {
            return;
        }
        if (uma) {
            std::memcpy(dst, uma + off, len);
        } else {
            ggml_backend_tensor_get(t, dst, off, len);
        }
    }

    static void write_device_rows(ggml_tensor * t, uint8_t * uma, size_t row_bytes,
                                  uint32_t cell_start, uint32_t n_cells, const uint8_t * src) {
        const size_t off = (size_t) cell_start * row_bytes;
        const size_t len = (size_t) n_cells * row_bytes;
        if (len == 0) {
            return;
        }
        if (uma) {
            std::memcpy(uma + off, src, len);
        } else {
            ggml_backend_tensor_set(t, src, off, len);
        }
    }

    static void dequant_row_to_f32(ggml_type type, const uint8_t * raw_row, float * dst, uint32_t n_elem) {
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, raw_row, (size_t) n_elem * sizeof(float));
            return;
        }
        const auto * tr = ggml_get_type_traits(type);
        if (tr && tr->to_float) {
            tr->to_float(raw_row, dst, (int64_t) n_elem);
            return;
        }
        std::fill(dst, dst + n_elem, 0.0f);
    }

    // 从 Q 张量 [head_dim, n_head_q, n_tokens] 提取尾部查询窗口（Decode 为单 Token；Prefill 覆盖末尾最多 24 个问题 Token）
    // 输出: out_q_heads = [n_q_win, n_head_q, d_per_head], out_probe = 最后 Token 的 GQA 对齐 d_idx 向量
    void extract_query_idx(const kv_layer_desc & L, const ggml_tensor * q_tensor,
                           std::vector<float> & out_q_heads, uint32_t & out_nq,
                           std::vector<float> & out_probe) const {
        out_nq = 0;
        out_q_heads.clear();
        out_probe.assign(L.d_idx, 0.0f);
        if (!q_tensor || L.n_head_q == 0 || L.n_head_kv == 0 || L.head_dim_k == 0 || L.d_per_head == 0) {
            return;
        }
        const int64_t hd   = q_tensor->ne[0];
        const int64_t nhq  = q_tensor->ne[1];
        const int64_t ntok = q_tensor->ne[2];
        if (hd != (int64_t) L.head_dim_k || nhq != (int64_t) L.n_head_q || ntok <= 0) {
            return;
        }

        const int64_t q_win = in_decode_phase ? 1 : std::min<int64_t>(ntok, 8);
        const int64_t t_beg = ntok - q_win;
        const size_t  tok_elems = (size_t) (hd * nhq);
        out_nq = (uint32_t) q_win;
        out_q_heads.resize((size_t) q_win * L.n_head_q * L.d_per_head);

        thread_local std::vector<float> q_raw;
        q_raw.resize(tok_elems);
        thread_local std::vector<uint8_t> tmp_bytes;

        const bool is_host = q_tensor->data && (!q_tensor->buffer || ggml_backend_buffer_is_host(q_tensor->buffer));
        for (int64_t ti = 0; ti < q_win; ++ti) {
            const size_t tok_byte_off = (size_t) (t_beg + ti) * q_tensor->nb[2];
            if (q_tensor->type == GGML_TYPE_F32) {
                if (is_host) {
                    std::memcpy(q_raw.data(), (const uint8_t *) q_tensor->data + tok_byte_off,
                                tok_elems * sizeof(float));
                } else {
                    ggml_backend_tensor_get(q_tensor, q_raw.data(), tok_byte_off, tok_elems * sizeof(float));
                }
            } else {
                const size_t bsz = tok_elems * ggml_type_size(q_tensor->type);
                tmp_bytes.resize(bsz);
                if (is_host) {
                    std::memcpy(tmp_bytes.data(), (const uint8_t *) q_tensor->data + tok_byte_off, bsz);
                } else {
                    ggml_backend_tensor_get(q_tensor, tmp_bytes.data(), tok_byte_off, bsz);
                }
                dequant_row_to_f32(q_tensor->type, tmp_bytes.data(), q_raw.data(), (uint32_t) tok_elems);
            }

            float * dst_qt = out_q_heads.data() + (size_t) ti * L.n_head_q * L.d_per_head;
            for (uint32_t hq = 0; hq < L.n_head_q; ++hq) {
                const float * src_h = q_raw.data() + (size_t) hq * L.head_dim_k;
                float *       dst_h = dst_qt + (size_t) hq * L.d_per_head;
                if (L.d_per_head == L.head_dim_k) {
                    std::memcpy(dst_h, src_h, (size_t) L.d_per_head * sizeof(float));
                } else {
                    for (uint32_t j = 0; j < L.d_per_head; ++j) {
                        dst_h[j] = src_h[L.head_dim_offs[j]];
                    }
                }
            }

            // 用最后一个 Token 构建 GQA 对齐在线探针向量
            if (ti + 1 == q_win) {
                const uint32_t n_gqa   = std::max<uint32_t>(1, L.n_head_q / L.n_head_kv);
                const float    inv_gqa = 1.0f / (float) n_gqa;
                for (uint32_t hkv = 0; hkv < L.n_head_kv; ++hkv) {
                    float * dst_p = out_probe.data() + (size_t) hkv * L.d_per_head;
                    for (uint32_t r = 0; r < n_gqa; ++r) {
                        const uint32_t hq = hkv * n_gqa + r;
                        if (hq < L.n_head_q) {
                            const float * src_hq = dst_qt + (size_t) hq * L.d_per_head;
                            for (uint32_t j = 0; j < L.d_per_head; ++j) {
                                dst_p[j] += src_hq[j] * inv_gqa;
                            }
                        }
                    }
                }
            }
        }
    }

    void update_ema_probe(kv_layer_desc & L, const std::vector<float> & q_vec) {
        if (q_vec.size() != L.d_idx) {
            return;
        }
        if (!L.q_probe_inited) {
            L.q_probe = q_vec;
            L.q_probe_inited = true;
            return;
        }
        for (uint32_t d = 0; d < L.d_idx; ++d) {
            L.q_probe[d] = 0.95f * L.q_probe[d] + 0.05f * q_vec[d];
        }
    }

    // 对新封口块的 B_tok 行 Key 执行逐头 4:1 Softmax-Pool（或 AvgPool）并追加至常驻 INT8 索引，返回块峰值显著性
    float append_block_to_index(kv_layer_desc & L, int32_t block_id, const uint8_t * k_block_raw) {
        const int32_t hist_idx = block_id - (int32_t) sink_blocks;
        if (hist_idx < 0 || L.n_head_kv == 0 || L.d_per_head == 0) {
            return 0.0f;
        }
        if (hist_idx >= L.n_sealed_blocks) {
            L.n_sealed_blocks = hist_idx + 1;
            L.idx_codes.resize((size_t) L.n_sealed_blocks * n_subgroups * L.d_idx, 0);
            L.idx_scales.resize((size_t) L.n_sealed_blocks * n_subgroups * L.n_head_kv, 0.0f);
        }

        thread_local std::vector<float> full_row;
        full_row.resize(L.n_embd_k_gqa);

        const uint32_t H  = L.n_head_kv;
        const uint32_t Dh = L.d_per_head;
        thread_local std::vector<float> sub_k;
        sub_k.resize(4 * (size_t) L.d_idx);
        const float inv_sqrt_dh = 1.0f / std::sqrt((float) std::max<uint32_t>(1, Dh));
        float max_blk_salience  = (idx_mode == kv_index_mode::kSoftmaxPool) ? 0.0f : (float) hist_idx;

        for (uint32_t g = 0; g < n_subgroups; ++g) {
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t tok_in_blk = g * 4 + j;
                const uint8_t * rptr = k_block_raw + (size_t) tok_in_blk * L.row_k_bytes;
                dequant_row_to_f32(L.type_k, rptr, full_row.data(), L.n_embd_k_gqa);
                float * dst_tok = sub_k.data() + j * (size_t) L.d_idx;
                for (uint32_t h = 0; h < H; ++h) {
                    const float * src_h = full_row.data() + (size_t) h * L.head_dim_k;
                    float *       dst_h = dst_tok + (size_t) h * Dh;
                    if (Dh == L.head_dim_k) {
                        std::memcpy(dst_h, src_h, (size_t) Dh * sizeof(float));
                    } else {
                        for (uint32_t d = 0; d < Dh; ++d) {
                            dst_h[d] = src_h[L.head_dim_offs[d]];
                        }
                    }
                }
                if (!L.k_bg_inited) {
                    L.k_bg_ema.assign(dst_tok, dst_tok + L.d_idx);
                    L.k_bg_inited = true;
                }
            }

            const size_t sg_slot   = (size_t) hist_idx * n_subgroups + g;
            int8_t *     sg_codes  = L.idx_codes.data() + sg_slot * L.d_idx;
            float *      sg_scales = L.idx_scales.data() + sg_slot * H;

            for (uint32_t h = 0; h < H; ++h) {
                float weights[4] = { 0.25f, 0.25f, 0.25f, 0.25f };
                if (idx_mode == kv_index_mode::kSoftmaxPool) {
                    // 逐头尖锐新颖度+探针加权 Softmax（tau=0.12），保护稀有实体/数字密码不被相邻 3 个背景 Token 的反相 RoPE 抵消
                    float logits[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    const float * bg_h = L.k_bg_ema.data() + (size_t) h * Dh;
                    const float * qp_h = L.q_probe.data() + (size_t) h * Dh;
                    for (int j = 0; j < 4; ++j) {
                        const float * kh = sub_k.data() + (size_t) j * L.d_idx + (size_t) h * Dh;
                        float nov_sq = 0.0f;
                        float dot_q  = 0.0f;
                        for (uint32_t d = 0; d < Dh; ++d) {
                            const float diff = kh[d] - bg_h[d];
                            nov_sq += diff * diff;
                            if (L.q_probe_inited) {
                                dot_q += qp_h[d] * kh[d];
                            }
                        }
                        const float nov = std::sqrt(nov_sq) * inv_sqrt_dh;
                        max_blk_salience = std::max(max_blk_salience, nov);
                        const float prb = L.q_probe_inited ? (dot_q * inv_sqrt_dh) : 0.0f;
                        logits[j] = (nov + 0.20f * prb) / 0.12f;
                    }
                    const float m = std::max(std::max(logits[0], logits[1]), std::max(logits[2], logits[3]));
                    float s = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        weights[j] = std::exp(logits[j] - m);
                        s += weights[j];
                    }
                    const float inv_s = s > 0.0f ? (1.0f / s) : 0.25f;
                    for (int j = 0; j < 4; ++j) {
                        weights[j] *= inv_s;
                    }
                }

                float pooled_h[256];
                std::vector<float> pooled_dyn;
                float * ph = (Dh <= 256) ? pooled_h : (pooled_dyn.resize(Dh), pooled_dyn.data());
                const float * k0 = sub_k.data() + (size_t) h * Dh;
                const float * k1 = k0 + L.d_idx;
                const float * k2 = k1 + L.d_idx;
                const float * k3 = k2 + L.d_idx;
                float max_abs = 0.0f;
                for (uint32_t d = 0; d < Dh; ++d) {
                    const float v = weights[0] * k0[d] + weights[1] * k1[d] +
                                    weights[2] * k2[d] + weights[3] * k3[d];
                    ph[d]   = v;
                    max_abs = std::max(max_abs, std::fabs(v));
                }
                const float scale     = max_abs > 1e-8f ? (max_abs / 127.0f) : 0.0f;
                const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
                sg_scales[h] = scale;
                int8_t * dst_ch = sg_codes + (size_t) h * Dh;
                for (uint32_t d = 0; d < Dh; ++d) {
                    const int qv = (int) std::lrintf(ph[d] * inv_scale);
                    dst_ch[d] = (int8_t) std::max(-127, std::min(127, qv));
                }
            }

            // 更新背景 Key 质心 EMA
            for (int j = 0; j < 4; ++j) {
                const float * kt = sub_k.data() + (size_t) j * L.d_idx;
                for (uint32_t d = 0; d < L.d_idx; ++d) {
                    L.k_bg_ema[d] = 0.985f * L.k_bg_ema[d] + 0.015f * kt[d];
                }
            }
        }
        return max_blk_salience;
    }

    // 扫描第 ikv 层常驻逐头 4:1 索引，采用稀疏检索头 Top-2 Head 聚合选出得分最高的 Top-k_b 历史块
    void select_topk_blocks(const kv_layer_desc & L, const std::vector<float> & q_heads, uint32_t n_q,
                            std::vector<int32_t> & out_blocks) {
        const int64_t t0 = kv_now_ns();
        out_blocks.clear();
        const int32_t n_avail = L.n_sealed_blocks;
        if (n_avail <= 0) {
            return;
        }
        const int32_t k_take = std::min<int32_t>(n_avail, (int32_t) topk_blocks);
        out_blocks.reserve((size_t) k_take);

        if (n_avail <= (int32_t) topk_blocks) {
            for (int32_t i = 0; i < n_avail; ++i) {
                out_blocks.push_back((int32_t) sink_blocks + i);
            }
            if (in_decode_phase) {
                st_index_scan_ns.fetch_add(kv_now_ns() - t0, std::memory_order_relaxed);
            }
            return;
        }

        if (idx_mode == kv_index_mode::kRecencyOnly || n_q == 0 || L.n_head_kv == 0 || L.d_per_head == 0) {
            for (int32_t i = n_avail - k_take; i < n_avail; ++i) {
                out_blocks.push_back((int32_t) sink_blocks + i);
            }
            if (in_decode_phase) {
                st_index_scan_ns.fetch_add(kv_now_ns() - t0, std::memory_order_relaxed);
            }
            return;
        }

        thread_local std::vector<std::pair<float, int32_t>> scored;
        scored.resize((size_t) n_avail);
        const uint32_t H     = L.n_head_kv;
        const uint32_t Dh    = L.d_per_head;
        const uint32_t n_gqa = std::max<uint32_t>(1, L.n_head_q / H);

        // 逐查询头一次性预量化为对称 INT8，循环内使用 ARM NEON SIMD 16 路并行整数量化点积
        const size_t total_qh = (size_t) n_q * L.n_head_q;
        thread_local std::vector<int8_t> q_i8;
        thread_local std::vector<float>  q_sc;
        q_i8.resize(total_qh * Dh);
        q_sc.resize(total_qh);
        for (size_t qh = 0; qh < total_qh; ++qh) {
            const float * src_q = q_heads.data() + qh * Dh;
            int8_t *      dst_q = q_i8.data()    + qh * Dh;
            float max_abs = 0.0f;
            for (uint32_t d = 0; d < Dh; ++d) {
                max_abs = std::max(max_abs, std::fabs(src_q[d]));
            }
            const float sc  = max_abs > 1e-8f ? (max_abs / 127.0f) : 0.0f;
            const float isc = sc > 0.0f ? (1.0f / sc) : 0.0f;
            q_sc[qh] = sc;
            for (uint32_t d = 0; d < Dh; ++d) {
                const int v = (int) std::lrintf(src_q[d] * isc);
                dst_q[d] = (int8_t) std::max(-127, std::min(127, v));
            }
        }

        thread_local std::vector<float> head_best;
        head_best.resize(H);

        for (int32_t i = 0; i < n_avail; ++i) {
            std::fill(head_best.begin(), head_best.end(), -std::numeric_limits<float>::infinity());
            const size_t base_sg = (size_t) i * n_subgroups;

            for (uint32_t g = 0; g < n_subgroups; ++g) {
                const size_t   sg_idx    = base_sg + g;
                const float *  sg_scales = L.idx_scales.data() + sg_idx * H;
                const int8_t * sg_codes  = L.idx_codes.data() + sg_idx * L.d_idx;

                for (uint32_t h = 0; h < H; ++h) {
                    const float sc = sg_scales[h];
                    if (sc == 0.0f) {
                        head_best[h] = std::max(head_best[h], 0.0f);
                        continue;
                    }
                    const int8_t * cp = sg_codes + (size_t) h * Dh;
                    float h_max = head_best[h];
                    for (uint32_t qt = 0; qt < n_q; ++qt) {
                        const size_t qt_qh_off = (size_t) qt * L.n_head_q;
                        for (uint32_t r = 0; r < n_gqa; ++r) {
                            const uint32_t hq = h * n_gqa + r;
                            if (hq >= L.n_head_q) {
                                break;
                            }
                            const size_t   qh_idx = qt_qh_off + hq;
                            const float    q_scale = q_sc[qh_idx];
                            if (q_scale == 0.0f) {
                                h_max = std::max(h_max, 0.0f);
                                continue;
                            }
                            const int8_t * qp_i8 = q_i8.data() + qh_idx * Dh;
                            int32_t isum = 0;
                            uint32_t d = 0;
#if defined(__ARM_NEON)
                            int32x4_t acc_v = vdupq_n_s32(0);
                            for (; d + 15 < Dh; d += 16) {
                                const int8x16_t qv = vld1q_s8(qp_i8 + d);
                                const int8x16_t kv = vld1q_s8(cp + d);
                                int16x8_t prod = vmull_s8(vget_low_s8(qv), vget_low_s8(kv));
                                prod = vmlal_s8(prod, vget_high_s8(qv), vget_high_s8(kv));
                                acc_v = vpadalq_s16(acc_v, prod);
                            }
                            isum = vaddvq_s32(acc_v);
#endif
                            for (; d < Dh; ++d) {
                                isum += (int32_t) qp_i8[d] * (int32_t) cp[d];
                            }
                            h_max = std::max(h_max, (float) isum * (q_scale * sc));
                        }
                    }
                    head_best[h] = h_max;
                }
            }

            // 取 Top-2 检索头峰值之和 + 0.15 * 全头均值，突出稀疏 Induction/Needle 检索头信号
            float top1 = -std::numeric_limits<float>::infinity();
            float top2 = -std::numeric_limits<float>::infinity();
            float h_sum = 0.0f;
            for (uint32_t h = 0; h < H; ++h) {
                const float v = head_best[h];
                h_sum += v;
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            const float blk_score = (H >= 2 ? (0.6f * top1 + 0.4f * top2) : top1) + 0.15f * (h_sum / (float) H);
            scored[(size_t) i] = { blk_score, (int32_t) sink_blocks + i };
        }

        std::nth_element(scored.begin(), scored.begin() + k_take, scored.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        for (int32_t i = 0; i < k_take; ++i) {
            out_blocks.push_back(scored[(size_t) i].second);
        }
        std::sort(out_blocks.begin(), out_blocks.end());
        if (in_decode_phase) {
            st_index_scan_ns.fetch_add(kv_now_ns() - t0, std::memory_order_relaxed);
        }
    }

    void enqueue_p0_batch(std::vector<p0_read_req> & misses, bool is_lookahead) {
        if (misses.empty()) {
            return;
        }
        llama_ssd_io_arbiter::instance().on_p0_enqueue((uint32_t) misses.size());
        {
            std::lock_guard<std::mutex> lk(p0_mtx);
            for (const auto & req : misses) {
                if (!is_lookahead) {
                    p0_queue.push_front(req);
                } else {
                    p0_queue.push_back(req);
                }
            }
        }
        if (misses.size() == 1) {
            p0_cv.notify_one();
        } else {
            p0_cv.notify_all();
        }
        misses.clear();
    }

    // 为选定块集在全局精确 LRU 池中锁定/预订槽位，并对缺失块提交 P0 异步读盘（带小分区即时冲刷防死锁）
    void dispatch_p0_for_blocks(int32_t ikv, const std::vector<int32_t> & blocks,
                                bool is_lookahead, std::vector<p0_ticket> & out_tickets) {
        out_tickets.clear();
        if (blocks.empty()) {
            return;
        }
        out_tickets.reserve(blocks.size());

        const auto & L = kv_layers[(size_t) ikv];
        const size_t active_dev_cap = std::min<size_t>(L.dev_slot_to_block.size(), blocks.size());
        std::unordered_map<int32_t, int32_t> in_dev;
        in_dev.reserve(active_dev_cap);
        for (size_t s = 0; s < active_dev_cap; ++s) {
            if (L.dev_slot_to_block[s] >= 0) {
                in_dev[L.dev_slot_to_block[s]] = (int32_t) s;
            }
        }

        std::vector<p0_read_req> misses_to_enqueue;
        const uint64_t pin_floor = (decode_steps + 1) + (is_lookahead ? 1 : 0);

        {
            std::unique_lock<std::mutex> lk(pool_mtx);
            for (int32_t b : blocks) {
                if (in_dev.find(b) != in_dev.end()) {
                    out_tickets.push_back({ -1, 0, b });
                    continue;
                }
                const uint64_t pkey = make_page_key(ikv, b);
                auto it = page_to_slot.find(pkey);
                if (it != page_to_slot.end()) {
                    const int32_t s = it->second;
                    slot_lru_tick[(size_t) s] = ++pool_clock;
                    slot_pin_step[(size_t) s] = std::max(slot_pin_step[(size_t) s], pin_floor);
                    out_tickets.push_back({ s, slot_gen[(size_t) s], b });
                    continue;
                }

                // 分配新槽位前立即派发本批已预订的 P0 读请求，彻底杜绝池满时持锁等待未入队请求的自锁
                if (!misses_to_enqueue.empty()) {
                    lk.unlock();
                    enqueue_p0_batch(misses_to_enqueue, is_lookahead);
                    lk.lock();
                }

                const int32_t s = allocate_pool_slot_locked(lk, ikv, pin_floor);
                if (s < 0) {
                    throw std::runtime_error("GlobalExactLruKvPool exhausted with no evictable slot");
                }
                const uint64_t gen = ++pool_gen_seq;
                slot_key[(size_t) s]      = pkey;
                slot_state[(size_t) s]    = pool_slot_state::kInFlight;
                slot_gen[(size_t) s]      = gen;
                slot_lru_tick[(size_t) s] = ++pool_clock;
                slot_pin_step[(size_t) s] = pin_floor;
                page_to_slot[pkey]        = s;

                out_tickets.push_back({ s, gen, b });
                misses_to_enqueue.push_back({ ikv, b, s, gen, pool_slot_ptr(s) });
            }
        }

        enqueue_p0_batch(misses_to_enqueue, is_lookahead);
    }

    // 收割 Region 2 中已满封口的块，更新 4:1 索引、填入全局池、推送 P2 异步顺序写并滑动 Region 2
    void harvest_and_slide_tail(llama_pos new_tail_base) {
        if (new_tail_base <= tail_base_pos) {
            return;
        }
        const int32_t b_start = (int32_t) (tail_base_pos / (llama_pos) block_tokens);
        const int32_t b_end   = (int32_t) (new_tail_base / (llama_pos) block_tokens);
        const int32_t n_new_blocks = b_end - b_start;
        if (n_new_blocks <= 0) {
            return;
        }

        const uint32_t seal_tok_count = (uint32_t) (new_tail_base - tail_base_pos);
        const uint32_t kept_tok_count = committed_pos_end > new_tail_base
            ? (uint32_t) (committed_pos_end - new_tail_base) : 0;
        const uint32_t total_read_tok = seal_tok_count + kept_tok_count;

        const bool force_cold = env_bool("LLAMA_KV_SSD_FORCE_COLD", false);

        for (size_t ikv = 0; ikv < kv_layers.size(); ++ikv) {
            auto & L = kv_layers[ikv];
            std::vector<uint8_t> k_buf((size_t) total_read_tok * L.row_k_bytes);
            std::vector<uint8_t> v_buf((size_t) total_read_tok * L.row_v_bytes);

            read_device_rows(L.k, L.k_uma, L.row_k_bytes, tail_off_tok, total_read_tok, k_buf.data());
            read_device_rows(L.v, L.v_uma, L.row_v_bytes, tail_off_tok, total_read_tok, v_buf.data());

            for (int32_t bi = 0; bi < n_new_blocks; ++bi) {
                const int32_t blk_id = b_start + bi;
                const uint8_t * k_blk = k_buf.data() + (size_t) bi * L.block_k_bytes;
                const uint8_t * v_blk = v_buf.data() + (size_t) bi * L.block_v_bytes;

                // 1. 提取 4:1 Softmax-Pool 低比特描述符进常驻索引，并在 Prefill 期原位维护 Region 1 高显著块（零读盘）
                const float blk_salience = append_block_to_index(L, blk_id, k_blk);
                if (!in_decode_phase && topk_blocks > 0) {
                    const int32_t hist_idx = blk_id - (int32_t) sink_blocks;
                    if (hist_idx >= 0 && (uint32_t) hist_idx < topk_blocks) {
                        const uint32_t dst_cell = sink_tok + (uint32_t) hist_idx * block_tokens;
                        write_device_rows(L.k, L.k_uma, L.row_k_bytes, dst_cell, block_tokens, k_blk);
                        write_device_rows(L.v, L.v_uma, L.row_v_bytes, dst_cell, block_tokens, v_blk);
                        L.dev_slot_to_block[(size_t) hist_idx] = blk_id;
                        L.dev_slot_salience[(size_t) hist_idx] = blk_salience;
                        L.dev_slot_age[(size_t) hist_idx]      = ++L.dev_age_clock;
                    } else if (hist_idx >= (int32_t) topk_blocks) {
                        size_t min_ds  = 0;
                        float  min_sal = L.dev_slot_salience[0];
                        for (size_t ds = 1; ds < (size_t) topk_blocks; ++ds) {
                            if (L.dev_slot_salience[ds] < min_sal) {
                                min_sal = L.dev_slot_salience[ds];
                                min_ds  = ds;
                            }
                        }
                        if (blk_salience >= min_sal) {
                            const uint32_t dst_cell = sink_tok + (uint32_t) min_ds * block_tokens;
                            write_device_rows(L.k, L.k_uma, L.row_k_bytes, dst_cell, block_tokens, k_blk);
                            write_device_rows(L.v, L.v_uma, L.row_v_bytes, dst_cell, block_tokens, v_blk);
                            L.dev_slot_to_block[min_ds] = blk_id;
                            L.dev_slot_salience[min_ds] = blk_salience;
                            L.dev_slot_age[min_ds]      = ++L.dev_age_clock;
                        }
                    }
                }

                // 2. 组装 16 KiB 对齐耦合页 KvPage16K = [K_block | V_block]
                std::vector<uint8_t> page_bytes(page_stride, 0);
                std::memcpy(page_bytes.data(), k_blk, L.block_k_bytes);
                std::memcpy(page_bytes.data() + L.block_k_bytes, v_blk, L.block_v_bytes);

                const uint64_t pkey = make_page_key((int32_t) ikv, blk_id);

                // 3. 放入跨层全局精确 LRU 热池（仅对本批末尾可容纳于池内的最近块入池，避免大批次 Prefill 反复覆写同一池容量）
                const int32_t pool_cap_per_layer = std::max<int32_t>(1, n_pool_slots / std::max<int32_t>(1, (int32_t) kv_layers.size()));
                if (!force_cold && bi >= n_new_blocks - pool_cap_per_layer) {
                    std::unique_lock<std::mutex> lk(pool_mtx);
                    auto it = page_to_slot.find(pkey);
                    int32_t s = (it != page_to_slot.end()) ? it->second : allocate_pool_slot_locked(lk, (int32_t) ikv, decode_steps);
                    if (s >= 0) {
                        std::memcpy(pool_slot_ptr(s), page_bytes.data(), page_stride);
                        slot_key[(size_t) s]      = pkey;
                        slot_state[(size_t) s]    = pool_slot_state::kReady;
                        slot_gen[(size_t) s]      = ++pool_gen_seq;
                        slot_lru_tick[(size_t) s] = ++pool_clock;
                        page_to_slot[pkey]        = s;
                    }
                }

                // 4. 提交落盘：coalesced 模式统一入 P2 后台异步顺序写（与 GPU Prefill 重叠），在切换 Decode 时排空；per_token 消融模式同步直写
                if (write_mode == kv_write_mode::kPerToken) {
                    void * bounce = aligned_alloc_16k(page_stride);
                    std::memcpy(bounce, page_bytes.data(), page_stride);
                    raw_pwrite_page((int32_t) ikv, blk_id, (const uint8_t *) bounce);
                    aligned_free_16k(bounce);
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    page_on_ssd[pkey] = true;
                } else {
                    {
                        std::lock_guard<std::mutex> lk(p2_mtx);
                        p2_inflight_map[pkey] = page_bytes;
                        p2_queue.push_back({ (int32_t) ikv, blk_id, std::move(page_bytes) });
                    }
                    p2_cv.notify_one();
                }
            }

            // 5. 将保留的最近局部尾窗左移回 tail_off_tok 起点
            if (kept_tok_count > 0) {
                write_device_rows(L.k, L.k_uma, L.row_k_bytes, tail_off_tok, kept_tok_count,
                                  k_buf.data() + (size_t) seal_tok_count * L.row_k_bytes);
                write_device_rows(L.v, L.v_uma, L.row_v_bytes, tail_off_tok, kept_tok_count,
                                  v_buf.data() + (size_t) seal_tok_count * L.row_v_bytes);
            }
        }

        tail_base_pos = new_tail_base;
    }

    // MFlashKV Section 4.4: Prefill 尾部查询选中的历史块并集预热进全局池与活跃设备窗口
    void run_prefill_tail_warmup() {
        if (seed_done || prefill_seed_w == 0) {
            seed_done = true;
            return;
        }
        seed_done = true;
        uint64_t total_seeded = 0;

        for (size_t ikv = 0; ikv < kv_layers.size(); ++ikv) {
            auto & L = kv_layers[ikv];
            if (L.prefill_seed_freq.empty() || L.n_sealed_blocks <= 0) {
                continue;
            }
            std::vector<std::pair<uint32_t, int32_t>> hot;
            hot.reserve(L.prefill_seed_freq.size());
            for (const auto & kv : L.prefill_seed_freq) {
                if (kv.first >= (int32_t) sink_blocks &&
                    kv.first < (int32_t) sink_blocks + L.n_sealed_blocks) {
                    hot.push_back({ kv.second, kv.first });
                }
            }
            L.prefill_seed_freq.clear();
            if (hot.empty()) {
                continue;
            }
            std::sort(hot.begin(), hot.end(), [](const auto & a, const auto & b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second > b.second;
            });
            const size_t take = std::min<size_t>(hot.size(), (size_t) topk_blocks);
            std::vector<int32_t> blocks;
            blocks.reserve(take);
            for (size_t i = 0; i < take; ++i) {
                blocks.push_back(hot[i].second);
            }
            std::vector<p0_ticket> tickets;
            dispatch_p0_for_blocks((int32_t) ikv, blocks, /*is_lookahead=*/true, tickets);
            total_seeded += blocks.size();
        }

        if (total_seeded > 0) {
            drain_p0();
            st_seeded_blocks.fetch_add(total_seeded, std::memory_order_relaxed);
            kv_ssd_log("prefill-tail-seed: 从 Prompt 尾部 %u tokens 预热 %llu 个热点历史 KV 块进全局精确 LRU 池",
                       prefill_seed_w, (unsigned long long) total_seeded);
        }
    }

    bool compute_slide_target(const llama_ubatch & ubatch, llama_pos & out_new_base) const {
        if (ubatch.n_tokens == 0 || !ubatch.pos) {
            return false;
        }
        llama_pos max_p = ubatch.pos[0];
        for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
            max_p = std::max(max_p, ubatch.pos[i]);
        }
        if (max_p < (llama_pos) sink_tok) {
            return false;
        }
        const bool overflow = (max_p - tail_base_pos + 1) > (llama_pos) tail_cap_tok;
        const bool seal_ready = (committed_pos_end - tail_base_pos) >= (llama_pos) ((tail_blocks + 1) * block_tokens);
        if (!overflow && !seal_ready) {
            return false;
        }
        const llama_pos keep_floor = (llama_pos) ((tail_blocks - 1) * block_tokens);
        llama_pos want_base = committed_pos_end - keep_floor;
        if (max_p - want_base + 1 > (llama_pos) tail_cap_tok) {
            want_base = max_p - (llama_pos) tail_cap_tok + (llama_pos) block_tokens;
        }
        want_base = std::min(want_base, committed_pos_end);
        want_base = (want_base / (llama_pos) block_tokens) * (llama_pos) block_tokens;
        if (want_base <= tail_base_pos) {
            return false;
        }
        out_new_base = want_base;
        return true;
    }

    void prepare_ubatch(const llama_ubatch & ubatch) {
        if (ubatch.n_tokens == 0 || !ubatch.pos) {
            return;
        }

        llama_pos min_p = ubatch.pos[0];
        llama_pos max_p = ubatch.pos[0];
        for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
            min_p = std::min(min_p, ubatch.pos[i]);
            max_p = std::max(max_p, ubatch.pos[i]);
        }
        bool has_out = false;
        if (ubatch.output) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i] != 0) {
                    has_out = true;
                    break;
                }
            }
        } else {
            has_out = true;
        }
        cur_ubatch_has_output = has_out;

        // 若发生序列回退/重置
        if (min_p == 0 && committed_pos_end > 0) {
            clear();
        }

        llama_pos new_base = tail_base_pos;
        if (compute_slide_target(ubatch, new_base)) {
            harvest_and_slide_tail(new_base);
        }

        const bool now_decode = (ubatch.n_tokens == 1 && committed_pos_end > 0);
        if (now_decode && !in_decode_phase) {
            in_decode_phase = true;
            if (env_bool("LLAMA_KV_SSD_FORCE_COLD", false)) {
                drain_p0();
                drain_p2();
                for (auto & L : kv_layers) {
                    std::fill(L.dev_slot_to_block.begin(), L.dev_slot_to_block.end(), -1);
                    std::fill(L.dev_slot_age.begin(), L.dev_slot_age.end(), 0);
                    std::fill(L.dev_slot_salience.begin(), L.dev_slot_salience.end(), -1.0f);
                }
                std::lock_guard<std::mutex> lk(pool_mtx);
                std::fill(slot_key.begin(), slot_key.end(), UINT64_MAX);
                std::fill(slot_state.begin(), slot_state.end(), pool_slot_state::kFree);
                std::fill(slot_lru_tick.begin(), slot_lru_tick.end(), 0);
                std::fill(slot_pin_step.begin(), slot_pin_step.end(), 0);
                page_to_slot.clear();
            }
            majflt_decode_0 = kv_current_majflt();
            majflt_decode_delta.store(0, std::memory_order_relaxed);
            run_prefill_tail_warmup();
        } else if (!now_decode && ubatch.n_tokens > 1) {
            in_decode_phase = false;
        }

        if (in_decode_phase) {
            decode_steps++;
            // 消融 A6：per_token 写放大对照模式，每步解码强制向磁盘写一次当前未满尾页
            if (write_mode == kv_write_mode::kPerToken && committed_pos_end > tail_base_pos) {
                void * dummy_page = aligned_alloc_16k(page_stride);
                const int32_t cur_tail_blk = (int32_t) (committed_pos_end / (llama_pos) block_tokens);
                for (size_t ikv = 0; ikv < kv_layers.size(); ++ikv) {
                    raw_pwrite_page((int32_t) ikv, std::max<int32_t>((int32_t) sink_blocks, cur_tail_blk),
                                    (const uint8_t *) dummy_page);
                }
                aligned_free_16k(dummy_page);
            }
        }

        cur_ubatch_min  = min_p;
        cur_ubatch_max  = max_p;
        cur_ubatch_ntok = ubatch.n_tokens;
        committed_pos_end = std::max(committed_pos_end, max_p + 1);
    }

    int64_t map_logical_pos_to_phys(llama_pos pos) const {
        if (pos < 0) {
            return 0;
        }
        if (pos < (llama_pos) sink_tok) {
            return (int64_t) pos;
        }
        const int64_t rel = (int64_t) pos - (int64_t) tail_base_pos;
        if (rel >= 0 && (uint32_t) rel < tail_cap_tok) {
            return (int64_t) tail_off_tok + rel;
        }
        // 安全兜底（理论上不会触达，指向尾窗末端防越界）
        return (int64_t) (phys_kv_size - 1);
    }

    template <typename T>
    void fill_kq_mask_T(T * data, const llama_ubatch * ubatch, bool causal_attn, T keep_v, T drop_v) const {
        const uint32_t n_tok = ubatch->n_tokens;
        const int32_t n_sealed_hist = kv_layers.empty() ? 0
            : std::max<int32_t>(0, (int32_t) (tail_base_pos / (llama_pos) block_tokens) - (int32_t) sink_blocks);
        const uint32_t active_hist_blocks = (uint32_t) std::min<int32_t>(n_sealed_hist, (int32_t) topk_blocks);
        const uint32_t active_hist_tok    = active_hist_blocks * block_tokens;

        const llama_pos max_valid_pos = committed_pos_end - 1;
        const uint32_t sink_valid = max_valid_pos >= 0
            ? (uint32_t) std::min<llama_pos>((llama_pos) sink_tok, max_valid_pos + 1) : 0;
        const uint32_t tail_valid = max_valid_pos >= tail_base_pos
            ? (uint32_t) std::min<llama_pos>((llama_pos) tail_cap_tok, max_valid_pos - tail_base_pos + 1) : 0;

        for (uint32_t qi = 0; qi < n_tok; ++qi) {
            T * row = data + (size_t) qi * phys_kv_size;
            std::fill(row, row + phys_kv_size, drop_v);
            const llama_pos p1 = ubatch->pos ? ubatch->pos[qi] : (llama_pos) qi;

            // Region 0: Pinned Sink [0, sink_valid)
            for (uint32_t j = 0; j < sink_valid; ++j) {
                if (!causal_attn || (llama_pos) j <= p1) {
                    row[j] = keep_v;
                }
            }
            // Region 1: 活跃历史已封口块 [sink_tok, sink_tok + active_hist_tok)
            // 所有已封口历史块的真实位置均严格 < tail_base_pos <= p1（当 p1 >= tail_base_pos 时恒因果可见）
            if (!causal_attn || p1 >= tail_base_pos) {
                std::fill(row + sink_tok, row + sink_tok + active_hist_tok, keep_v);
            }
            // Region 2: Pinned Local Tail + 当前微批因果三角区
            for (uint32_t j = 0; j < tail_valid; ++j) {
                const llama_pos p0 = tail_base_pos + (llama_pos) j;
                if (!causal_attn || p0 <= p1) {
                    row[tail_off_tok + j] = keep_v;
                }
            }
        }
    }

    // 源层 src_il (pre-MoE) 跨层前瞻回调
    void on_lookahead_compute(int32_t target_il, const ggml_tensor * q_la) {
        if (!in_decode_phase || commit_s <= 0 || target_il < 0 || (size_t) target_il >= il_to_ikv.size()) {
            return;
        }
        const int32_t ikv = il_to_ikv[(size_t) target_il];
        if (ikv < 0 || (size_t) ikv >= kv_layers.size()) {
            return;
        }
        auto & L = kv_layers[(size_t) ikv];
        if (L.n_sealed_blocks <= 0) {
            return;
        }

        std::vector<float> q_heads;
        std::vector<float> q_probe;
        uint32_t           n_q = 0;
        extract_query_idx(L, q_la, q_heads, n_q, q_probe);

        std::vector<int32_t> blocks;
        select_topk_blocks(L, q_heads, n_q, blocks);

        std::vector<p0_ticket> tickets;
        dispatch_p0_for_blocks(ikv, blocks, /*is_lookahead=*/true, tickets);

        {
            std::lock_guard<std::mutex> lk(L.plan_mtx);
            L.has_committed_plan = true;
            L.committed_blocks   = std::move(blocks);
            L.committed_tickets  = std::move(tickets);
        }
    }

    // 目标层 il (QKV+RoPE+cpy_kv 后、build_attn_mha 前) 延迟门控回调
    void on_gate_compute(int32_t il, const ggml_tensor * q_cur) {
        if (il < 0 || (size_t) il >= il_to_ikv.size()) {
            return;
        }
        const int32_t ikv = il_to_ikv[(size_t) il];
        if (ikv < 0 || (size_t) ikv >= kv_layers.size()) {
            return;
        }
        auto & L = kv_layers[(size_t) ikv];

        std::vector<float> q_heads;
        std::vector<float> q_probe;
        uint32_t           n_q = 0;
        extract_query_idx(L, q_cur, q_heads, n_q, q_probe);
        update_ema_probe(L, q_probe);

        if (L.n_sealed_blocks <= 0) {
            return;
        }

        std::vector<int32_t>   blocks;
        std::vector<p0_ticket> tickets;
        bool from_commit_la = false;
        {
            std::lock_guard<std::mutex> lk(L.plan_mtx);
            if (in_decode_phase && L.has_committed_plan) {
                from_commit_la       = true;
                blocks               = std::move(L.committed_blocks);
                tickets              = std::move(L.committed_tickets);
                L.has_committed_plan = false;
            }
        }

        if (!from_commit_la) {
            select_topk_blocks(L, q_heads, n_q, blocks);
            if (!in_decode_phase && prefill_seed_w > 0) {
                for (int32_t b : blocks) {
                    L.prefill_seed_freq[b]++;
                }
            }
            dispatch_p0_for_blocks(ikv, blocks, /*is_lookahead=*/false, tickets);
        }

        // 1. 等待所有在途 P0 票据完成，并统计命中分类
        const int64_t tw0 = kv_now_ns();
        for (const auto & tk : tickets) {
            if (tk.pool_slot < 0) {
                if (in_decode_phase) {
                    st_dev_reuse_hits.fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }
            bool waited = false;
            {
                std::unique_lock<std::mutex> lk(pool_mtx);
                if (slot_gen[(size_t) tk.pool_slot] == tk.gen &&
                    slot_state[(size_t) tk.pool_slot] != pool_slot_state::kReady) {
                    waited = true;
                    // 主线程等待期间主动协处理 P0 队列，彻底杜绝线程池饥饿
                    while (slot_gen[(size_t) tk.pool_slot] == tk.gen &&
                           slot_state[(size_t) tk.pool_slot] != pool_slot_state::kReady) {
                        lk.unlock();
                        if (!execute_one_p0_from_helper()) {
                            lk.lock();
                            if (slot_gen[(size_t) tk.pool_slot] == tk.gen &&
                                slot_state[(size_t) tk.pool_slot] != pool_slot_state::kReady) {
                                pool_cv.wait_for(lk, std::chrono::microseconds(50));
                            }
                            break;
                        }
                        lk.lock();
                    }
                    pool_cv.wait(lk, [&] {
                        return slot_gen[(size_t) tk.pool_slot] != tk.gen ||
                               slot_state[(size_t) tk.pool_slot] == pool_slot_state::kReady;
                    });
                }
            }
            if (in_decode_phase) {
                if (!waited) {
                    st_pool_hits.fetch_add(1, std::memory_order_relaxed);
                } else if (from_commit_la) {
                    st_inflight_joins.fetch_add(1, std::memory_order_relaxed);
                } else {
                    st_sync_misses.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        const int64_t wait_ns = kv_now_ns() - tw0;
        if (in_decode_phase) {
            st_gate_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
            st_gate_layers.fetch_add(1, std::memory_order_relaxed);
            const uint64_t mf = kv_current_majflt();
            if (mf >= majflt_decode_0) {
                majflt_decode_delta.store(mf - majflt_decode_0, std::memory_order_relaxed);
            }
        }

        // 2. 原位差分装载进设备活跃窗口 Region 1 [sink_tok, sink_tok + topk_tok)
        const int32_t m_act = (int32_t) blocks.size();
        std::unordered_map<int32_t, int32_t> block_to_existing_dev;
        block_to_existing_dev.reserve((size_t) m_act);
        for (int32_t ds = 0; ds < m_act; ++ds) {
            const int32_t cur_b = L.dev_slot_to_block[(size_t) ds];
            if (cur_b >= 0) {
                block_to_existing_dev[cur_b] = ds;
            }
        }

        std::vector<uint8_t> keep_dev_slot((size_t) m_act, 0);
        std::vector<size_t>  need_install_idx;
        need_install_idx.reserve(tickets.size());

        for (size_t i = 0; i < tickets.size(); ++i) {
            const int32_t b = tickets[i].block_id;
            auto it = block_to_existing_dev.find(b);
            if (it != block_to_existing_dev.end()) {
                keep_dev_slot[(size_t) it->second]       = 1;
                L.dev_slot_age[(size_t) it->second]      = ++L.dev_age_clock;
            } else {
                need_install_idx.push_back(i);
            }
        }

        int32_t victim_cursor = 0;
        for (size_t idx : need_install_idx) {
            while (victim_cursor < m_act && keep_dev_slot[(size_t) victim_cursor]) {
                victim_cursor++;
            }
            if (victim_cursor >= m_act) {
                break;
            }
            const auto & tk = tickets[idx];
            int32_t pslot = tk.pool_slot;
            const uint8_t * page_src = nullptr;

            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (pslot >= 0 && pslot < n_pool_slots &&
                    slot_gen[(size_t) pslot] == tk.gen &&
                    slot_state[(size_t) pslot] == pool_slot_state::kReady) {
                    page_src = pool_slot_ptr(pslot);
                } else {
                    auto it = page_to_slot.find(make_page_key(ikv, tk.block_id));
                    if (it != page_to_slot.end() &&
                        slot_state[(size_t) it->second] == pool_slot_state::kReady) {
                        page_src = pool_slot_ptr(it->second);
                    }
                }
            }

            std::vector<uint8_t> fallback_page;
            if (!page_src) {
                void * bounce = aligned_alloc_16k(page_stride);
                raw_pread_page(ikv, tk.block_id, (uint8_t *) bounce);
                fallback_page.assign((const uint8_t *) bounce, (const uint8_t *) bounce + page_stride);
                aligned_free_16k(bounce);
                page_src = fallback_page.data();
            }

            const uint32_t dst_cell = sink_tok + (uint32_t) victim_cursor * block_tokens;
            write_device_rows(L.k, L.k_uma, L.row_k_bytes, dst_cell, block_tokens, page_src);
            write_device_rows(L.v, L.v_uma, L.row_v_bytes, dst_cell, block_tokens, page_src + L.block_k_bytes);

            L.dev_slot_to_block[(size_t) victim_cursor] = tk.block_id;
            L.dev_slot_age[(size_t) victim_cursor]      = ++L.dev_age_clock;
            keep_dev_slot[(size_t) victim_cursor]       = 1;
            victim_cursor++;
        }

        // 本层已装载进设备活跃窗口 Region 1，释放本批票据的当步防驱逐钉，保留精确 LRU 时间戳供后续跨步复用
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            for (const auto & tk : tickets) {
                if (tk.pool_slot >= 0 && tk.pool_slot < n_pool_slots &&
                    slot_gen[(size_t) tk.pool_slot] == tk.gen) {
                    slot_pin_step[(size_t) tk.pool_slot] = 0;
                }
            }
        }
    }

    void clear() {
        drain_p0();
        drain_p2();
        tail_base_pos     = (llama_pos) sink_tok;
        committed_pos_end = 0;
        cur_ubatch_min    = 0;
        cur_ubatch_max    = -1;
        cur_ubatch_ntok   = 0;
        in_decode_phase   = false;
        seed_done         = false;

        for (auto & L : kv_layers) {
            L.n_sealed_blocks = 0;
            L.idx_codes.clear();
            L.idx_scales.clear();
            L.q_probe_inited = false;
            L.k_bg_inited    = false;
            std::fill(L.q_probe.begin(), L.q_probe.end(), 0.0f);
            std::fill(L.k_bg_ema.begin(), L.k_bg_ema.end(), 0.0f);
            std::fill(L.dev_slot_to_block.begin(), L.dev_slot_to_block.end(), -1);
            std::fill(L.dev_slot_age.begin(), L.dev_slot_age.end(), 0);
            std::fill(L.dev_slot_salience.begin(), L.dev_slot_salience.end(), -1.0f);
            L.prefill_seed_freq.clear();
            std::lock_guard<std::mutex> plk(L.plan_mtx);
            L.has_committed_plan = false;
            L.committed_blocks.clear();
            L.committed_tickets.clear();
        }
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            std::fill(slot_key.begin(), slot_key.end(), UINT64_MAX);
            std::fill(slot_state.begin(), slot_state.end(), pool_slot_state::kFree);
            std::fill(slot_lru_tick.begin(), slot_lru_tick.end(), 0);
            std::fill(slot_pin_step.begin(), slot_pin_step.end(), 0);
            page_to_slot.clear();
            page_on_ssd.clear();
        }
    }

    void on_seq_rm(llama_pos p0, llama_pos p1) {
        if (p0 <= 0 && (p1 < 0 || p1 >= committed_pos_end)) {
            clear();
            return;
        }
        if (p0 >= tail_base_pos && (p1 < 0 || p1 >= committed_pos_end)) {
            committed_pos_end = std::min(committed_pos_end, p0);
        }
    }

    void state_write(llama_io_write_i & io) {
        drain_p0();
        // 将 Region 2 中已满封口的块全部刷入 SSD kv_arena.bin，确保会话快照仅存 O(1) 紧凑窗口（与 ubatch 无关）
        const llama_pos keep_floor = (llama_pos) ((tail_blocks - 1) * block_tokens);
        if (committed_pos_end - tail_base_pos > (llama_pos) tail_keep_tok) {
            llama_pos want_base = ((committed_pos_end - keep_floor) / (llama_pos) block_tokens) * (llama_pos) block_tokens;
            if (want_base > tail_base_pos) {
                harvest_and_slide_tail(want_base);
            }
        }
        drain_p2();

        const uint32_t magic      = 0x4B565353u; // 'KVSS'
        const uint32_t version    = 1u;
        const uint32_t n_lkv      = (uint32_t) kv_layers.size();
        const uint32_t b_tok      = block_tokens;
        const uint32_t s_tok      = sink_tok;
        const uint32_t k_tok      = topk_tok;
        const uint32_t kept_tail  = committed_pos_end > tail_base_pos
            ? (uint32_t) std::min<llama_pos>((llama_pos) tail_cap_tok, committed_pos_end - tail_base_pos) : 0u;
        const int64_t  t_base     = (int64_t) tail_base_pos;
        const int64_t  c_end      = (int64_t) committed_pos_end;
        const uint64_t max_bytes  = st_max_block_written.load(std::memory_order_relaxed);

        io.write(&magic,     sizeof(magic));
        io.write(&version,   sizeof(version));
        io.write(&n_lkv,     sizeof(n_lkv));
        io.write(&b_tok,     sizeof(b_tok));
        io.write(&s_tok,     sizeof(s_tok));
        io.write(&k_tok,     sizeof(k_tok));
        io.write(&kept_tail, sizeof(kept_tail));
        io.write(&t_base,    sizeof(t_base));
        io.write(&c_end,     sizeof(c_end));
        io.write(&max_bytes, sizeof(max_bytes));

        for (size_t ikv = 0; ikv < kv_layers.size(); ++ikv) {
            const auto & L = kv_layers[ikv];
            const int32_t  n_sealed = L.n_sealed_blocks;
            const uint32_t d_idx    = L.d_idx;
            const uint8_t  qp_init  = L.q_probe_inited ? 1u : 0u;
            const uint8_t  bg_init  = L.k_bg_inited ? 1u : 0u;
            const uint64_t c_sz     = (uint64_t) L.idx_codes.size();
            const uint64_t s_sz     = (uint64_t) L.idx_scales.size();

            io.write(&n_sealed, sizeof(n_sealed));
            io.write(&d_idx,    sizeof(d_idx));
            io.write(&qp_init,  sizeof(qp_init));
            io.write(&bg_init,  sizeof(bg_init));
            io.write(&c_sz,     sizeof(c_sz));
            io.write(&s_sz,     sizeof(s_sz));
            if (c_sz > 0) {
                io.write(L.idx_codes.data(), (size_t) c_sz * sizeof(int8_t));
            }
            if (s_sz > 0) {
                io.write(L.idx_scales.data(), (size_t) s_sz * sizeof(float));
            }
            if (d_idx > 0) {
                io.write(L.q_probe.data(),  (size_t) d_idx * sizeof(float));
                io.write(L.k_bg_ema.data(), (size_t) d_idx * sizeof(float));
            }
            const uint32_t n_dev = (uint32_t) L.dev_slot_to_block.size();
            io.write(&n_dev, sizeof(n_dev));
            if (n_dev > 0) {
                io.write(L.dev_slot_to_block.data(), (size_t) n_dev * sizeof(int32_t));
                io.write(L.dev_slot_salience.data(), (size_t) n_dev * sizeof(float));
            }

            // 仅序列化 O(1) 活跃窗口三段：Region 0 (Sink) + Region 1 (Top-K) + Region 2 有效局部尾窗
            const size_t r01_tok = (size_t) (s_tok + k_tok);
            if (r01_tok > 0) {
                io.write_tensor(L.k, 0, r01_tok * L.row_k_bytes);
                io.write_tensor(L.v, 0, r01_tok * L.row_v_bytes);
            }
            if (kept_tail > 0) {
                io.write_tensor(L.k, (size_t) tail_off_tok * L.row_k_bytes, (size_t) kept_tail * L.row_k_bytes);
                io.write_tensor(L.v, (size_t) tail_off_tok * L.row_v_bytes, (size_t) kept_tail * L.row_v_bytes);
            }
        }
    }

    bool state_read(llama_io_read_i & io) {
        drain_p0();
        drain_p2();

        uint32_t magic = 0, version = 0, n_lkv = 0, b_tok = 0, s_tok = 0, k_tok = 0, kept_tail = 0;
        int64_t  t_base = 0, c_end = 0;
        uint64_t max_bytes = 0;

        io.read(&magic,     sizeof(magic));
        io.read(&version,   sizeof(version));
        io.read(&n_lkv,     sizeof(n_lkv));
        io.read(&b_tok,     sizeof(b_tok));
        io.read(&s_tok,     sizeof(s_tok));
        io.read(&k_tok,     sizeof(k_tok));
        io.read(&kept_tail, sizeof(kept_tail));
        io.read(&t_base,    sizeof(t_base));
        io.read(&c_end,     sizeof(c_end));
        io.read(&max_bytes, sizeof(max_bytes));

        if (magic != 0x4B565353u || version != 1u || n_lkv != (uint32_t) kv_layers.size() ||
            b_tok != block_tokens || s_tok != sink_tok || k_tok != topk_tok || kept_tail > tail_cap_tok) {
            kv_ssd_log("state_read 校验不匹配: magic=0x%x ver=%u layers=%u/%zu btok=%u/%u sink=%u/%u topk=%u/%u tail=%u/%u",
                       magic, version, n_lkv, kv_layers.size(), b_tok, block_tokens, s_tok, sink_tok, k_tok, topk_tok, kept_tail, tail_cap_tok);
            return false;
        }

        tail_base_pos     = (llama_pos) t_base;
        committed_pos_end = (llama_pos) c_end;
        in_decode_phase   = false;
        seed_done         = false;
        st_max_block_written.store(max_bytes, std::memory_order_relaxed);

        for (size_t ikv = 0; ikv < kv_layers.size(); ++ikv) {
            auto & L = kv_layers[ikv];
            int32_t  n_sealed = 0;
            uint32_t d_idx    = 0;
            uint8_t  qp_init  = 0, bg_init = 0;
            uint64_t c_sz     = 0, s_sz    = 0;

            io.read(&n_sealed, sizeof(n_sealed));
            io.read(&d_idx,    sizeof(d_idx));
            io.read(&qp_init,  sizeof(qp_init));
            io.read(&bg_init,  sizeof(bg_init));
            io.read(&c_sz,     sizeof(c_sz));
            io.read(&s_sz,     sizeof(s_sz));

            if (d_idx != L.d_idx) {
                return false;
            }
            L.n_sealed_blocks = n_sealed;
            L.q_probe_inited  = (qp_init != 0);
            L.k_bg_inited     = (bg_init != 0);
            L.idx_codes.resize((size_t) c_sz);
            L.idx_scales.resize((size_t) s_sz);
            if (c_sz > 0) {
                io.read(L.idx_codes.data(), (size_t) c_sz * sizeof(int8_t));
            }
            if (s_sz > 0) {
                io.read(L.idx_scales.data(), (size_t) s_sz * sizeof(float));
            }
            if (d_idx > 0) {
                io.read(L.q_probe.data(),  (size_t) d_idx * sizeof(float));
                io.read(L.k_bg_ema.data(), (size_t) d_idx * sizeof(float));
            }
            uint32_t n_dev = 0;
            io.read(&n_dev, sizeof(n_dev));
            if (n_dev != (uint32_t) L.dev_slot_to_block.size()) {
                return false;
            }
            if (n_dev > 0) {
                io.read(L.dev_slot_to_block.data(), (size_t) n_dev * sizeof(int32_t));
                io.read(L.dev_slot_salience.data(), (size_t) n_dev * sizeof(float));
                for (uint32_t ds = 0; ds < n_dev; ++ds) {
                    L.dev_slot_age[ds] = (L.dev_slot_to_block[ds] >= 0) ? ++L.dev_age_clock : 0;
                }
            }

            const size_t r01_tok = (size_t) (s_tok + k_tok);
            if (r01_tok > 0) {
                io.read_tensor(L.k, 0, r01_tok * L.row_k_bytes);
                io.read_tensor(L.v, 0, r01_tok * L.row_v_bytes);
            }
            if (kept_tail > 0) {
                io.read_tensor(L.k, (size_t) tail_off_tok * L.row_k_bytes, (size_t) kept_tail * L.row_k_bytes);
                io.read_tensor(L.v, (size_t) tail_off_tok * L.row_v_bytes, (size_t) kept_tail * L.row_v_bytes);
            }

            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                for (int32_t b = 0; b < n_sealed; ++b) {
                    page_on_ssd[make_page_key((int32_t) ikv, (int32_t) sink_blocks + b)] = true;
                }
            }
        }
        kv_ssd_log("state_read: 已恢复 SSD 前缀会话 committed_pos=%lld tail_base=%lld sealed_blocks=%d arena_mib=%.1f",
                   (long long) committed_pos_end, (long long) tail_base_pos,
                   kv_layers.empty() ? 0 : kv_layers[0].n_sealed_blocks,
                   (double) max_bytes / (1024.0 * 1024.0));
        return true;
    }

    void report_summary() {
        const uint64_t g_lay = st_gate_layers.load(std::memory_order_relaxed);
        const uint64_t p0_r  = st_p0_reads.load(std::memory_order_relaxed);
        const uint64_t p2_w  = st_p2_writes.load(std::memory_order_relaxed);
        if (g_lay == 0 && p0_r == 0 && p2_w == 0) {
            return;
        }
        const double inv_gl = g_lay > 0 ? (1.0 / (double) g_lay) : 0.0;
        const double inv_st = decode_steps > 0 ? (1.0 / (double) decode_steps) : 0.0;
        const double wait_us = (st_gate_wait_ns.load() / 1e3) * inv_gl;
        const double scan_us = (st_index_scan_ns.load() / 1e3) * inv_gl;
        const double prd_ms  = (st_pread_ns.load() / 1e6) * inv_st;
        const double pwr_ms  = (st_pwrite_ns.load() / 1e6) * inv_st;

        size_t idx_bytes = 0;
        size_t dev_kv_bytes = 0;
        for (const auto & L : kv_layers) {
            idx_bytes    += L.idx_codes.size() * sizeof(int8_t) + L.idx_scales.size() * sizeof(float);
            dev_kv_bytes += (size_t) phys_kv_size * (L.row_k_bytes + L.row_v_bytes);
        }
        const double pool_mib  = (double) ((size_t) n_pool_slots * page_stride) / (1024.0 * 1024.0);
        const double idx_mib   = (double) idx_bytes / (1024.0 * 1024.0);
        const double dev_mib   = (double) dev_kv_bytes / (1024.0 * 1024.0);
        const double arena_mib = (double) st_max_block_written.load() / (1024.0 * 1024.0);
        const double r_mib     = (double) st_p0_read_bytes.load() / (1024.0 * 1024.0);
        const double w_mib     = (double) st_p2_write_bytes.load() / (1024.0 * 1024.0);
        const uint64_t hol     = llama_ssd_io_arbiter::instance().hol_preempts();
        const uint64_t p1_sl   = llama_ssd_io_arbiter::instance().p1_slices();
        const uint64_t mf_dec  = majflt_decode_delta.load();

        kv_ssd_log("prof-summary: decode_steps=%llu kv_gate_layers=%llu | per-layer: index_scan=%.1fus kv_wait=%.1fus | "
                   "per-tok: kv_pread=%.2fms kv_pwrite=%.2fms | blocks: dev_reuse=%llu pool_hit=%llu "
                   "inflight_join=%llu sync_miss=%llu seeded=%llu | io: p0_reads=%llu(%.2fMiB) p2_writes=%llu(%.2fMiB) "
                   "hol_preempts=%llu p1_slices=%llu | mem_o1: dev_win=%.1fMiB pool=%.1fMiB idx=%.2fMiB ssd_arena=%.1fMiB "
                   "majflt_decode=%llu",
                   (unsigned long long) decode_steps,
                   (unsigned long long) g_lay,
                   scan_us, wait_us, prd_ms, pwr_ms,
                   (unsigned long long) st_dev_reuse_hits.load(),
                   (unsigned long long) st_pool_hits.load(),
                   (unsigned long long) st_inflight_joins.load(),
                   (unsigned long long) st_sync_misses.load(),
                   (unsigned long long) st_seeded_blocks.load(),
                   (unsigned long long) p0_r, r_mib,
                   (unsigned long long) p2_w, w_mib,
                   (unsigned long long) hol,
                   (unsigned long long) p1_sl,
                   dev_mib, pool_mib, idx_mib, arena_mib,
                   (unsigned long long) mf_dec);

        if (const char * jpath = std::getenv("LLAMA_KV_SSD_PROFILE_JSON"); jpath && *jpath) {
            if (FILE * fp = std::fopen(jpath, "w")) {
                std::fprintf(fp,
                    "{\n"
                    "  \"virtual_kv_size\": %u,\n"
                    "  \"phys_kv_size\": %u,\n"
                    "  \"block_tokens\": %u,\n"
                    "  \"page_stride_bytes\": %zu,\n"
                    "  \"commit_span\": %d,\n"
                    "  \"decode_steps\": %llu,\n"
                    "  \"kv_gate_layers\": %llu,\n"
                    "  \"index_scan_us_per_layer\": %.3f,\n"
                    "  \"kv_wait_us_per_layer\": %.3f,\n"
                    "  \"kv_pread_ms_per_tok\": %.4f,\n"
                    "  \"kv_pwrite_ms_per_tok\": %.4f,\n"
                    "  \"dev_reuse_hits\": %llu,\n"
                    "  \"pool_hits\": %llu,\n"
                    "  \"inflight_joins\": %llu,\n"
                    "  \"sync_misses\": %llu,\n"
                    "  \"seeded_blocks\": %llu,\n"
                    "  \"p0_reads\": %llu,\n"
                    "  \"p0_read_mib\": %.4f,\n"
                    "  \"p2_writes\": %llu,\n"
                    "  \"p2_write_mib\": %.4f,\n"
                    "  \"hol_preempts\": %llu,\n"
                    "  \"p1_slices\": %llu,\n"
                    "  \"resident_dev_kv_mib\": %.3f,\n"
                    "  \"resident_pool_mib\": %.3f,\n"
                    "  \"resident_index_mib\": %.4f,\n"
                    "  \"arena_ssd_mib\": %.3f,\n"
                    "  \"majflt_decode\": %llu\n"
                    "}\n",
                    virtual_kv_size, phys_kv_size, block_tokens, page_stride, commit_s,
                    (unsigned long long) decode_steps,
                    (unsigned long long) g_lay,
                    scan_us, wait_us, prd_ms, pwr_ms,
                    (unsigned long long) st_dev_reuse_hits.load(),
                    (unsigned long long) st_pool_hits.load(),
                    (unsigned long long) st_inflight_joins.load(),
                    (unsigned long long) st_sync_misses.load(),
                    (unsigned long long) st_seeded_blocks.load(),
                    (unsigned long long) p0_r, r_mib,
                    (unsigned long long) p2_w, w_mib,
                    (unsigned long long) hol,
                    (unsigned long long) p1_sl,
                    dev_mib, pool_mib, idx_mib, arena_mib,
                    (unsigned long long) mf_dec);
                std::fclose(fp);
            }
        }
    }
};

// ============================================================================
// llama_kv_ssd_runtime 外部接口
// ============================================================================

bool llama_kv_ssd_runtime::enabled_from_env() {
    return env_bool("LLAMA_KV_SSD", false);
}

uint32_t llama_kv_ssd_runtime::max_ubatch_from_env() {
    return (uint32_t) env_int("LLAMA_KV_SSD_MAX_UBATCH", 512, 16, 8192);
}

llama_kv_ssd_runtime::llama_kv_ssd_runtime(
        const llama_model & model,
        const llama_hparams & hparams,
        uint32_t virtual_kv_size,
        uint32_t max_ubatch) :
    pimpl(std::make_unique<impl>(model, hparams, virtual_kv_size, max_ubatch)) {
}

llama_kv_ssd_runtime::~llama_kv_ssd_runtime() = default;

uint32_t llama_kv_ssd_runtime::virtual_kv_size() const { return pimpl->virtual_kv_size; }
uint32_t llama_kv_ssd_runtime::phys_kv_size()    const { return pimpl->phys_kv_size; }
uint32_t llama_kv_ssd_runtime::block_tokens()    const { return pimpl->block_tokens; }
int32_t  llama_kv_ssd_runtime::commit_span()     const { return pimpl->commit_s; }

bool llama_kv_ssd_runtime::has_layer(int32_t il) const {
    return il >= 0 && (size_t) il < pimpl->il_to_ikv.size() && pimpl->il_to_ikv[(size_t) il] >= 0;
}

void llama_kv_ssd_runtime::bind_layer(int32_t il, int32_t ikv, ggml_tensor * k, ggml_tensor * v) {
    pimpl->bind_layer(il, ikv, k, v);
}

void llama_kv_ssd_runtime::finalize_setup() {
    pimpl->finalize_setup(this);
}

void llama_kv_ssd_runtime::clear() {
    pimpl->clear();
}

void llama_kv_ssd_runtime::on_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    GGML_UNUSED(seq_id);
    pimpl->on_seq_rm(p0, p1);
}

void llama_kv_ssd_runtime::state_write(llama_io_write_i & io) const {
    pimpl->state_write(io);
}

bool llama_kv_ssd_runtime::state_read(llama_io_read_i & io) {
    return pimpl->state_read(io);
}

void llama_kv_ssd_runtime::prepare_ubatch(const llama_ubatch & ubatch) {
    pimpl->prepare_ubatch(ubatch);
}

bool llama_kv_ssd_runtime::will_slide_on_ubatch(const llama_ubatch & ubatch) const {
    llama_pos dummy = 0;
    return pimpl->compute_slide_target(ubatch, dummy);
}

bool llama_kv_ssd_runtime::needs_sync_on_ubatch(const llama_ubatch & ubatch) const {
    if (ubatch.n_tokens == 0 || !ubatch.pos) {
        return false;
    }
    if (ubatch.pos[0] == 0 && pimpl->committed_pos_end > 0) {
        return true;
    }
    if (ubatch.n_tokens == 1 && pimpl->committed_pos_end > 0 && !pimpl->in_decode_phase) {
        return true;
    }
    return will_slide_on_ubatch(ubatch);
}

int64_t llama_kv_ssd_runtime::map_logical_pos_to_phys(llama_pos pos) const {
    return pimpl->map_logical_pos_to_phys(pos);
}

void llama_kv_ssd_runtime::fill_kq_mask_f16(ggml_fp16_t * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    pimpl->fill_kq_mask_T<ggml_fp16_t>(
        dst, ubatch, causal_attn, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
}

void llama_kv_ssd_runtime::fill_kq_mask_f32(float * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    pimpl->fill_kq_mask_T<float>(dst, ubatch, causal_attn, 0.0f, -INFINITY);
}

void llama_kv_ssd_runtime::map_custom_lookahead(
        ggml_tensor * dst, const ggml_tensor * q_la, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * ud = static_cast<llama_kv_ssd_runtime::impl::node_userdata *>(userdata);
    if (ud && ud->runtime && ud->target_il >= 0) {
        ud->runtime->pimpl->on_lookahead_compute(ud->target_il, q_la);
    }
}

void llama_kv_ssd_runtime::map_custom_gate(
        ggml_tensor * dst, const ggml_tensor * q_cur, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    if (dst && q_cur && dst->data && q_cur->data && dst->data != q_cur->data) {
        std::memcpy(dst->data, q_cur->data, ggml_nbytes(dst));
    }
    auto * ud = static_cast<llama_kv_ssd_runtime::impl::node_userdata *>(userdata);
    if (ud && ud->runtime && ud->target_il >= 0) {
        ud->runtime->pimpl->on_gate_compute(ud->target_il, q_cur);
    }
}

ggml_tensor * llama_kv_ssd_runtime::build_lookahead_node(
        ggml_context * ctx, ggml_tensor * q_la, int32_t src_il, int32_t target_il) {
    if (!q_la || q_la->ne[2] > 1 || commit_span() <= 0 || !has_layer(target_il) ||
        src_il < 0 || (size_t) src_il >= pimpl->la_ud.size()) {
        return nullptr;
    }
    if (!ggml_is_contiguous(q_la)) {
        q_la = ggml_cont(ctx, q_la);
    }
    pimpl->la_ud[(size_t) src_il].target_il = target_il;
    return ggml_map_custom1(ctx, q_la, map_custom_lookahead, 1, &pimpl->la_ud[(size_t) src_il]);
}

ggml_tensor * llama_kv_ssd_runtime::build_gate_node(
        ggml_context * ctx, ggml_tensor * q_cur, int32_t il) {
    if (!q_cur || !has_layer(il)) {
        return q_cur;
    }
    // Prefill 中间无输出微批（!cur_ubatch_has_output）已由 harvest_and_slide_tail 原位维护高显著历史块，
    // 直接旁路 CPU map_custom1 节点以消除 16x 层间 Metal->CPU 同步屏障与冗余历史块重读。
    if (!pimpl->in_decode_phase && !pimpl->cur_ubatch_has_output && q_cur->ne[2] > 1) {
        return q_cur;
    }
    if (!ggml_is_contiguous(q_cur)) {
        q_cur = ggml_cont(ctx, q_cur);
    }
    return ggml_map_custom1(ctx, q_cur, map_custom_gate, 1, &pimpl->gate_ud[(size_t) il]);
}
