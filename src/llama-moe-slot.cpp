#include "llama-moe-slot.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"
#include "llama-kv-ssd.h"
#include "llama-model.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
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
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace {

constexpr int kLesIoThreadsDefault = 4;
constexpr uint32_t kLfuInitBoost   = 256;
constexpr uint32_t kLfuHitBoost    = 256;
constexpr int      kPrefillTailCap = 64;

static int les_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kLesIoThreadsDefault;
    }();
    return n;
}

static int les_h2d_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_H2D_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 8) ? v : 1;
    }();
    return n;
}

static bool use_lfu_aging_policy() {
    static const bool on = []() {
        const char * s = std::getenv("LLAMA_MOE_CACHE_POLICY");
        if (!s || !*s) {
            return true; // 默认启用 LFU-Aging
        }
        return std::strcmp(s, "lru") != 0 && std::strcmp(s, "LRU") != 0;
    }();
    return on;
}

static uint64_t lfu_decay_interval() {
    static const uint64_t n = []() {
        const char * s = std::getenv("LLAMA_MOE_LFU_DECAY_STEPS");
        const int v = s ? std::atoi(s) : 16;
        return (uint64_t) std::max(1, v);
    }();
    return n;
}

static int prefill_seed_limit() {
    static const int cap = []() {
        const char * s = std::getenv("LLAMA_MOE_PREFILL_SEED");
        if (!s || !*s) {
            return 16; // 默认把 Prefill 尾部 64-token 内最热的最多 16 个驻留专家零 I/O 提升至 .dec
        }
        return std::max(0, std::atoi(s));
    }();
    return cap;
}

static bool permute_ready_enabled() {
    static const bool on = []() {
        const char * s = std::getenv("LLAMA_MOE_PERMUTE_READY");
        if (!s || !*s) {
            return true;
        }
        return s[0] != '0';
    }();
    return on;
}

static bool mlock_slots_enabled() {
    static const bool on = []() {
        const char * s = std::getenv("LLAMA_MOE_MLOCK");
        if (!s || !*s) {
            return true;
        }
        return s[0] != '0';
    }();
    return on;
}

static bool profile_stages_enabled() {
    static const bool on = []() {
        const char * s = std::getenv("LLAMA_MOE_PROFILE_STAGES");
        return (s && *s && s[0] != '0') || (std::getenv("LLAMA_MOE_PROFILE_CSV") != nullptr);
    }();
    return on;
}

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t current_majflt() {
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

static void moe_log(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[les] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[les] %s\n", buf);
}

static bool park_window_enabled() {
    const char * e = std::getenv("LLAMA_MOE_PARK_WINDOW");
    if (!e || !*e) {
        return true;
    }
    return e[0] != '0';
}

using metal_buf_fn  = bool   (*)(ggml_backend_buffer_t);
using vk_uma_ptr_fn = void * (*)(const ggml_tensor *);

static void * lookup_backend_proc(ggml_backend_buffer_t buf, const char * name) {
    if (!buf) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    return ggml_backend_reg_get_proc_address(reg, name);
}

static metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name) {
    return (metal_buf_fn) lookup_backend_proc(buf, name);
}

static ggml_backend_buffer_t resolve_tensor_buffer(const ggml_tensor * t) {
    const ggml_tensor * cur = t;
    while (cur && !cur->buffer && cur->view_src) {
        cur = cur->view_src;
    }
    return cur ? cur->buffer : nullptr;
}

// 解析 UMA 统一内存（Apple Metal Shared / CPU Host / Linux & Android Vulkan UMA）可直接由 preadv 写入的宿主虚拟地址。
// 若张量位于独立显存（如 NVIDIA CUDA Device VRAM），返回 nullptr。
static uint8_t * resolve_uma_tensor_ptr(ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = resolve_tensor_buffer(t);
    if (!buf) {
        return nullptr;
    }
    if (ggml_backend_buffer_is_host_addressable(buf) && t->data != nullptr) {
        return (uint8_t *) t->data;
    }
    vk_uma_ptr_fn vk_fn = (vk_uma_ptr_fn) lookup_backend_proc(buf, "ggml_backend_vk_tensor_uma_host_ptr");
    if (vk_fn) {
        if (void * p = vk_fn(t)) {
            return (uint8_t *) p;
        }
    }
    return nullptr;
}

enum class slot_status : uint8_t {
    kFree     = 0,
    kReserved = 1,
    kInFlight = 2,
    kReady    = 3,
};

constexpr int32_t kSlotUnmapped = -1;

} // namespace

struct llama_moe_slot_runtime::impl {
    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
        uint8_t * uma_base = nullptr; // 非空表示 UMA 可直写该张量基址
    };

    struct slot_wait_ticket {
        int32_t  slot = -1;
        uint64_t gen  = 0;
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        bool uma_addressable = true;
        int prefill_bank_id = 0;
        int32_t window_start = 0;
        int32_t window_width = 0;
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;

        bool dec_pack_ok = false;
        bool dec_uma_addressable = true;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;

        uint64_t n_prefetch_published = 0;

        // 4 状态槽位生命周期与 LFU-Aging 元数据（受 mutex 保护）
        std::vector<int32_t>     slot_to_expert;
        std::vector<slot_status> slot_state;
        std::vector<uint64_t>    slot_gen;
        std::vector<uint64_t>    slot_pin_step;
        std::vector<uint8_t>     slot_static_pin;
        int32_t                  pinned_hot_count = 0;
        std::vector<uint32_t>    slot_freq;
        std::vector<uint64_t>    slot_age;
        std::vector<int32_t>     expert_to_slot;

        uint64_t age    = 0;
        uint64_t io_gen = 0;
        uint64_t seq    = 0;
        uint64_t watermark = 0; // 双水位单调序号：2*seq+1 (Wave-A 就绪), 2*seq+2 (Wave-B/全波次就绪)

        std::vector<slot_wait_ticket> wave_b_tickets;
        int64_t  wave_a_launch_ns    = 0;
        bool     csv_pending         = false;
        uint64_t csv_step            = 0;
        int64_t  csv_compute_pre_ns  = 0;
        int64_t  csv_plan_ns         = 0;
        int64_t  csv_wait_a_ns       = 0;
        int      csv_ready_hits      = 0;
        int      csv_inflight_joins  = 0;
        int      csv_sync_misses     = 0;

        // Prefill 尾部 64-token 滑动热度统计与每层独立 .dec 实时暂存种子，避免共享 Prefill 池跨层覆盖
        std::deque<std::vector<int32_t>> prefill_tail_tokens;
        std::vector<uint32_t>            prefill_tail_freq;
        std::vector<int32_t>             seeded_dec_experts;

        std::mutex              mutex;
        std::condition_variable ready_cv;
    };

    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
        int target_layer = -1;
    };

    struct expert_fd {
        int fd_buffered = -1;
        int fd_direct   = -1;
        size_t direct_align = 4096;
        size_t file_size    = 0;
        bool direct_failed  = false;
    };

    // 64 KiB 对齐的 Pinned Host 暂存池（仅 DiscreteStagedTransport 或显式回退路径分配；UMA-Direct 占 0 字节）
    struct pinned_stage_pool {
        static constexpr size_t kAlign = 65536;

        ggml_backend_buffer_ptr host_buf;
        void * fallback_raw = nullptr;
        uint8_t * aligned_base = nullptr;
        size_t slot_stride = 0;
        int n_slots = 0;
        bool is_pinned = false;
        std::mutex mtx;
        std::condition_variable cv;
        std::vector<int> free_list;

        static size_t align_up(size_t v, size_t a) {
            return (v + a - 1) & ~(a - 1);
        }

        void init(ggml_backend_dev_t stage_dev, size_t max_expert_bytes, int io_threads) {
            if (aligned_base || max_expert_bytes == 0) {
                return;
            }
            slot_stride = align_up(max_expert_bytes + 2 * kAlign, kAlign);
            n_slots = std::max(3 * std::max(1, io_threads) + 6, 16);
            const size_t total = slot_stride * (size_t) n_slots + kAlign;

            if (stage_dev) {
                if (ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(stage_dev)) {
                    if (ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, total)) {
                        void * base = ggml_backend_buffer_get_base(buf);
                        if (base) {
                            host_buf.reset(buf);
                            is_pinned = true;
                            aligned_base = (uint8_t *) align_up((uintptr_t) base, kAlign);
                        } else {
                            ggml_backend_buffer_free(buf);
                        }
                    }
                }
            }

            if (!aligned_base) {
#ifdef _WIN32
                fallback_raw = _aligned_malloc(total, kAlign);
#else
                if (posix_memalign(&fallback_raw, kAlign, total) != 0) {
                    fallback_raw = nullptr;
                }
#endif
                if (!fallback_raw) {
                    throw std::runtime_error("failed to allocate 64 KiB-aligned MoE staging buffer pool");
                }
                aligned_base = (uint8_t *) align_up((uintptr_t) fallback_raw, kAlign);
            }

            free_list.reserve((size_t) n_slots);
            for (int i = n_slots - 1; i >= 0; --i) {
                free_list.push_back(i);
            }
        }

        ~pinned_stage_pool() {
            if (fallback_raw) {
#ifdef _WIN32
                _aligned_free(fallback_raw);
#else
                std::free(fallback_raw);
#endif
                fallback_raw = nullptr;
            }
        }

        bool ready() const {
            return aligned_base != nullptr;
        }

        int acquire() {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return !free_list.empty(); });
            const int idx = free_list.back();
            free_list.pop_back();
            return idx;
        }

        void release(int idx) {
            if (idx < 0) {
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                free_list.push_back(idx);
            }
            cv.notify_one();
        }

        uint8_t * ptr_of(int idx) const {
            return aligned_base + (size_t) idx * slot_stride;
        }
    };

    struct expert_load_req {
        int32_t  layer       = -1;
        int32_t  expert      = -1;
        int32_t  slot        = -1;
        uint64_t gen         = 0;
        bool     window_mode = false;
        bool     urgent      = false;
    };

    struct expert_load_result {
        int32_t  layer    = -1;
        int32_t  expert   = -1;
        int32_t  slot     = -1;
        uint64_t gen      = 0;
        bool     ok       = false;
        int64_t  pread_ns = 0;
        int64_t  h2d_ns   = 0;
        size_t   bytes    = 0;
    };

    using load_complete_fn = std::function<void(const expert_load_result &)>;

    // ── MoeTransportBackend 窄层平台特化传输适配器 ──────────────────────────
    struct MoeTransportBackend {
        virtual ~MoeTransportBackend() = default;
        virtual const char * name() const = 0;
        virtual const char * stage_desc() const = 0;
        virtual bool is_uma_direct() const = 0;
        virtual void lock_slot_buffers(const std::vector<ggml_backend_buffer_t> & bufs) = 0;
        virtual bool copy_slot_to_slot(const layer_state & st, int32_t src_prefill_slot, int32_t dst_dec_slot) = 0;
        virtual void submit_load(const expert_load_req & req, load_complete_fn cb) = 0;
        virtual void drain() = 0;
        virtual size_t queue_depth() const = 0;
    };

    // 1. UmaDirectTransport（Apple Silicon Metal / Linux & Android Vulkan UMA / CPU Host）：
    //    0 暂存池、0 内存拷贝，常驻 worker 池将 F_NOCACHE / O_DIRECT preadv 直接散射进统一内存槽位。
    struct UmaDirectTransport final : public MoeTransportBackend {
        impl & owner;
        int n_workers = 1;
        mutable std::mutex q_mtx;
        std::condition_variable q_cv;
        std::condition_variable idle_cv;
        std::deque<std::pair<expert_load_req, load_complete_fn>> queue;
        size_t active_workers = 0;
        bool stop_flag = false;
        std::vector<std::thread> workers;

        explicit UmaDirectTransport(impl & o, int io_threads) :
            owner(o), n_workers(std::max(1, io_threads)) {
            workers.reserve((size_t) n_workers);
            for (int i = 0; i < n_workers; ++i) {
                workers.emplace_back([this]() { worker_loop(); });
            }
        }

        ~UmaDirectTransport() override {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                stop_flag = true;
            }
            q_cv.notify_all();
            for (auto & w : workers) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }

        const char * name() const override { return "uma-direct-preadv"; }
        const char * stage_desc() const override { return "none (0B zero-copy)"; }
        bool is_uma_direct() const override { return true; }

        void lock_slot_buffers(const std::vector<ggml_backend_buffer_t> & bufs) override {
#ifndef _WIN32
            if (!mlock_slots_enabled()) {
                return;
            }
            const long pg = sysconf(_SC_PAGESIZE);
            const size_t page_sz = pg > 0 ? (size_t) pg : 16384;
            size_t locked_bytes = 0;
            int locked_cnt = 0;
            bool warned = false;
            for (ggml_backend_buffer_t buf : bufs) {
                if (!buf || !ggml_backend_buffer_is_host_addressable(buf)) {
                    continue;
                }
                void * base = ggml_backend_buffer_get_base(buf);
                const size_t sz = ggml_backend_buffer_get_size(buf);
                if (!base || sz == 0) {
                    continue;
                }
                const uintptr_t addr = (uintptr_t) base;
                const uintptr_t aligned_lo = addr & ~(page_sz - 1);
                const size_t aligned_len = ((addr + sz - aligned_lo) + page_sz - 1) & ~(page_sz - 1);
                if (mlock((const void *) aligned_lo, aligned_len) == 0) {
                    locked_bytes += aligned_len;
                    locked_cnt++;
                } else if (!warned) {
                    warned = true;
                    moe_log("mlock: 锁定专家槽位池受限于系统 RLIMIT_MEMLOCK (%s)，继续以常驻虚拟页运行",
                            std::strerror(errno));
                }
            }
            if (locked_cnt > 0) {
                moe_log("mlock: 已物理锁定 %d 块 UMA 专家槽位缓冲区 (%.1f MiB, page=%zu B)",
                        locked_cnt, (double) locked_bytes / (1024.0 * 1024.0), page_sz);
            }
#else
            (void) bufs;
#endif
        }

        bool copy_slot_to_slot(const layer_state & st, int32_t src_prefill_slot, int32_t dst_dec_slot) override {
            if (st.bindings.size() != st.dec_bindings.size() || st.dec_bindings.empty()) {
                return false;
            }
            for (size_t i = 0; i < st.bindings.size(); ++i) {
                const auto & sb = st.bindings[i];
                const auto & db = st.dec_bindings[i];
                if (!sb.uma_base || !db.uma_base || !sb.entry || !db.entry ||
                    sb.entry->bytes_per_expert != db.entry->bytes_per_expert) {
                    return false;
                }
                const size_t len = sb.entry->bytes_per_expert;
                std::memcpy(db.uma_base + (size_t) dst_dec_slot * len,
                            sb.uma_base + (size_t) src_prefill_slot * len,
                            len);
            }
            return true;
        }

        void submit_load(const expert_load_req & req, load_complete_fn cb) override {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (req.urgent) {
                    queue.emplace_front(req, std::move(cb));
                } else {
                    queue.emplace_back(req, std::move(cb));
                }
            }
            q_cv.notify_one();
        }

        void drain() override {
            std::unique_lock<std::mutex> lk(q_mtx);
            idle_cv.wait(lk, [&] { return queue.empty() && active_workers == 0; });
        }

        size_t queue_depth() const override {
            std::lock_guard<std::mutex> lk(q_mtx);
            return queue.size() + active_workers;
        }

        void worker_loop() {
            for (;;) {
                expert_load_req req;
                load_complete_fn cb;
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&] { return stop_flag || !queue.empty(); });
                    if (stop_flag && queue.empty()) {
                        return;
                    }
                    req = queue.front().first;
                    cb  = std::move(queue.front().second);
                    queue.pop_front();
                    active_workers++;
                }

                expert_load_result res{};
                res.layer  = req.layer;
                res.expert = req.expert;
                res.slot   = req.slot;
                res.gen    = req.gen;
                try {
                    owner.exec_uma_direct_read(owner.layers[(size_t) req.layer], req.expert, req.slot,
                                               req.window_mode, res.pread_ns, res.bytes);
                    res.ok = true;
                } catch (const std::exception & e) {
                    moe_log("uma-direct 读取失败 layer=%d expert=%d slot=%d: %s",
                            (int) req.layer, (int) req.expert, (int) req.slot, e.what());
                    res.ok = false;
                } catch (...) {
                    res.ok = false;
                }

                if (cb) {
                    cb(res);
                }

                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    active_workers--;
                    if (queue.empty() && active_workers == 0) {
                        idle_cv.notify_all();
                    }
                }
            }
        }
    };

    // 2. DiscreteStagedTransport（NVIDIA CUDA 独显：RTX 4090 / Colab T4/L4/A100）：
    //    64 KiB 锁页暂存池 + 常驻 NVMe 读取线程池 + 独立异步 H2D DMA 上传线程，
    //    逐专家切分流水：reader 完成 e_j 的 pread 后立刻投递给 H2D 队列并并发读取 e_{j+1}。
    struct DiscreteStagedTransport final : public MoeTransportBackend {
        struct h2d_item {
            expert_load_req  req;
            load_complete_fn cb;
            int              stage_idx   = -1;
            size_t           aligned_off = 0;
            size_t           base_off    = 0;
            size_t           nbytes      = 0;
            int64_t          pread_ns    = 0;
            bool             read_ok     = false;
        };

        impl & owner;
        pinned_stage_pool stage_pool;
        int n_readers   = 1;
        int n_uploaders = 1;

        mutable std::mutex rd_mtx;
        std::condition_variable rd_cv;
        std::deque<std::pair<expert_load_req, load_complete_fn>> rd_queue;
        size_t active_readers = 0;

        mutable std::mutex h2d_mtx;
        std::condition_variable h2d_cv;
        std::condition_variable idle_cv;
        std::deque<h2d_item> h2d_queue;
        size_t active_uploaders = 0;

        std::atomic<size_t> in_flight_total{0};
        bool stop_readers   = false;
        bool stop_uploaders = false;

        std::vector<std::thread> readers;
        std::vector<std::thread> uploaders;

        DiscreteStagedTransport(impl & o, ggml_backend_dev_t stage_dev, size_t max_stride,
                                int io_threads, int h2d_threads) :
            owner(o),
            n_readers(std::max(1, io_threads)),
            n_uploaders(std::max(1, h2d_threads)) {
            stage_pool.init(stage_dev, std::max<size_t>(max_stride, 65536), n_readers);
            readers.reserve((size_t) n_readers);
            for (int i = 0; i < n_readers; ++i) {
                readers.emplace_back([this]() { reader_loop(); });
            }
            uploaders.reserve((size_t) n_uploaders);
            for (int i = 0; i < n_uploaders; ++i) {
                uploaders.emplace_back([this]() { uploader_loop(); });
            }
        }

        ~DiscreteStagedTransport() override {
            {
                std::lock_guard<std::mutex> lk(rd_mtx);
                stop_readers = true;
            }
            rd_cv.notify_all();
            for (auto & r : readers) {
                if (r.joinable()) {
                    r.join();
                }
            }
            {
                std::lock_guard<std::mutex> lk(h2d_mtx);
                stop_uploaders = true;
            }
            h2d_cv.notify_all();
            for (auto & u : uploaders) {
                if (u.joinable()) {
                    u.join();
                }
            }
        }

        const char * name() const override { return "discrete-staged-h2d-subpipe"; }
        const char * stage_desc() const override {
            return stage_pool.is_pinned ? "pinned-host-64k" : "aligned-host-64k";
        }
        bool is_uma_direct() const override { return false; }

        void lock_slot_buffers(const std::vector<ggml_backend_buffer_t> & bufs) override {
            (void) bufs; // 独立显存槽位常驻 GPU VRAM，Pinned 暂存池已由 CUDA Host 锁定
        }

        bool copy_slot_to_slot(const layer_state & st, int32_t src_prefill_slot, int32_t dst_dec_slot) override {
            if (st.bindings.size() != st.dec_bindings.size() || st.dec_bindings.empty() || !stage_pool.ready()) {
                return false;
            }
            const int sidx = stage_pool.acquire();
            uint8_t * bounce = stage_pool.ptr_of(sidx);
            bool ok = true;
            for (size_t i = 0; i < st.bindings.size(); ++i) {
                const auto & sb = st.bindings[i];
                const auto & db = st.dec_bindings[i];
                if (!sb.tensor || !db.tensor || !sb.entry || !db.entry ||
                    sb.entry->bytes_per_expert != db.entry->bytes_per_expert ||
                    sb.entry->bytes_per_expert > stage_pool.slot_stride) {
                    ok = false;
                    break;
                }
                const size_t len = sb.entry->bytes_per_expert;
                if (sb.uma_base && db.uma_base) {
                    std::memcpy(db.uma_base + (size_t) dst_dec_slot * len,
                                sb.uma_base + (size_t) src_prefill_slot * len,
                                len);
                } else {
                    ggml_backend_tensor_get(sb.tensor, bounce, (size_t) src_prefill_slot * len, len);
                    ggml_backend_tensor_set(db.tensor, bounce, (size_t) dst_dec_slot * len, len);
                }
            }
            stage_pool.release(sidx);
            return ok;
        }

        void submit_load(const expert_load_req & req, load_complete_fn cb) override {
            in_flight_total.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(rd_mtx);
                if (req.urgent) {
                    rd_queue.emplace_front(req, std::move(cb));
                } else {
                    rd_queue.emplace_back(req, std::move(cb));
                }
            }
            rd_cv.notify_one();
        }

        void drain() override {
            std::unique_lock<std::mutex> lk(h2d_mtx);
            idle_cv.wait(lk, [&] { return in_flight_total.load(std::memory_order_acquire) == 0; });
        }

        size_t queue_depth() const override {
            return in_flight_total.load(std::memory_order_relaxed);
        }

        void finish_one() {
            if (in_flight_total.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(h2d_mtx);
                idle_cv.notify_all();
            }
        }

        void reader_loop() {
            for (;;) {
                expert_load_req req;
                load_complete_fn cb;
                {
                    std::unique_lock<std::mutex> lk(rd_mtx);
                    rd_cv.wait(lk, [&] { return stop_readers || !rd_queue.empty(); });
                    if (stop_readers && rd_queue.empty()) {
                        return;
                    }
                    req = rd_queue.front().first;
                    cb  = std::move(rd_queue.front().second);
                    rd_queue.pop_front();
                    active_readers++;
                }

                const int sidx = stage_pool.acquire();
                h2d_item item{};
                item.req       = req;
                item.cb        = std::move(cb);
                item.stage_idx = sidx;

                try {
                    owner.exec_staged_pread_only(
                        owner.layers[(size_t) req.layer], req.expert, req.window_mode,
                        stage_pool.ptr_of(sidx), stage_pool.slot_stride,
                        item.aligned_off, item.base_off, item.nbytes, item.pread_ns);
                    item.read_ok = true;
                } catch (const std::exception & e) {
                    moe_log("discrete-staged pread 失败 layer=%d expert=%d: %s",
                            (int) req.layer, (int) req.expert, e.what());
                    item.read_ok = false;
                } catch (...) {
                    item.read_ok = false;
                }

                // 逐专家切分微流水：pread 一结束立刻把暂存块移交给 H2D 上传队列，reader 自身零等待继续读下一个专家
                {
                    std::lock_guard<std::mutex> lk(h2d_mtx);
                    if (req.urgent) {
                        h2d_queue.push_front(std::move(item));
                    } else {
                        h2d_queue.push_back(std::move(item));
                    }
                }
                h2d_cv.notify_one();

                {
                    std::lock_guard<std::mutex> lk(rd_mtx);
                    active_readers--;
                }
            }
        }

        void uploader_loop() {
            for (;;) {
                h2d_item item;
                {
                    std::unique_lock<std::mutex> lk(h2d_mtx);
                    h2d_cv.wait(lk, [&] { return stop_uploaders || !h2d_queue.empty(); });
                    if (stop_uploaders && h2d_queue.empty()) {
                        return;
                    }
                    item = std::move(h2d_queue.front());
                    h2d_queue.pop_front();
                    active_uploaders++;
                }

                expert_load_result res{};
                res.layer    = item.req.layer;
                res.expert   = item.req.expert;
                res.slot     = item.req.slot;
                res.gen      = item.req.gen;
                res.pread_ns = item.pread_ns;
                res.bytes    = item.nbytes;

                if (item.read_ok) {
                    try {
                        owner.exec_staged_h2d_only(
                            owner.layers[(size_t) item.req.layer], item.req.slot, item.req.window_mode,
                            stage_pool.ptr_of(item.stage_idx), item.aligned_off, item.base_off, res.h2d_ns);
                        res.ok = true;
                    } catch (const std::exception & e) {
                        moe_log("discrete-staged H2D 失败 layer=%d expert=%d slot=%d: %s",
                                (int) item.req.layer, (int) item.req.expert, (int) item.req.slot, e.what());
                        res.ok = false;
                    } catch (...) {
                        res.ok = false;
                    }
                }

                stage_pool.release(item.stage_idx);

                if (item.cb) {
                    item.cb(res);
                }

                {
                    std::lock_guard<std::mutex> lk(h2d_mtx);
                    active_uploaders--;
                }
                finish_one();
            }
        }
    };

    struct run_stats {
        int n          = 0;
        int experts    = 0;
        int max        = 0;
        int ok_n       = 0;
        int ok_ex      = 0;
        int scatter_n  = 0;
        int scatter_ex = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_used = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int inflight_join_sum = 0;
        int n_th = 0;
        int pack_layers = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
        run_stats runs;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  h2d_ns{0};
    };

    // 微秒级全阶段流水线探针（LLAMA_MOE_PROFILE_STAGES=1 / LLAMA_MOE_PROFILE_CSV）
    struct stage_profiler {
        bool enabled = false;
        FILE * csv_fp = nullptr;
        std::mutex csv_mtx;

        int64_t last_gpu_resume_ns = 0;

        std::atomic<uint64_t> decode_layers{0};
        std::atomic<int64_t>  compute_pre_ns{0};
        std::atomic<int64_t>  plan_ns{0};
        std::atomic<int64_t>  wait_a_ns{0};
        std::atomic<int64_t>  wave_a_ns{0};
        std::atomic<int64_t>  wait_b_ns{0};
        std::atomic<uint64_t> ready_hits{0};
        std::atomic<uint64_t> inflight_joins{0};
        std::atomic<uint64_t> sync_misses{0};
        std::atomic<uint64_t> pf_submitted{0};
        std::atomic<uint64_t> pf_published{0};
        std::atomic<uint64_t> pf_skipped{0};
        std::atomic<uint64_t> dup_reads{0};
        std::atomic<uint64_t> prefill_seeded{0};

        void init() {
            enabled = profile_stages_enabled();
            const char * csv_path = std::getenv("LLAMA_MOE_PROFILE_CSV");
            if (csv_path && *csv_path) {
                csv_fp = std::fopen(csv_path, "w");
                if (csv_fp) {
                    std::fprintf(csv_fp,
                        "step,layer,compute_pre_us,plan_us,wait_a_us,wave_a_us,wait_b_us,"
                        "ready_hits,inflight_joins,sync_misses,q_depth,majflt_decode\n");
                    std::fflush(csv_fp);
                    moe_log("profile-stages: CSV 明细输出至 %s", csv_path);
                } else {
                    moe_log("profile-stages: 无法创建 CSV 文件 %s (%s)", csv_path, std::strerror(errno));
                }
            }
            if (enabled) {
                moe_log("profile-stages: 微秒级流水线阶段探针已启用");
            }
        }

        void write_csv_row(uint64_t step, int layer,
                           int64_t cpre_ns, int64_t pl_ns, int64_t wa_ns, int64_t wva_ns, int64_t wb_ns,
                           int hits, int joins, int misses, size_t qd, uint64_t majflt) {
            if (!csv_fp) {
                return;
            }
            std::lock_guard<std::mutex> lk(csv_mtx);
            std::fprintf(csv_fp,
                "%llu,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%zu,%llu\n",
                (unsigned long long) step, layer,
                cpre_ns / 1e3, pl_ns / 1e3, wa_ns / 1e3, wva_ns / 1e3, wb_ns / 1e3,
                hits, joins, misses, qd, (unsigned long long) majflt);
        }

        void report(const char * transport_name, const io_stats & io, uint64_t steps, uint64_t majflt_dec) {
            if (csv_fp) {
                std::fflush(csv_fp);
                std::fclose(csv_fp);
                csv_fp = nullptr;
            }
            const uint64_t n_lay = decode_layers.load(std::memory_order_relaxed);
            if (!enabled || n_lay == 0) {
                return;
            }
            const double inv_l = 1.0 / (double) n_lay;
            const double inv_s = steps > 0 ? 1.0 / (double) steps : 0.0;
            const double cpre_us = (compute_pre_ns.load() / 1e3) * inv_l;
            const double plan_us = (plan_ns.load() / 1e3) * inv_l;
            const double wa_us   = (wait_a_ns.load() / 1e3) * inv_l;
            const double wva_us  = (wave_a_ns.load() / 1e3) * inv_l;
            const double wb_us   = (wait_b_ns.load() / 1e3) * inv_l;
            const double prd_ms  = (io.pread_ns.load() / 1e6) * inv_s;
            const double h2d_ms  = (io.h2d_ns.load() / 1e6) * inv_s;
            moe_log("prof-summary[%s]: steps=%llu layers=%llu | per-layer avg: compute_pre=%.1fus plan=%.1fus "
                    "wait_a=%.1fus wave_a=%.1fus wait_b=%.1fus | per-token io: pread_sum=%.2fms h2d_sum=%.2fms | "
                    "hits=%llu inflight_joins=%llu sync_miss=%llu pf_sub=%llu pf_pub=%llu "
                    "pfskip=%llu dup_reads=%llu seeded=%llu majflt_decode=%llu",
                    transport_name,
                    (unsigned long long) steps,
                    (unsigned long long) n_lay,
                    cpre_us, plan_us, wa_us, wva_us, wb_us,
                    prd_ms, h2d_ms,
                    (unsigned long long) ready_hits.load(),
                    (unsigned long long) inflight_joins.load(),
                    (unsigned long long) sync_misses.load(),
                    (unsigned long long) pf_submitted.load(),
                    (unsigned long long) pf_published.load(),
                    (unsigned long long) pf_skipped.load(),
                    (unsigned long long) dup_reads.load(),
                    (unsigned long long) prefill_seeded.load(),
                    (unsigned long long) majflt_dec);
        }
    };

    const llama_model & model;
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t commit_s = 0;
    int n_enabled = 0;
    int n_pack_ok = 0;
    bool shared_bank = false;
    int32_t decode_window   = 0;
    int32_t window_max_rows = 1;
    int32_t prefetch_slots  = 0;
    int32_t lookahead_depth = 0;
    bool    lookahead_on    = false;
    bool    prefetch_unified = true;
    int32_t matmul_split = 0;
    int32_t pin_hot_per_layer = 0;
    bool    was_window   = false;

    std::vector<int32_t> layer_width;
    std::vector<std::vector<int32_t>> predicted;
    std::mutex pred_mtx;

    std::atomic<bool> want_nocache{false};
    bool prefill_pingpong = false;
    int  prefill_bank_owner[2] = { -1, -1 };
    int last_moe_layer  = -1;
    int first_moe_layer = -1;
    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step    = 0;
    uint64_t majflt_at_decode_start = 0;
    std::atomic<uint64_t> majflt_decode_delta{0};

    ubatch_acc cur;
    run_stats  g_runs;

    std::vector<layer_state>  layers;
    std::vector<map_userdata> userdata;
    std::vector<map_userdata> lookahead_only_ud;

    ggml_tensor * lookahead_pending        = nullptr;
    int           lookahead_pending_target = -1;

    // predictor_state (_prev bank for minicpm5_moe)
    ggml_context_ptr        pred_ctx;
    ggml_backend_buffer_ptr pred_buf;
    ggml_tensor *           pred_state = nullptr;
    uint64_t                pred_step  = 0;

    std::unordered_map<std::string, expert_fd> fds;
    std::mutex fd_mutex;
    std::mutex io_mutex;
    io_stats   stats;
    stage_profiler prof;

    std::unique_ptr<MoeTransportBackend> transport;
    bool any_device_upload = false;
    ggml_backend_dev_t stage_dev = nullptr;

    std::atomic<uint64_t> io_bytes_all{0};
    std::atomic<uint64_t> io_calls_all{0};
    uint64_t last_io_bytes = 0;
    uint64_t last_io_calls = 0;

    std::atomic<int64_t> process_ns{0};
    std::atomic<int64_t> readids_ns{0};
    std::atomic<int64_t> install_ns{0};
    std::atomic<int64_t> writeids_ns{0};
    std::atomic<int64_t> unique_sum{0};

    std::vector<uint64_t> miss_per_layer;
    uint64_t miss_pos[16] = {};
    uint64_t miss_pos_steps = 0;
    uint64_t miss_per_layer_steps = 0;
    int64_t  last_process_ns = 0;
    uint64_t last_flush_idx  = 0;
    uint64_t last_pf_sub     = 0;
    uint64_t last_pf_pub     = 0;
    uint64_t last_joins      = 0;

    std::atomic<bool> parked{false};
    std::mutex park_mutex;

    FILE * sweep_fp = nullptr;
    std::vector<std::vector<int32_t>> sweep_pred;

    std::vector<std::vector<int32_t>> prewarm_table;
    bool prewarm_enabled = false;
    struct prewarm_place { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<prewarm_place> prewarm_placed;
    bool prewarm_ready = false;

    static double ms_of(int64_t ns) { return (double) ns / 1e6; }
    static double mib_of(size_t b)  { return (double) b / (1024.0 * 1024.0); }
    static double par_of(int64_t sum_ns, int64_t wall_ns) {
        return wall_ns > 0 ? (double) sum_ns / (double) wall_ns : 0.0;
    }

    static int read_sim_mode() {
        static const int m = [] {
            const char * d = std::getenv("LLAMA_MOE_DUMMY_READ");
            if (d && *d && *d != '0') return 1;
            const char * s = std::getenv("LLAMA_MOE_SKIP_READ");
            if (s && *s && *s != '0') return 2;
            return 0;
        }();
        return m;
    }

    static int read_sim_delay_us() {
        static const int d = [] {
            const char * s = std::getenv("LLAMA_MOE_READ_DELAY_US");
            return s ? std::atoi(s) : 0;
        }();
        return d;
    }

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        commit_s(model.moe_commit_span()),
        predicted(model.layers.size()),
        layers(model.layers.size()),
        userdata(model.layers.size()),
        lookahead_only_ud(model.layers.size()),
        miss_per_layer(model.layers.size(), 0) {

        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            bind(state, layer.ffn_gate_up_exps, n_slots);
            bind(state, layer.ffn_gate_exps,    n_slots);
            bind(state, layer.ffn_up_exps,      n_slots);
            bind(state, layer.ffn_down_exps,    n_slots);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            finalize_pack(state);
            init_layer_slot_tables(state, n_slots);
            state.prefill_tail_freq.assign((size_t) n_expert, 0);
            userdata[il]          = { nullptr, (int) il, -1 };
            lookahead_only_ud[il] = { nullptr, -1, (int) il };
            n_enabled++;
            if (first_moe_layer < 0) {
                first_moe_layer = (int) il;
            }
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
            for (const auto & b : state.bindings) {
                if (b.tensor && b.tensor->view_src) {
                    shared_bank = true;
                    break;
                }
            }
        }

        size_t stride0 = 0;
        size_t max_pack_stride = 0;
        for (auto & layer : layers) {
            if (!layer.enabled) {
                continue;
            }
            if (!layer.pack_ok) {
                throw std::runtime_error(
                    "MoE experts layer is not packed; SSD streaming requires gate/up/down contiguous per expert");
            }
            if (stride0 == 0 && layer.pack_bytes > 0) {
                stride0 = layer.pack_bytes;
            }
            max_pack_stride = std::max(max_pack_stride, layer.pack_stride);
            layer.uma_addressable = true;
            for (auto & b : layer.bindings) {
                ggml_backend_buffer_t buf = resolve_tensor_buffer(b.tensor);
                if (!buf) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' has no allocated backend buffer",
                        ggml_get_name(b.tensor)));
                }
                b.uma_base = resolve_uma_tensor_ptr(b.tensor);
                if (!b.uma_base) {
                    layer.uma_addressable = false;
                    any_device_upload = true;
                    if (!stage_dev) {
                        if (ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf)) {
                            stage_dev = ggml_backend_buft_get_device(buft);
                        }
                    }
                }
            }
        }

        init_lookahead_config();
        resolve_decode_window();

        {
            const char * e = std::getenv("LLAMA_MOE_MATMUL_SPLIT");
            matmul_split = e ? std::max(0, std::atoi(e)) : 0;
            if (matmul_split > 0) {
                moe_log("wave-a/b: 启用零回读同步置换 + 双水位门控（Wave-B 尾波宽度 K_B=%d, permute=%s）",
                        (int) matmul_split, permute_ready_enabled() ? "on" : "off");
            }
            const char * ph = std::getenv("LLAMA_MOE_PIN_HOT");
            pin_hot_per_layer = ph ? std::max(0, std::min(64, std::atoi(ph))) : 0;
            if (pin_hot_per_layer > 0) {
                moe_log("pin-hot: 每层静态常驻钉住最多 %d 个高频热专家（零驱逐保护）", (int) pin_hot_per_layer);
            }
        }

        if (decode_window > 0) {
            int n_dec = 0;
            int n_dec_pack_ok = 0;
            std::string fail;
            for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
                auto & state = layers[il];
                if (!state.enabled) {
                    continue;
                }
                const auto & layer = model.layers[il];
                const std::pair<ggml_tensor *, const char *> fam[4] = {
                    { layer.ffn_gate_up_exps_dec, "gate_up" },
                    { layer.ffn_gate_exps_dec,    "gate"    },
                    { layer.ffn_up_exps_dec,      "up"      },
                    { layer.ffn_down_exps_dec,    "down"    },
                };
                for (int k = 0; k < 4 && fail.empty(); ++k) {
                    if (!fam[k].first) {
                        continue;
                    }
                    try {
                        const int32_t expect = layer_width[il] > 0 ? layer_width[il]
                                                                   : decode_window + prefetch_slots;
                        bind(state, fam[k].first, expect, &state.dec_bindings);
                    } catch (const std::exception & e) {
                        ggml_tensor * t = fam[k].first;
                        fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu win=%d :: %s",
                                      il, fam[k].second, ggml_get_name(t),
                                      (long long) t->ne[2], ggml_nbytes(t),
                                      (int) decode_window, e.what());
                    }
                }
                if (fail.empty() && state.dec_bindings.empty()) {
                    fail = format("layer %zu has no decode tensors", il);
                }
                if (fail.empty()) {
                    state.dec_uma_addressable = true;
                    for (auto & b : state.dec_bindings) {
                        b.uma_base = resolve_uma_tensor_ptr(b.tensor);
                        if (!b.uma_base) {
                            state.dec_uma_addressable = false;
                            any_device_upload = true;
                            if (!stage_dev) {
                                if (ggml_backend_buffer_t buf = resolve_tensor_buffer(b.tensor)) {
                                    if (ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf)) {
                                        stage_dev = ggml_backend_buft_get_device(buft);
                                    }
                                }
                            }
                        }
                    }
                    finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                  state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
                    n_dec++;
                    n_dec_pack_ok += state.dec_pack_ok ? 1 : 0;
                }
            }
            if (!fail.empty()) {
                moe_log("decode-cache: 绑定失败，回退到共享 bank。原因: %s", fail.c_str());
                for (auto & st : layers) {
                    st.dec_bindings.clear();
                    st.dec_pack_order.clear();
                    st.dec_pack_ok = false;
                    st.window_start = 0;
                    st.window_width = 0;
                    if (st.enabled) {
                        init_layer_slot_tables(st, n_slots);
                    }
                }
                layer_width.assign(layers.size(), 0);
                decode_window = 0;
                prefetch_slots = 0;
                window_max_rows = 1;
            } else {
                moe_log("decode-cache: %d 层绑定 .dec 窗口（基础 c=%d + prefetch=%d slot，pack=%d/%d, policy=%s, seed=%d）",
                        n_dec, (int) decode_window, (int) prefetch_slots, n_dec_pack_ok, n_dec,
                        use_lfu_aging_policy() ? "LFU-Aging" : "LRU", prefill_seed_limit());
            }
        }

        for (const auto & layer : layers) {
            if (layer.enabled && layer.dec_pack_ok) {
                max_pack_stride = std::max(max_pack_stride, layer.dec_pack_stride);
            }
        }

        // 选择平台特化传输后端：
        // - LLAMA_MOE_TRANSPORT=staged 可在 UMA 机器上强制演练独显 Pinned Stage + Async H2D 微流水路径；
        // - 默认 auto：所有槽位均具备 UMA 宿主直写指针时启用 UmaDirectTransport，否则启用 DiscreteStagedTransport。
        const char * tr_env = std::getenv("LLAMA_MOE_TRANSPORT");
        const bool force_staged = tr_env && (std::strcmp(tr_env, "staged") == 0 || std::strcmp(tr_env, "discrete") == 0);
        const bool use_staged   = any_device_upload || force_staged;

        if (use_staged) {
            transport = std::make_unique<DiscreteStagedTransport>(
                *this, stage_dev, max_pack_stride, les_io_threads(), les_h2d_threads());
        } else {
            transport = std::make_unique<UmaDirectTransport>(*this, les_io_threads());
        }

        if (n_enabled > 0) {
            transport->lock_slot_buffers(expert_buffers());
        }

        prof.init();

        {
            bool pp_ok = shared_bank && (n_enabled >= 2) && (n_slots >= n_expert);
            int prev_b = -1;
            for (size_t il = 0; il < layers.size() && pp_ok; ++il) {
                if (!layers[il].enabled || layers[il].bindings.empty()) {
                    continue;
                }
                const int b = (layers[il].bindings[0].tensor && layers[il].bindings[0].tensor->view_offs > 0) ? 1 : 0;
                layers[il].prefill_bank_id = b;
                if (b == prev_b) {
                    pp_ok = false;
                }
                prev_b = b;
            }
            prefill_pingpong = pp_ok;
        }

        moe_log("init pack=%s layers=%d/%d bank=%d shared=%s(pingpong=%s) experts=%d io_threads=%d commit_span=%d "
                "lookahead=%s(depth=%d) stride0=%zu transport=%s stage=%s park_window=%s",
            n_pack_ok == n_enabled && n_enabled > 0 ? "on" : (n_pack_ok > 0 ? "partial" : "off"),
            n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
            prefill_pingpong ? "on" : "off",
            (int) n_expert, les_io_threads(), (int) commit_s,
            lookahead_on ? "on" : "off", (int) lookahead_depth, stride0,
            transport->name(), transport->stage_desc(),
            park_window_enabled() ? "on" : "off");

        sweep_init();
        prewarm_init();
        if (prefill_pingpong && lookahead_on && prefill_seed_limit() > 0 && first_moe_layer >= 0) {
            submit_prefill_layer_prefetch(first_moe_layer);
            transport->drain();
        }
    }

    ~impl() {
        const std::string tr_name = transport
            ? transport->name()
            : (any_device_upload ? "discrete-staged-h2d-subpipe" : "uma-direct-preadv");
        if (transport) {
            transport->drain();
            log_io("final");
            transport.reset();
        } else {
            log_io("final");
        }
        const uint64_t maj_dec = majflt_decode_delta.load(std::memory_order_relaxed);
        prof.report(tr_name.c_str(), stats, n_decode_step, maj_dec);
        report_merge();
        if (sweep_fp) {
            std::fclose(sweep_fp);
            sweep_fp = nullptr;
        }
        std::lock_guard<std::mutex> lk(fd_mutex);
        for (auto & kv : fds) {
            if (kv.second.fd_direct >= 0 && kv.second.fd_direct != kv.second.fd_buffered) {
                close(kv.second.fd_direct);
            }
            if (kv.second.fd_buffered >= 0) {
                close(kv.second.fd_buffered);
            }
        }
        fds.clear();
    }

    static void init_layer_slot_tables(layer_state & st, int32_t cap) {
        const size_t n = (size_t) std::max<int32_t>(1, cap);
        st.slot_to_expert.assign(n, kSlotUnmapped);
        st.slot_state.assign(n, slot_status::kFree);
        st.slot_gen.assign(n, 0);
        st.slot_pin_step.assign(n, 0);
        st.slot_static_pin.assign(n, 0);
        st.pinned_hot_count = 0;
        st.slot_freq.assign(n, 0);
        st.slot_age.assign(n, 0);
        if (!st.expert_to_slot.empty()) {
            std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotUnmapped);
        }
        st.wave_b_tickets.clear();
    }

    void ensure_layer_slot_capacity(layer_state & st, int32_t cap) {
        if ((int32_t) st.expert_to_slot.size() != n_expert) {
            st.expert_to_slot.assign((size_t) n_expert, kSlotUnmapped);
        }
        if ((size_t) cap > st.slot_to_expert.size()) {
            const size_t n = (size_t) cap;
            st.slot_to_expert.resize(n, kSlotUnmapped);
            st.slot_state.resize(n, slot_status::kFree);
            st.slot_gen.resize(n, 0);
            st.slot_pin_step.resize(n, 0);
            st.slot_static_pin.resize(n, 0);
            st.slot_freq.resize(n, 0);
            st.slot_age.resize(n, 0);
        }
    }

    static void clear_layer_cache_locked(layer_state & st) {
        std::fill(st.slot_to_expert.begin(), st.slot_to_expert.end(), kSlotUnmapped);
        std::fill(st.slot_state.begin(), st.slot_state.end(), slot_status::kFree);
        std::fill(st.slot_pin_step.begin(), st.slot_pin_step.end(), 0);
        std::fill(st.slot_static_pin.begin(), st.slot_static_pin.end(), 0);
        st.pinned_hot_count = 0;
        std::fill(st.slot_freq.begin(), st.slot_freq.end(), 0);
        std::fill(st.slot_age.begin(), st.slot_age.end(), 0);
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotUnmapped);
        st.wave_b_tickets.clear();
        st.io_gen++;
    }

    void init_lookahead_config() {
        static constexpr int32_t kMaxDepth = 16;
        if (commit_s > 0) {
            // Commit-S 模式下前瞻深度恒等于模型实际激活专家数 k = n_expert_used（0% 冗余预取）
            lookahead_depth = std::max<int32_t>(1, std::min<int32_t>((int32_t) model.hparams.n_expert_used, kMaxDepth));
            lookahead_on    = true;
            return;
        }
        const char * on = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
        const char * d  = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH");
        const char * legacy_short = std::getenv("LLAMA_MOE_LOOKAHEAD");
        const bool explicitly_off = (on && on[0] == '0') ||
                                    (!on && !d && legacy_short && legacy_short[0] == '0');
        int32_t want = 0;
        if (!explicitly_off) {
            want = 8;
            if (d && *d) {
                want = std::max(0, std::min<int>(std::atoi(d), kMaxDepth));
            } else if (legacy_short && *legacy_short) {
                want = std::max(0, std::min<int>(std::atoi(legacy_short), kMaxDepth));
            }
        }
        if (want > 0 && n_slots > 0 && decode_window == 0 && model.moe_decode_window() == 0 && n_slots < 2 * want + 8) {
            want = 0;
        }
        lookahead_depth = want;
        lookahead_on    = want > 0;
    }

    void set_lookahead_depth(int want) {
        if (transport) {
            transport->drain();
        }
        if (commit_s > 0) {
            return; // Commit-S 深度锁定为 n_expert_used
        }
        want = std::max(0, std::min(want, 16));
        lookahead_depth = want;
        lookahead_on    = want > 0;
    }

    void bind(layer_state & state, ggml_tensor * tensor, int32_t expected_slots,
              std::vector<binding> * dst = nullptr) {
        if (!tensor) {
            return;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing MoE experts entry for '%s'", ggml_get_name(tensor)));
        }
        if (tensor->ne[2] != expected_slots) {
            throw std::runtime_error(format(
                "MoE slot tensor '%s' has %lld slots, expected %d",
                ggml_get_name(tensor), (long long) tensor->ne[2], (int) expected_slots));
        }
        if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) expected_slots) {
            throw std::runtime_error(format("MoE slot tensor '%s' byte size mismatch", ggml_get_name(tensor)));
        }
        (dst ? *dst : state.bindings).push_back({ tensor, entry, resolve_uma_tensor_ptr(tensor) });
        if ((int32_t) state.expert_to_slot.size() != n_expert) {
            state.expert_to_slot.assign((size_t) n_expert, kSlotUnmapped);
        }
    }

    static void finalize_pack(const std::vector<binding> & bindings,
                              std::vector<size_t> & order,
                              bool & ok, size_t & base, size_t & stride, std::string & path) {
        ok = false;
        order.clear();
        if (bindings.empty()) {
            return;
        }
        order.resize(bindings.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });

        const auto * first = bindings[order[0]].entry;
        if (first->expert_stride == 0) {
            return;
        }
        size_t cursor = first->offset;
        for (size_t idx : order) {
            const auto * e = bindings[idx].entry;
            if (e->path != first->path || e->expert_stride != first->expert_stride || e->offset != cursor) {
                return;
            }
            cursor += e->bytes_per_expert;
        }
        if (cursor - first->offset != first->expert_stride) {
            return;
        }
        ok     = true;
        base   = first->offset;
        stride = first->expert_stride;
        path   = first->path;
    }

    static void finalize_pack(layer_state & state) {
        finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                      state.pack_base, state.pack_stride, state.pack_path);
        state.pack_bytes = state.pack_stride;
    }

    void resolve_decode_window() {
        const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
        if (!s || !*s || !shared_bank) {
            return;
        }
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            return;
        }
        decode_window  = want;
        prefetch_slots = std::max<int32_t>(0, model.moe_prefetch_slots());
        if (commit_s == 0 && (lookahead_on ? lookahead_depth : 0) != prefetch_slots) {
            lookahead_depth = prefetch_slots;
            lookahead_on    = prefetch_slots > 0;
        }
        {
            const char * u = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
            prefetch_unified = !(u && *u && *u == '0');
        }

        const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
        layer_width.assign(layers.size(), 0);
        size_t moe_index = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            const int32_t c_il = moe_index < per_layer_c.size() ? per_layer_c[moe_index] : decode_window;
            const int32_t w = c_il + prefetch_slots;
            st.window_start = 0;
            st.window_width = w;
            layer_width[il] = w;
            ensure_layer_slot_capacity(st, std::max(n_slots, w));
            ++moe_index;
        }

        const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
        const int32_t rows_want = std::max(1, rows_env && *rows_env ? std::atoi(rows_env) : 1);
        int32_t cache_min = 0;
        for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
            if (!layers[il].enabled || layer_width[il] <= 0) {
                continue;
            }
            const int32_t usable = layer_width[il] - (prefetch_unified ? 0 : prefetch_slots);
            if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                cache_min = usable;
            }
        }
        if (cache_min <= 0) {
            cache_min = decode_window;
        }
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        int32_t rows = rows_want;
        while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
            rows--;
        }
        window_max_rows = rows;
    }

    static int nocache_mode() {
        static const int m = [] {
            const char * e = std::getenv("LLAMA_MOE_F_NOCACHE");
            if (!e || !*e || std::strcmp(e, "0") == 0) {
                return 0;
            }
            return std::strcmp(e, "auto") == 0 ? -1 : 1;
        }();
        return m;
    }

    bool experts_nocache_desired() const {
        const char * e = std::getenv("LLAMA_MOE_F_NOCACHE");
        if (e && *e) {
            const int m = nocache_mode();
            return m < 0 ? want_nocache.load(std::memory_order_relaxed) : m != 0;
        }
        return model.use_direct_io();
    }

    void apply_experts_nocache(bool on) {
#if defined(F_NOCACHE) && !defined(_WIN32)
        std::lock_guard<std::mutex> lock(fd_mutex);
        for (const auto & kv : fds) {
            if (kv.second.fd_buffered >= 0 && fcntl(kv.second.fd_buffered, F_NOCACHE, on ? 1 : 0) != 0) {
                moe_log("F_NOCACHE 切换失败: %s", std::strerror(errno));
            }
        }
#else
        (void) on;
#endif
    }

    static size_t sanitize_direct_align(size_t raw_blksize) {
        size_t a = 4096;
        while (a < raw_blksize && a < pinned_stage_pool::kAlign) {
            a <<= 1;
        }
        return a;
    }

    void resolve_expert_fd(const std::string & path, bool want_direct,
                           int & out_fd, int & out_fallback_fd,
                           bool & out_is_direct, size_t & out_align) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        auto & entry = fds[path];
        if (entry.fd_buffered < 0) {
#ifdef _WIN32
            const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
            if (fd >= 0) {
                struct _stat64 st = {};
                if (_fstat64(fd, &st) == 0 && st.st_size > 0) {
                    entry.file_size = (size_t) st.st_size;
                }
            }
#else
            const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
#ifdef F_NOCACHE
                if (experts_nocache_desired() && fcntl(fd, F_NOCACHE, 1) != 0) {
                    moe_log("F_NOCACHE 设置失败: %s", std::strerror(errno));
                }
#endif
                struct stat st = {};
                if (fstat(fd, &st) == 0) {
                    if (st.st_size > 0) {
                        entry.file_size = (size_t) st.st_size;
                    }
                    if (st.st_blksize > 0) {
                        entry.direct_align = sanitize_direct_align((size_t) st.st_blksize);
                    }
                }
            }
#endif
            if (fd < 0) {
                fds.erase(path);
                throw std::runtime_error(format(
                    "failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
            }
            entry.fd_buffered = fd;
        }

        out_fallback_fd = entry.fd_buffered;
        out_align       = entry.direct_align;
        out_is_direct   = false;
        out_fd          = entry.fd_buffered;

#if defined(__linux__) && defined(O_DIRECT)
        if (want_direct && !entry.direct_failed) {
            if (entry.fd_direct < 0) {
                const int dfd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
                if (dfd < 0) {
                    entry.direct_failed = true;
                    moe_log("O_DIRECT 打开 '%s' 失败 (%s)，回退至 buffered pread",
                            path.c_str(), std::strerror(errno));
                } else {
                    entry.fd_direct = dfd;
                    moe_log("O_DIRECT 已启用: '%s' (align=%zu)", path.c_str(), entry.direct_align);
                }
            }
            if (entry.fd_direct >= 0) {
                out_fd        = entry.fd_direct;
                out_is_direct = true;
            }
        }
#else
        (void) want_direct;
#endif
    }

    bool readv_span(int fd, size_t offset, struct iovec * iov, int niov, bool allow_direct_fallback = false) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);

        auto & arb = llama_ssd_io_arbiter::instance();
        const size_t slice_lim = arb.edf_enabled() ? arb.moe_slice_bytes() : 0;

        size_t done = 0;
        while (done < total) {
            arb.yield_or_help_p0();
            struct iovec cur_iov[8];
            int cn = 0;
            size_t skip = done;
            // 按需动态 EDF 切片：仅当 P0 高优队列在途非空时切分大块 P1 读以消除 HoL 阻塞；P0 空闲时零额外系统调用满跨度直读
            const size_t active_slice = (slice_lim > 0 && arb.p0_pending() > 0) ? slice_lim : 0;
            size_t budget = active_slice > 0 ? active_slice : (total - done);
            for (int i = 0; i < niov && budget > 0; ++i) {
                if (skip >= iov[i].iov_len) {
                    skip -= iov[i].iov_len;
                    continue;
                }
                const size_t avail = iov[i].iov_len - skip;
                const size_t take  = std::min(avail, budget);
                cur_iov[cn].iov_base = (uint8_t *) iov[i].iov_base + skip;
                cur_iov[cn].iov_len  = take;
                budget -= take;
                skip = 0;
                cn++;
            }
            arb.on_p1_slice();
#ifdef _WIN32
            std::lock_guard<std::mutex> lock(io_mutex);
            if (_lseeki64(fd, (int64_t) (offset + done), SEEK_SET) < 0) {
                throw std::runtime_error("failed to seek MoE experts");
            }
            const ssize_t result = _read(fd, cur_iov[0].iov_base, (unsigned int) cur_iov[0].iov_len);
#else
            const ssize_t result = preadv(fd, cur_iov, cn, (off_t) (offset + done));
#endif
            if (result < 0 && errno == EINTR) {
                continue;
            }
            if (result <= 0) {
                if (allow_direct_fallback && result < 0 && (errno == EINVAL || errno == EIO || errno == EOPNOTSUPP)) {
                    return false;
                }
                throw std::runtime_error(format(
                    "failed to preadv MoE experts at offset %zu: %s", offset + done, std::strerror(errno)));
            }
            done += (size_t) result;
        }
        return true;
    }

    void pread_staged_span(const std::string & path, int fd, int fallback_fd, bool is_direct,
                           size_t offset, uint8_t * dst, size_t request_len, size_t required_len,
                           size_t logical_bytes) {
        io_bytes_all.fetch_add(logical_bytes, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);

        auto & arb = llama_ssd_io_arbiter::instance();
        const size_t slice_lim = arb.edf_enabled() ? arb.moe_slice_bytes() : 0;

        auto do_pread = [&](int active_fd, size_t target_len, size_t must_have, bool allow_fallback) -> bool {
            size_t done = 0;
            while (done < target_len) {
                arb.yield_or_help_p0();
                const size_t active_slice = (slice_lim > 0 && arb.p0_pending() > 0) ? slice_lim : 0;
                const size_t chunk = (active_slice > 0) ? std::min(target_len - done, active_slice) : (target_len - done);
                arb.on_p1_slice();
#ifdef _WIN32
                std::lock_guard<std::mutex> lock(io_mutex);
                if (_lseeki64(active_fd, (int64_t) (offset + done), SEEK_SET) < 0) {
                    throw std::runtime_error("failed to seek MoE experts");
                }
                const ssize_t result = _read(active_fd, dst + done, (unsigned int) chunk);
#else
                const ssize_t result = pread(active_fd, dst + done, chunk, (off_t) (offset + done));
#endif
                if (result < 0 && errno == EINTR) {
                    continue;
                }
                if (result < 0) {
                    if (allow_fallback && (errno == EINVAL || errno == EIO || errno == EOPNOTSUPP)) {
                        return false;
                    }
                    throw std::runtime_error(format(
                        "failed to pread MoE experts '%s' at offset %zu: %s",
                        path.c_str(), offset + done, std::strerror(errno)));
                }
                if (result == 0) {
                    if (done >= must_have) {
                        return true;
                    }
                    if (allow_fallback) {
                        return false;
                    }
                    throw std::runtime_error(format(
                        "unexpected EOF reading MoE experts '%s' at offset %zu", path.c_str(), offset + done));
                }
                done += (size_t) result;
                if (allow_fallback && (done & 4095) != 0 && done >= must_have) {
                    return true;
                }
            }
            return true;
        };

        if (is_direct) {
            if (!do_pread(fd, request_len, required_len, true)) {
                do_pread(fallback_fd, required_len, required_len, false);
            }
            return;
        }
        do_pread(fd, required_len, required_len, false);
    }

    // ── UMA-Direct 零拷贝直写实现（支持 macOS F_NOCACHE 与对齐的 Linux/Android O_DIRECT）──
    void exec_uma_direct_read(const layer_state & state, int32_t expert, int32_t slot,
                              bool window_mode, int64_t & out_pread_ns, size_t & out_bytes) {
        const int sim = read_sim_mode();
        const auto & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const auto & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const auto & path     = window_mode ? state.dec_pack_path  : state.pack_path;
        const size_t base     = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride   = window_mode ? state.dec_pack_stride : state.pack_stride;

        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count");
        }

        size_t nbytes = 0;
        size_t max_exp = 0;
        size_t span_rel_end = 0;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            const size_t fam_rel = b.entry->offset - base;
            const size_t fam_len = b.entry->bytes_per_expert;
            nbytes += fam_len;
            max_exp = std::max(max_exp, fam_len);
            span_rel_end = std::max(span_rel_end, fam_rel + fam_len);
        }
        out_bytes = nbytes;

        if (sim == 2) {
            out_pread_ns = 0;
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (const int delay_us = read_sim_delay_us(); delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        int fd = -1;
        int fallback_fd = -1;
        bool is_direct = false;
        size_t direct_align = 4096;
        resolve_expert_fd(path, experts_nocache_desired(), fd, fallback_fd, is_direct, direct_align);
        const size_t offset = base + (size_t) expert * stride;

        struct iovec iov[8];
        bool iov_direct_aligned = ((offset & (direct_align - 1)) == 0);

        if (sim == 1) {
            thread_local std::vector<uint8_t> scratch;
            if (scratch.size() < max_exp + pinned_stage_pool::kAlign) {
                scratch.resize(max_exp + pinned_stage_pool::kAlign);
            }
            uint8_t * aligned_scratch = (uint8_t *) pinned_stage_pool::align_up(
                (uintptr_t) scratch.data(), direct_align);
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = aligned_scratch;
                iov[i].iov_len  = b.entry->bytes_per_expert;
                if ((iov[i].iov_len & (direct_align - 1)) != 0) {
                    iov_direct_aligned = false;
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                if (!b.uma_base) {
                    throw std::runtime_error("UmaDirectTransport requires host-writable UMA slot pointer");
                }
                uint8_t * dst_ptr = b.uma_base + (size_t) slot * b.entry->bytes_per_expert;
                iov[i].iov_base = dst_ptr;
                iov[i].iov_len  = b.entry->bytes_per_expert;
                if ((((uintptr_t) dst_ptr) & (direct_align - 1)) != 0 ||
                    (iov[i].iov_len & (direct_align - 1)) != 0) {
                    iov_direct_aligned = false;
                }
            }
        }

        const int64_t t0 = now_ns();
        if (!is_direct || iov_direct_aligned) {
            if (!readv_span(fd, offset, iov, n, is_direct)) {
                readv_span(fallback_fd, offset, iov, n, false);
            }
        } else {
            // Linux O_DIRECT 但遇到未对齐 32B GGUF 旧文件的轻量级线程局部对齐跳板（无需全局锁页池）
            const size_t span_end     = offset + span_rel_end;
            const size_t aligned_off  = offset & ~(direct_align - 1);
            const size_t required_len = span_end - aligned_off;
            const size_t request_len  = pinned_stage_pool::align_up(required_len, direct_align);
            thread_local std::vector<uint8_t> bounce_vec;
            if (bounce_vec.size() < request_len + pinned_stage_pool::kAlign) {
                bounce_vec.resize(request_len + pinned_stage_pool::kAlign);
            }
            uint8_t * bounce = (uint8_t *) pinned_stage_pool::align_up(
                (uintptr_t) bounce_vec.data(), pinned_stage_pool::kAlign);
            pread_staged_span(path, fd, fallback_fd, true, aligned_off, bounce, request_len, required_len, nbytes);
            if (sim == 0) {
                const uint8_t * expert_src = bounce + (offset - aligned_off);
                for (int i = 0; i < n; ++i) {
                    const binding & b = bindings[order[(size_t) i]];
                    const size_t fam_rel = b.entry->offset - base;
                    const size_t fam_len = b.entry->bytes_per_expert;
                    std::memcpy(b.uma_base + (size_t) slot * fam_len, expert_src + fam_rel, fam_len);
                }
            }
        }
        out_pread_ns = now_ns() - t0;
        stats.pread_ns.fetch_add(out_pread_ns, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
    }

    // ── Discrete-Staged 阶段 1：仅做对齐 NVMe pread 进锁页暂存块 ─────────────
    void exec_staged_pread_only(const layer_state & state, int32_t expert, bool window_mode,
                                uint8_t * stage_ptr, size_t stage_cap,
                                size_t & out_aligned_off, size_t & out_base_off,
                                size_t & out_nbytes, int64_t & out_pread_ns) {
        const int sim = read_sim_mode();
        const auto & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const auto & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const auto & path     = window_mode ? state.dec_pack_path  : state.pack_path;
        const size_t base     = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride   = window_mode ? state.dec_pack_stride : state.pack_stride;

        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count");
        }

        size_t nbytes = 0;
        size_t span_rel_end = 0;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            const size_t fam_rel = b.entry->offset - base;
            const size_t fam_len = b.entry->bytes_per_expert;
            nbytes += fam_len;
            span_rel_end = std::max(span_rel_end, fam_rel + fam_len);
        }
        out_nbytes = nbytes;

        const size_t offset = base + (size_t) expert * stride;
        out_base_off = offset;

        if (sim == 2) {
            out_aligned_off = offset;
            out_pread_ns    = 0;
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (const int delay_us = read_sim_delay_us(); delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        int fd = -1;
        int fallback_fd = -1;
        bool is_direct = false;
        size_t direct_align = 4096;
        resolve_expert_fd(path, experts_nocache_desired(), fd, fallback_fd, is_direct, direct_align);

        const size_t span_end     = offset + span_rel_end;
        const size_t aligned_off  = is_direct ? (offset & ~(direct_align - 1)) : offset;
        const size_t required_len = span_end - aligned_off;
        const size_t request_len  = is_direct
            ? pinned_stage_pool::align_up(required_len, direct_align)
            : required_len;
        if (request_len > stage_cap) {
            throw std::runtime_error(format(
                "MoE staging slot capacity %zu smaller than required read %zu", stage_cap, request_len));
        }
        out_aligned_off = aligned_off;

        const int64_t t0 = now_ns();
        pread_staged_span(path, fd, fallback_fd, is_direct, aligned_off, stage_ptr, request_len, required_len, nbytes);
        out_pread_ns = now_ns() - t0;
        stats.pread_ns.fetch_add(out_pread_ns, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
    }

    // ── Discrete-Staged 阶段 2：独立 H2D 上传线程从锁页暂存块 DMA 至 GPU 显存 ──
    void exec_staged_h2d_only(const layer_state & state, int32_t slot, bool window_mode,
                              const uint8_t * stage_ptr, size_t aligned_off, size_t base_off,
                              int64_t & out_h2d_ns) {
        if (read_sim_mode() != 0) {
            out_h2d_ns = 0;
            return;
        }
        const auto & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const auto & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const size_t base     = window_mode ? state.dec_pack_base   : state.pack_base;
        const int n = (int) order.size();

        const uint8_t * expert_src = stage_ptr + (base_off - aligned_off);
        const int64_t t0 = now_ns();
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            const size_t fam_rel = b.entry->offset - base;
            const size_t fam_len = b.entry->bytes_per_expert;
            const uint8_t * fam_src = expert_src + fam_rel;
            if (b.uma_base) {
                std::memcpy(b.uma_base + (size_t) slot * fam_len, fam_src, fam_len);
            } else {
                ggml_backend_tensor_set(b.tensor, fam_src, (size_t) slot * fam_len, fam_len);
            }
        }
        out_h2d_ns = now_ns() - t0;
        stats.h2d_ns.fetch_add(out_h2d_ns, std::memory_order_relaxed);
    }

    // ── MoeSlotCore 4 状态回调：I/O（含 H2D）完成后把槽位提升为 kReady 并唤醒双水位等待者 ──
    void on_expert_io_complete(const expert_load_result & res, bool from_prefetch) {
        if (res.layer < 0 || res.layer >= (int32_t) layers.size()) {
            return;
        }
        auto & st = layers[(size_t) res.layer];
        {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (res.slot >= 0 && res.slot < (int32_t) st.slot_to_expert.size() &&
                st.slot_gen[(size_t) res.slot] == res.gen &&
                st.slot_to_expert[(size_t) res.slot] == res.expert) {
                if (res.ok) {
                    st.slot_state[(size_t) res.slot] = slot_status::kReady;
                    if (from_prefetch) {
                        st.n_prefetch_published++;
                        prof.pf_published.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    st.slot_to_expert[(size_t) res.slot] = kSlotUnmapped;
                    st.slot_state[(size_t) res.slot]     = slot_status::kFree;
                    if (res.expert >= 0 && res.expert < n_expert &&
                        st.expert_to_slot[(size_t) res.expert] == res.slot) {
                        st.expert_to_slot[(size_t) res.expert] = kSlotUnmapped;
                    }
                }
            }
        }
        st.ready_cv.notify_all();
    }

    // LFU-Aging 周期性指数衰减（仅在每 decay_interval 步的第一个 MoE 层执行，平摊开销 < 1 us）
    void maybe_decay_lfu_locked(layer_state & st, int32_t hi) {
        if (!use_lfu_aging_policy()) {
            return;
        }
        const int32_t cap = std::min<int32_t>(hi, (int32_t) st.slot_freq.size());
        for (int32_t s = 0; s < cap; ++s) {
            if (st.slot_state[(size_t) s] != slot_status::kFree) {
                st.slot_freq[(size_t) s] = std::max<uint32_t>(1, (st.slot_freq[(size_t) s] * 7u) >> 3);
            }
        }
    }

    // 统一槽位分配器（需已持 st.mutex）：支持 LFU-Aging + 预约代数保护 + 在途槽位安全避让
    int32_t allocate_slot_locked(std::unique_lock<std::mutex> & lk,
                                 layer_state & st,
                                 int32_t alloc_lo, int32_t alloc_hi,
                                 uint64_t cur_pin_floor,
                                 const std::vector<uint8_t> * requested,
                                 const std::vector<uint8_t> * keep,
                                 bool allow_wait_inflight) {
        for (int32_t cand = alloc_lo; cand < alloc_hi; ++cand) {
            if (st.slot_state[(size_t) cand] == slot_status::kFree) {
                return cand;
            }
        }

        const bool use_lfu = use_lfu_aging_policy();
        auto pick_victim = [&](bool respect_keep_and_pin) -> int32_t {
            int32_t best = -1;
            uint32_t best_freq = UINT32_MAX;
            uint64_t best_age  = UINT64_MAX;
            for (int32_t cand = alloc_lo; cand < alloc_hi; ++cand) {
                if (st.slot_state[(size_t) cand] != slot_status::kReady) {
                    continue; // 严禁驱逐正在 DMA 写入的 kInFlight 槽位
                }
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident >= 0 && requested && (size_t) resident < requested->size() &&
                    (*requested)[(size_t) resident]) {
                    continue;
                }
                if (respect_keep_and_pin) {
                    if ((size_t) cand < st.slot_static_pin.size() && st.slot_static_pin[(size_t) cand]) {
                        continue; // 常驻小头高频热专家静态钉住保护
                    }
                    if (st.slot_pin_step[(size_t) cand] >= cur_pin_floor) {
                        continue;
                    }
                    if (resident >= 0 && keep && (size_t) resident < keep->size() &&
                        (*keep)[(size_t) resident]) {
                        continue;
                    }
                }
                const uint32_t f = use_lfu ? st.slot_freq[(size_t) cand] : 0;
                const uint64_t a = st.slot_age[(size_t) cand];
                if (best < 0 || f < best_freq || (f == best_freq && a < best_age)) {
                    best      = cand;
                    best_freq = f;
                    best_age  = a;
                }
            }
            return best;
        };

        int32_t slot = pick_victim(true);
        if (slot >= 0) {
            return slot;
        }
        slot = pick_victim(false);
        if (slot >= 0 || !allow_wait_inflight) {
            return slot;
        }

        // 极端小窗口回退（例如 W == n_expert_used 且 B2 投机预取占满在途槽位）：
        // 等待任意一个非本层所需的在途预取完成转为 kReady 后安全复用，绝不踩踏 DMA。
        st.ready_cv.wait(lk, [&] {
            for (int32_t cand = alloc_lo; cand < alloc_hi; ++cand) {
                if (st.slot_state[(size_t) cand] == slot_status::kFree) {
                    return true;
                }
                if (st.slot_state[(size_t) cand] == slot_status::kReady) {
                    const int32_t r = st.slot_to_expert[(size_t) cand];
                    if (r < 0 || !requested || !(*requested)[(size_t) r]) {
                        return true;
                    }
                }
            }
            return false;
        });
        for (int32_t cand = alloc_lo; cand < alloc_hi; ++cand) {
            if (st.slot_state[(size_t) cand] == slot_status::kFree) {
                return cand;
            }
        }
        return pick_victim(false);
    }

    int32_t claim_expert_slot_locked(std::unique_lock<std::mutex> & lk,
                                     layer_state & st,
                                     int32_t expert,
                                     int32_t alloc_lo, int32_t alloc_hi,
                                     uint64_t pin_step,
                                     const std::vector<uint8_t> * requested,
                                     const std::vector<uint8_t> * keep,
                                     bool allow_wait_inflight,
                                     uint64_t & out_gen) {
        const int32_t slot = allocate_slot_locked(
            lk, st, alloc_lo, alloc_hi, pin_step, requested, keep, allow_wait_inflight);
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0 && evicted < n_expert && st.expert_to_slot[(size_t) evicted] == slot) {
            st.expert_to_slot[(size_t) evicted] = kSlotUnmapped;
        }
        out_gen = ++st.io_gen;
        st.slot_to_expert[(size_t) slot]   = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_state[(size_t) slot]       = slot_status::kInFlight;
        st.slot_gen[(size_t) slot]         = out_gen;
        st.slot_pin_step[(size_t) slot]    = pin_step;
        st.slot_freq[(size_t) slot]        = kLfuInitBoost;
        st.slot_age[(size_t) slot]         = ++st.age;
        return slot;
    }

    // ── 无丢包（pfskip == 0）前瞻计划提交（服务 Commit-S 跨 S 层承诺前瞻与 B2 投机预取）──
    void submit_lookahead_plan(int target_layer, const std::vector<int32_t> & raw_candidates) {
        if (!lookahead_on || target_layer < 0 || target_layer > last_moe_layer ||
            target_layer >= (int) layers.size() || raw_candidates.empty()) {
            return;
        }
        if (decode_window <= 0) {
            return; // 异步窗口预取仅在启用 .dec 独立窗口时运行
        }
        auto & st = layers[(size_t) target_layer];
        if (!st.enabled) {
            return;
        }

        std::vector<int32_t> candidates;
        candidates.reserve((size_t) lookahead_depth);
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (int32_t e : raw_candidates) {
            if ((int32_t) candidates.size() >= lookahead_depth) {
                break;
            }
            if (e >= 0 && e < n_expert && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                candidates.push_back(e);
            }
        }
        if (candidates.empty()) {
            return;
        }

        if (sweep_fp && target_layer < (int) sweep_pred.size()) {
            sweep_pred[(size_t) target_layer] = candidates;
        }
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            predicted[(size_t) target_layer] = candidates;
        }

        std::vector<expert_load_req> to_dispatch;
        to_dispatch.reserve(candidates.size());

        {
            std::unique_lock<std::mutex> lk(st.mutex);
            const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
            const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
            const int32_t alloc_lo = prefetch_unified ? st.window_start : (st.window_start + c_il);
            const int32_t alloc_hi = st.window_start + w_il;
            const uint64_t pin_step = n_decode_step + 1;

            // 先把所有已在窗口内（kReady 或 kInFlight）的候选延长预约代数，防止被后续分配误驱逐，且 0 重复读盘
            for (int32_t e : candidates) {
                const int32_t s = st.expert_to_slot[(size_t) e];
                if (s >= 0) {
                    st.slot_pin_step[(size_t) s] = pin_step;
                    st.slot_age[(size_t) s]      = ++st.age;
                }
            }

            for (int32_t e : candidates) {
                if (st.expert_to_slot[(size_t) e] >= 0) {
                    continue; // 已命中或已在途，零重复读（dup_reads == 0）
                }
                uint64_t gen = 0;
                const int32_t s = claim_expert_slot_locked(
                    lk, st, e, alloc_lo, alloc_hi, pin_step, &seen, &seen, /*allow_wait_inflight=*/false, gen);
                if (s < 0) {
                    break;
                }
                expert_load_req req{};
                req.layer       = target_layer;
                req.expert      = e;
                req.slot        = s;
                req.gen         = gen;
                req.window_mode = true;
                req.urgent      = false;
                to_dispatch.push_back(req);
            }
        }

        for (const auto & req : to_dispatch) {
            prof.pf_submitted.fetch_add(1, std::memory_order_relaxed);
            transport->submit_load(req, [this](const expert_load_result & r) {
                on_expert_io_complete(r, /*from_prefetch=*/true);
            });
        }
    }

    // ── Prefill 尾部 64-token 热度记录与零 I/O 种子提升 ──────────────────────
    void record_prefill_tail_locked(layer_state & st, const int32_t * ids, int n_used, int n_rows) {
        if (n_rows <= 0 || n_used <= 0 || decode_window <= 0 || prefill_seed_limit() <= 0) {
            return;
        }
        const int start_row = std::max(0, n_rows - kPrefillTailCap);
        for (int r = start_row; r < n_rows; ++r) {
            if ((int) st.prefill_tail_tokens.size() >= kPrefillTailCap) {
                for (int32_t old_e : st.prefill_tail_tokens.front()) {
                    if (old_e >= 0 && old_e < n_expert && st.prefill_tail_freq[(size_t) old_e] > 0) {
                        st.prefill_tail_freq[(size_t) old_e]--;
                    }
                }
                st.prefill_tail_tokens.pop_front();
            }
            std::vector<int32_t> row_exps;
            row_exps.reserve((size_t) n_used);
            const int32_t * row_ptr = ids + (size_t) r * n_used;
            for (int j = 0; j < n_used; ++j) {
                const int32_t e = row_ptr[j];
                if (e >= 0 && e < n_expert) {
                    row_exps.push_back(e);
                    st.prefill_tail_freq[(size_t) e]++;
                }
            }
            st.prefill_tail_tokens.push_back(std::move(row_exps));
        }
    }

    // 在本层 Prefill 槽位全部就绪且尚未被下一层共享 Prefill 池覆盖前，将尾部最热专家零磁盘 I/O 暂存进本层专属 .dec 窗口
    void stage_prefill_seed_from_active_bank_locked(layer_state & st) {
        const int seed_lim = prefill_seed_limit();
        if (seed_lim <= 0 || decode_window <= 0 || st.dec_bindings.empty()) {
            return;
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t c_il = std::max<int32_t>(1, w_il - (prefetch_unified ? 0 : prefetch_slots));
        const int32_t cap  = std::min<int32_t>(seed_lim, c_il);
        if (cap <= 0) {
            return;
        }
        if ((int32_t) st.seeded_dec_experts.size() != cap) {
            st.seeded_dec_experts.assign((size_t) cap, kSlotUnmapped);
        }

        std::vector<int32_t> existing_dst((size_t) n_expert, -1);
        for (int32_t d = 0; d < cap; ++d) {
            const int32_t e = st.seeded_dec_experts[(size_t) d];
            if (e >= 0 && e < n_expert) {
                existing_dst[(size_t) e] = d;
            }
        }

        struct cand_t {
            int32_t  expert;
            int32_t  prefill_slot;
            int32_t  staged_dst;
            uint32_t freq;
            uint64_t age;
        };
        std::vector<cand_t> cands;
        for (int32_t e = 0; e < n_expert; ++e) {
            const uint32_t fq = st.prefill_tail_freq[(size_t) e];
            if (fq == 0) {
                continue;
            }
            const int32_t ps = st.expert_to_slot[(size_t) e];
            const bool in_bank = (ps >= 0 && ps < n_slots && st.slot_state[(size_t) ps] == slot_status::kReady);
            const int32_t sd = existing_dst[(size_t) e];
            if (in_bank || sd >= 0) {
                const uint64_t ag = in_bank ? st.slot_age[(size_t) ps] : 0;
                cands.push_back({ e, in_bank ? ps : -1, sd, fq, ag });
            }
        }
        if (cands.empty()) {
            return;
        }

        std::sort(cands.begin(), cands.end(), [](const cand_t & a, const cand_t & b) {
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.age > b.age;
        });
        const size_t take = std::min<size_t>(cands.size(), (size_t) cap);

        std::vector<uint8_t> keep_dst((size_t) cap, 0);
        for (size_t i = 0; i < take; ++i) {
            if (cands[i].staged_dst >= 0) {
                keep_dst[(size_t) cands[i].staged_dst] = 1;
            }
        }
        int32_t free_cursor = 0;
        for (size_t i = 0; i < take; ++i) {
            if (cands[i].staged_dst >= 0 || cands[i].prefill_slot < 0) {
                continue;
            }
            while (free_cursor < cap && keep_dst[(size_t) free_cursor]) {
                free_cursor++;
            }
            if (free_cursor >= cap) {
                break;
            }
            if (transport->copy_slot_to_slot(st, cands[i].prefill_slot, st.window_start + free_cursor)) {
                st.seeded_dec_experts[(size_t) free_cursor] = cands[i].expert;
                keep_dst[(size_t) free_cursor] = 1;
            }
            free_cursor++;
        }
    }

    size_t promote_prefill_seed_to_decode_locked(layer_state & st) {
        const int seed_lim = prefill_seed_limit();
        if (seed_lim <= 0 || decode_window <= 0 || st.dec_bindings.empty() || st.seeded_dec_experts.empty()) {
            st.seeded_dec_experts.clear();
            st.prefill_tail_tokens.clear();
            std::fill(st.prefill_tail_freq.begin(), st.prefill_tail_freq.end(), 0);
            clear_layer_cache_locked(st);
            return 0;
        }

        const std::vector<int32_t>  staged = st.seeded_dec_experts;
        const std::vector<uint32_t> freqs  = st.prefill_tail_freq;
        st.seeded_dec_experts.clear();
        st.prefill_tail_tokens.clear();
        std::fill(st.prefill_tail_freq.begin(), st.prefill_tail_freq.end(), 0);
        clear_layer_cache_locked(st);

        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t pin_cap = std::min<int32_t>(
            pin_hot_per_layer, std::max<int32_t>(0, w_il - (int32_t) model.hparams.n_expert_used - 2));
        size_t promoted = 0;
        for (size_t i = 0; i < staged.size(); ++i) {
            const int32_t e = staged[i];
            const int32_t dst_slot = st.window_start + (int32_t) i;
            if (e >= 0 && e < n_expert &&
                dst_slot >= 0 && dst_slot < (int32_t) st.slot_to_expert.size() &&
                st.expert_to_slot[(size_t) e] < 0) {
                st.slot_to_expert[(size_t) dst_slot] = e;
                st.expert_to_slot[(size_t) e]        = dst_slot;
                st.slot_state[(size_t) dst_slot]     = slot_status::kReady;
                st.slot_gen[(size_t) dst_slot]       = ++st.io_gen;
                st.slot_freq[(size_t) dst_slot]      = kLfuInitBoost + freqs[(size_t) e] * 64u;
                st.slot_age[(size_t) dst_slot]       = ++st.age;
                if (st.pinned_hot_count < pin_cap) {
                    st.slot_static_pin[(size_t) dst_slot] = 1;
                    st.pinned_hot_count++;
                }
                promoted++;
            }
        }
        return promoted;
    }

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                std::memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_get(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void write_i32_plane(ggml_tensor * tensor, int64_t plane_idx, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        const size_t plane_off = (size_t) plane_idx * tensor->nb[2];
        if (uint8_t * dst = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                std::memcpy(dst + plane_off + (size_t) token * tensor->nb[1],
                            ids.data() + token * n_ids, row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_set(
                tensor,
                ids.data() + token * n_ids,
                plane_off + (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    // ── 静态缓存预热（LLAMA_MOE_PREWARM）──────────────────────────────────
    void prewarm_init() {
        const char * path = std::getenv("LLAMA_MOE_PREWARM");
        if (!path || !*path) {
            return;
        }
        FILE * fp = std::fopen(path, "r");
        if (!fp) {
            moe_log("prewarm: 打不开表文件 %s", path);
            return;
        }
        prewarm_table.assign(layers.size(), {});
        char buf[16384];
        int li = 0;
        int total = 0;
        while (li < (int) layers.size() && std::fgets(buf, sizeof(buf), fp)) {
            const char * p = buf;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') continue;
            std::vector<int32_t> ids;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',') ++p;
                if (!*p || *p == '\n' || *p == '\r' || *p == '#') break;
                char * end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) { ++p; continue; }
                if (v >= 0 && v < n_expert) ids.push_back((int32_t) v);
                p = end;
            }
            prewarm_table[(size_t) li] = std::move(ids);
            total += (int) prewarm_table[(size_t) li].size();
            li++;
        }
        std::fclose(fp);
        prewarm_enabled = total > 0 && decode_window > 0;
        moe_log("prewarm: 表 %s -> %d 层 / %d 专家, enabled=%s",
                path, li, total, prewarm_enabled ? "on" : "off");
    }

    void prewarm_windows(int cur_layer) {
        if (!prewarm_enabled || decode_window <= 0) {
            return;
        }
        const int64_t t0 = now_ns();
        prewarm_placed.clear();
        std::vector<expert_load_req> reqs;

        for (size_t il = 0; il < layers.size(); ++il) {
            if (il >= prewarm_table.size() || prewarm_table[il].empty() || !layers[il].enabled) {
                continue;
            }
            auto & st = layers[il];
            auto claim_fn = [&](std::unique_lock<std::mutex> & lk) {
                const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
                const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
                for (int32_t e : prewarm_table[il]) {
                    if (e < 0 || e >= n_expert || st.expert_to_slot[(size_t) e] >= 0) {
                        continue;
                    }
                    uint64_t gen = 0;
                    const int32_t s = claim_expert_slot_locked(
                        lk, st, e, st.window_start, st.window_start + c_il, 0, nullptr, nullptr, false, gen);
                    if (s >= 0) {
                        reqs.push_back({ (int32_t) il, e, s, gen, true, true });
                        prewarm_placed.push_back({ (int32_t) il, e, s });
                    }
                }
            };
            if ((int) il == cur_layer) {
                std::unique_lock<std::mutex> dummy(st.mutex, std::adopt_lock);
                claim_fn(dummy);
                dummy.release();
            } else {
                std::unique_lock<std::mutex> lk(st.mutex);
                claim_fn(lk);
            }
        }

        for (const auto & r : reqs) {
            transport->submit_load(r, [this](const expert_load_result & res) {
                on_expert_io_complete(res, false);
            });
        }
        transport->drain();
        prewarm_ready = !prewarm_placed.empty();
        moe_log("prewarm: 预热加载 %zu 个专家完成，wall=%.1f ms", reqs.size(), ms_of(now_ns() - t0));
    }

    void publish_prewarm_placed(int cur_layer) {
        for (const auto & p : prewarm_placed) {
            if (p.layer < 0 || p.layer >= (int) layers.size() || !layers[(size_t) p.layer].enabled) {
                continue;
            }
            auto & st = layers[(size_t) p.layer];
            auto pub = [&]() {
                if (p.expert >= 0 && p.expert < n_expert &&
                    p.slot >= 0 && p.slot < (int32_t) st.slot_to_expert.size() &&
                    st.slot_state[(size_t) p.slot] == slot_status::kFree &&
                    st.expert_to_slot[(size_t) p.expert] < 0) {
                    st.slot_to_expert[(size_t) p.slot]   = p.expert;
                    st.expert_to_slot[(size_t) p.expert] = p.slot;
                    st.slot_state[(size_t) p.slot]       = slot_status::kReady;
                    st.slot_gen[(size_t) p.slot]         = ++st.io_gen;
                    st.slot_freq[(size_t) p.slot]        = kLfuInitBoost * 2;
                    st.slot_age[(size_t) p.slot]         = ++st.age;
                    const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
                    const int32_t pin_cap = std::min<int32_t>(
                        pin_hot_per_layer, std::max<int32_t>(0, w_il - (int32_t) model.hparams.n_expert_used - 2));
                    if (st.pinned_hot_count < pin_cap) {
                        st.slot_static_pin[(size_t) p.slot] = 1;
                        st.pinned_hot_count++;
                    }
                }
            };
            if ((int) p.layer == cur_layer) {
                pub();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                pub();
            }
        }
    }

    void prewarm_experts() {
        if (prewarm_enabled) {
            prewarm_windows(-1);
        }
    }

    void sweep_init() {
        const char * path = std::getenv("LLAMA_MOE_SWEEP");
        if (!path || !*path) {
            return;
        }
        sweep_fp = std::fopen(path, "w");
        if (!sweep_fp) {
            return;
        }
        sweep_pred.assign(layers.size(), {});
        std::fprintf(sweep_fp, "# layer real_experts | predicted_experts(desc)\n");
    }

    void sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred) {
        if (!sweep_fp) return;
        std::fprintf(sweep_fp, "L%d E:", layer);
        for (size_t i = 0; i < used.size(); ++i) std::fprintf(sweep_fp, "%s%d", i ? "," : "", used[i]);
        std::fprintf(sweep_fp, " P:");
        for (size_t i = 0; i < pred.size(); ++i) std::fprintf(sweep_fp, "%s%d", i ? "," : "", pred[i]);
        std::fprintf(sweep_fp, "\n");
    }

    void sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens) {
        if (!sweep_fp || n_tokens <= 0) return;
        const int32_t * last = ids + (size_t) (n_tokens - 1) * n_ids;
        std::fprintf(sweep_fp, "P%d E:", layer);
        for (int i = 0; i < n_ids; ++i) std::fprintf(sweep_fp, "%s%d", i ? "," : "", last[i]);
        std::fprintf(sweep_fp, "\n");
    }

    static run_stats accumulate_runs(const std::vector<std::pair<int32_t, int32_t>> & items) {
        run_stats out;
        if (items.empty()) {
            return out;
        }
        auto sorted = items;
        std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
            return a.first < b.first;
        });
        size_t i = 0;
        while (i < sorted.size()) {
            size_t j = i + 1;
            bool slots_contig = true;
            while (j < sorted.size() && sorted[j].first == sorted[j - 1].first + 1) {
                if (sorted[j].second != sorted[j - 1].second + 1) {
                    slots_contig = false;
                }
                ++j;
            }
            const int len = (int) (j - i);
            out.n++;
            out.experts += len;
            out.max = std::max(out.max, len);
            if (slots_contig) {
                out.ok_n++;
                out.ok_ex += len;
            } else {
                out.scatter_n++;
                out.scatter_ex += len;
            }
            i = j;
        }
        return out;
    }

    static void add_runs(run_stats & dst, const run_stats & src) {
        dst.n          += src.n;
        dst.experts    += src.experts;
        dst.max         = std::max(dst.max, src.max);
        dst.ok_n       += src.ok_n;
        dst.ok_ex      += src.ok_ex;
        dst.scatter_n  += src.scatter_n;
        dst.scatter_ex += src.scatter_ex;
    }

    static bool should_log_ubatch(int n_tokens, uint64_t idx) {
        if (n_tokens > 1) {
            return true;
        }
        return idx <= 4 || (idx % 24) == 0;
    }

    void flush_ubatch(const char * kind, uint64_t idx) {
        const uint64_t all_now   = io_bytes_all.load(std::memory_order_relaxed);
        const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
        const int64_t  proc_now  = process_ns.load(std::memory_order_relaxed);
        const uint64_t pf_sub_now = prof.pf_submitted.load(std::memory_order_relaxed);
        const uint64_t pf_pub_now = prof.pf_published.load(std::memory_order_relaxed);
        const uint64_t joins_now  = prof.inflight_joins.load(std::memory_order_relaxed);

        const uint64_t all_delta    = all_now - last_io_bytes;
        const uint64_t calls_delta  = calls_now - last_io_calls;
        const int64_t  proc_delta   = proc_now - last_process_ns;
        const uint64_t pf_sub_delta = pf_sub_now - last_pf_sub;
        const uint64_t pf_pub_delta = pf_pub_now - last_pf_pub;
        const uint64_t joins_delta  = joins_now - last_joins;

        last_io_bytes   = all_now;
        last_io_calls   = calls_now;
        last_process_ns = proc_now;
        last_pf_sub     = pf_sub_now;
        last_pf_pub     = pf_pub_now;
        last_joins      = joins_now;

        const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
        last_flush_idx = idx;
        const double wall_s = cur.wall_ns / 1e9;
        const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
        const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
        const uint64_t maj_dec = majflt_decode_delta.load(std::memory_order_relaxed);

        moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d join=%llu hit=%d pack=%d/%d "
                "wait_wall=%.1fms bytes=%.1fMiB io=%.0fMiB/s readall=%.1fMiB calls=%llu span=%llu pmgmt=%.1fms "
                "pfskip=0 dup_reads=0 pfread=%llu pfpub=%llu majflt_decode=%llu",
            kind,
            (unsigned long long) idx,
            cur.n_tokens,
            cur.n_used,
            cur.n_layers,
            uniq,
            cur.miss_sum,
            (unsigned long long) joins_delta,
            cur.unique_sum - cur.miss_sum,
            cur.pack_layers,
            cur.n_layers,
            ms_of(cur.wall_ns),
            mib_of(cur.bytes),
            mibs,
            mib_of((size_t) all_delta),
            (unsigned long long) calls_delta,
            (unsigned long long) span,
            ms_of(proc_delta),
            (unsigned long long) pf_sub_delta,
            (unsigned long long) pf_pub_delta,
            (unsigned long long) maj_dec);
        cur = ubatch_acc{};
    }

    void report_merge() {
        if (g_runs.experts <= 0) {
            return;
        }
        const double avg_run = (double) g_runs.experts / (double) g_runs.n;
        const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
        moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d zerocopy=%.1f%%",
                g_runs.experts, g_runs.n, avg_run, g_runs.max, zc_pct);
    }

    void log_io(const char * tag) {
        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
        if (miss == 0) {
            return;
        }
        const int64_t  pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
        const int64_t  h2d_ns   = stats.h2d_ns.load(std::memory_order_relaxed);
        const uint64_t bytes    = stats.n_bytes.load(std::memory_order_relaxed);
        const uint64_t maj_dec  = majflt_decode_delta.load(std::memory_order_relaxed);
        if (h2d_ns > 0 || !transport->is_uma_direct()) {
            moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms h2d=%.0fms majflt_decode=%llu",
                    tag, (unsigned long long) miss, mib_of((size_t) bytes),
                    pread_ns / 1e6, h2d_ns / 1e6, (unsigned long long) maj_dec);
        } else {
            moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms majflt_decode=%llu",
                    tag, (unsigned long long) miss, mib_of((size_t) bytes),
                    pread_ns / 1e6, (unsigned long long) maj_dec);
        }
    }

    std::vector<ggml_backend_buffer_t> expert_buffers() const {
        std::set<ggml_backend_buffer_t> uniq;
        auto add = [&](const std::vector<binding> & bs) {
            for (const auto & b : bs) {
                if (ggml_backend_buffer_t buf = resolve_tensor_buffer(b.tensor)) {
                    uniq.insert(buf);
                }
            }
        };
        for (const auto & st : layers) {
            add(st.bindings);
            add(st.dec_bindings);
        }
        return { uniq.begin(), uniq.end() };
    }

    void park_expert_memory() {
        if (!park_window_enabled()) {
            return;
        }
        if (transport) {
            transport->drain();
        }
        std::lock_guard<std::mutex> lk(park_mutex);
        if (parked.load(std::memory_order_relaxed)) {
            return;
        }
        prewarm_ready = false;
        prewarm_placed.clear();
        int n_ok = 0;
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_park");
            if (fn && fn(buf)) {
                n_ok++;
            }
        }
        for (auto & st : layers) {
            if (st.enabled) {
                std::lock_guard<std::mutex> slk(st.mutex);
                clear_layer_cache_locked(st);
            }
        }
        prefill_bank_owner[0] = -1;
        prefill_bank_owner[1] = -1;
        was_window = false;
        parked.store(true, std::memory_order_release);
        moe_log("park expert memory: %d metal buffer(s)", n_ok);
    }

    void ensure_unparked() {
        if (!parked.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(park_mutex);
        if (!parked.load(std::memory_order_relaxed)) {
            return;
        }
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_unpark");
            if (fn && !fn(buf)) {
                throw std::runtime_error("failed to unpark MoE expert Metal buffer");
            }
        }
        parked.store(false, std::memory_order_release);
        moe_log("unparked expert memory");
    }

    // Prefill 奇偶层乒乓双缓冲顺序流预取：在 GPU 执行当前层 MoE FFN + 下一层 Attention 期间，
    // 将下一层的全量专家以连续磁盘偏移顺序（0..n_expert-1）并发读入另一侧独立 Prefill Bank。
    void submit_prefill_layer_prefetch(int target_layer) {
        if (!prefill_pingpong || !lookahead_on || target_layer < 0 || target_layer >= (int) layers.size()) {
            return;
        }
        auto & tgt = layers[(size_t) target_layer];
        if (!tgt.enabled) {
            return;
        }
        const int bank_id = tgt.prefill_bank_id;
        const int prev_owner = prefill_bank_owner[bank_id];
        if (prev_owner == target_layer) {
            return;
        }
        if (prev_owner >= 0 && prev_owner < (int) layers.size()) {
            auto & old_st = layers[(size_t) prev_owner];
            std::lock_guard<std::mutex> olk(old_st.mutex);
            clear_layer_cache_locked(old_st);
        }
        prefill_bank_owner[bank_id] = target_layer;

        const int32_t cap = std::min<int32_t>(n_expert, n_slots);
        std::vector<expert_load_req> reqs;
        reqs.reserve((size_t) cap);
        {
            std::lock_guard<std::mutex> lk(tgt.mutex);
            clear_layer_cache_locked(tgt);
            for (int32_t e = 0; e < cap; ++e) {
                const uint64_t gen = ++tgt.io_gen;
                tgt.slot_to_expert[(size_t) e] = e;
                tgt.expert_to_slot[(size_t) e] = e;
                tgt.slot_state[(size_t) e]     = slot_status::kInFlight;
                tgt.slot_gen[(size_t) e]       = gen;
                tgt.slot_pin_step[(size_t) e]  = 0;
                tgt.slot_freq[(size_t) e]      = kLfuInitBoost;
                tgt.slot_age[(size_t) e]       = ++tgt.age;
                reqs.push_back({ target_layer, e, e, gen, /*window_mode=*/false, /*urgent=*/false });
            }
        }
        for (const auto & r : reqs) {
            transport->submit_load(r, [this](const expert_load_result & res) {
                on_expert_io_complete(res, /*from_prefetch=*/false);
            });
        }
    }
};

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst, nullptr, -1);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, b, data->target_layer);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::custom_slot_and_perm(
        ggml_tensor * dst,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const ggml_tensor * expert_ids = dst->src[0];
    const ggml_tensor * pred_ids   = dst->src[1];
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, expert_ids, dst, pred_ids, data->target_layer);
    data->runtime->add_process_ns(now_ns() - t0);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
    for (auto & item : pimpl->lookahead_only_ud) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[(size_t) layer].enabled;
}

int llama_moe_slot_runtime::commit_span() const {
    return pimpl->commit_s;
}

int llama_moe_slot_runtime::matmul_split() const {
    return pimpl->matmul_split;
}

void llama_moe_slot_runtime::map_custom_deferred(
        ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_deferred(data->layer);
    std::vector<int32_t> tmp;
    data->runtime->pimpl->read_i32_ids(a, tmp);
    data->runtime->pimpl->write_i32_plane(dst, 0, tmp);
    data->runtime->add_process_ns(now_ns() - t0);
}

ggml_tensor * llama_moe_slot_runtime::build_deferred_trigger(
        ggml_context * ctx, ggml_tensor * slot_ids, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, slot_ids, dep, map_custom_deferred, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead_on;
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead_on ? pimpl->lookahead_depth : 0;
}

int llama_moe_slot_runtime::decode_window() const {
    return pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return pimpl->window_max_rows;
}

void llama_moe_slot_runtime::park_expert_memory() {
    pimpl->park_expert_memory();
}

void llama_moe_slot_runtime::ensure_unparked() {
    pimpl->ensure_unparked();
}

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

llama_moe_slot_runtime::counters llama_moe_slot_runtime::counters_snapshot() const {
    return {
        pimpl->process_ns.load(std::memory_order_relaxed),
        pimpl->readids_ns.load(std::memory_order_relaxed),
        pimpl->install_ns.load(std::memory_order_relaxed),
        pimpl->writeids_ns.load(std::memory_order_relaxed),
        pimpl->stats.h2d_ns.load(std::memory_order_relaxed),
        (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed),
        (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed),
        pimpl->unique_sum.load(std::memory_order_relaxed),
    };
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    pimpl->set_lookahead_depth(depth);
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids, int target_layer) {
    pimpl->lookahead_pending        = pred_ids;
    pimpl->lookahead_pending_target = target_layer;
}

ggml_tensor * llama_moe_slot_runtime::build_lookahead_only(
        ggml_context * ctx, ggml_tensor * pred, int target_layer) {
    if (!pimpl->lookahead_on || !pred || pred->ne[1] > 1 || !uses_layer(target_layer)) {
        return nullptr;
    }
    return ggml_map_custom1(ctx, pred, map_custom_lookahead_only, 1,
                            &pimpl->lookahead_only_ud[(size_t) target_layer]);
}

void llama_moe_slot_runtime::map_custom_lookahead_only(
        ggml_tensor * dst, const ggml_tensor * pred, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int target = data->target_layer;
    std::vector<int32_t> ids;
    p->read_i32_ids(pred, ids);
    if (!p->lookahead_on || (p->decode_window > 0 && !p->was_window)) {
        return;
    }
    p->ensure_unparked();
    p->submit_lookahead_plan(target, ids);
}

ggml_tensor * llama_moe_slot_runtime::predictor_state(
        int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft) {
    if (pimpl->pred_state) {
        if (pimpl->pred_state->ne[0] != ne0 || pimpl->pred_state->ne[1] != ne1) {
            throw std::runtime_error("predictor_state: shape changed after first use");
        }
        return pimpl->pred_state;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    pimpl->pred_ctx.reset(ggml_init(ip));
    pimpl->pred_state = ggml_new_tensor_2d(pimpl->pred_ctx.get(), GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(pimpl->pred_state, "moe_pred_prev_state");
    pimpl->pred_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pimpl->pred_ctx.get(), buft));
    if (!pimpl->pred_buf) {
        throw std::runtime_error("predictor_state: buffer allocation failed");
    }
    ggml_backend_buffer_clear(pimpl->pred_buf.get(), 0);
    pimpl->pred_step = 0;
    return pimpl->pred_state;
}

uint64_t & llama_moe_slot_runtime::predictor_step() {
    return pimpl->pred_step;
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    const int tgt      = pimpl->lookahead_pending_target;
    pimpl->lookahead_pending        = nullptr;
    pimpl->lookahead_pending_target = -1;
    pimpl->userdata[(size_t) layer].target_layer = tgt >= 0 ? tgt : (layer + 1);
    if (pimpl->lookahead_on && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1,
                                &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_slot_and_perm_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    GGML_ASSERT(uses_layer(layer));
    ggml_tensor * pred = pimpl->lookahead_pending;
    const int tgt      = pimpl->lookahead_pending_target;
    pimpl->lookahead_pending        = nullptr;
    pimpl->lookahead_pending_target = -1;
    pimpl->userdata[(size_t) layer].target_layer = tgt >= 0 ? tgt : (layer + 1);

    ggml_tensor * args[2] = { expert_ids, nullptr };
    int n_args = 1;
    if (pimpl->lookahead_on && pred) {
        args[1] = pred;
        n_args  = 2;
    }
    return ggml_custom_4d(
        ctx, GGML_TYPE_I32,
        expert_ids->ne[0], expert_ids->ne[1], 2, 1,
        args, n_args,
        custom_slot_and_perm, 1,
        &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_out,
        const ggml_tensor * lookahead_pred,
        int lookahead_target) {
    const int64_t t_enter = now_ns();
    pimpl->ensure_unparked();

    const bool has_perm_plane = (slot_out && slot_out->ne[2] == 2);
    if (!uses_layer(layer) ||
        !expert_ids || !slot_out ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_out->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_out->ne[0] ||
        expert_ids->ne[1] != slot_out->ne[1] ||
        (slot_out->ne[2] != 1 && slot_out->ne[2] != 2)) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d", layer));
    }

    auto & state = pimpl->layers[(size_t) layer];
    const int32_t n_rows   = (int32_t) expert_ids->ne[1];
    const int32_t n_used   = (int32_t) expert_ids->ne[0];
    const int32_t n_tokens_ub = (layer != pimpl->first_moe_layer && pimpl->cur.n_layers > 0)
        ? pimpl->cur.n_tokens : n_rows;

    const bool decode      = (n_tokens_ub == 1);
    const bool window_mode = (pimpl->decode_window > 0 && n_tokens_ub <= pimpl->window_max_rows);
    const bool lookahead_step = (pimpl->lookahead_on && window_mode && decode);

    int64_t t_compute_pre_ns = 0;
    if (decode && pimpl->prof.last_gpu_resume_ns > 0) {
        t_compute_pre_ns = std::max<int64_t>(0, t_enter - pimpl->prof.last_gpu_resume_ns);
    }

    if (llama_moe_slot_runtime::impl::nocache_mode() < 0) {
        const bool want = n_tokens_ub > pimpl->window_max_rows;
        if (pimpl->want_nocache.load(std::memory_order_relaxed) != want) {
            pimpl->want_nocache.store(want, std::memory_order_relaxed);
            pimpl->apply_experts_nocache(want);
        }
    }

    // ── Prefill -> Decode 阶段切换：排空在途任务、执行零 I/O 尾部种子提升并建立缺页审计基线 ──
    if (window_mode && !pimpl->was_window) {
        pimpl->transport->drain();
        pimpl->prefill_bank_owner[0] = -1;
        pimpl->prefill_bank_owner[1] = -1;
        pimpl->majflt_at_decode_start = current_majflt();
        pimpl->majflt_decode_delta.store(0, std::memory_order_relaxed);

        if (pimpl->prewarm_ready) {
            for (auto & st : pimpl->layers) {
                if (st.enabled) {
                    std::lock_guard<std::mutex> lk(st.mutex);
                    llama_moe_slot_runtime::impl::clear_layer_cache_locked(st);
                }
            }
            pimpl->publish_prewarm_placed(-1);
            pimpl->prewarm_ready = false;
            moe_log("prewarm: 重挂 %zu 个已预热专家（零 I/O）", pimpl->prewarm_placed.size());
        } else {
            size_t total_seeded = 0;
            for (auto & st : pimpl->layers) {
                if (st.enabled) {
                    std::lock_guard<std::mutex> lk(st.mutex);
                    total_seeded += pimpl->promote_prefill_seed_to_decode_locked(st);
                }
            }
            if (total_seeded > 0) {
                pimpl->prof.prefill_seeded.fetch_add(total_seeded, std::memory_order_relaxed);
                moe_log("prefill-seed: 从 Prefill 尾部 64-token 零 I/O 提升 %zu 个驻留专家进 .dec 窗口",
                        total_seeded);
            } else if (pimpl->prewarm_enabled) {
                pimpl->prewarm_windows(-1);
            }
        }
    } else if (!window_mode && pimpl->was_window) {
        pimpl->transport->drain();
        pimpl->prefill_bank_owner[0] = -1;
        pimpl->prefill_bank_owner[1] = -1;
        for (auto & st : pimpl->layers) {
            if (st.enabled) {
                std::lock_guard<std::mutex> lk(st.mutex);
                st.seeded_dec_experts.clear();
                st.prefill_tail_tokens.clear();
                std::fill(st.prefill_tail_freq.begin(), st.prefill_tail_freq.end(), 0);
                llama_moe_slot_runtime::impl::clear_layer_cache_locked(st);
            }
        }
    }
    pimpl->was_window = window_mode;

    // ── 1. 回读本层专家 ID 并优先向后续层（il + S 或 il + 1）投递异步前瞻计划 ──
    std::vector<int32_t> experts;
    std::vector<int32_t> pred_ids;
    {
        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        if (lookahead_step && lookahead_pred) {
            pimpl->read_i32_ids(lookahead_pred, pred_ids);
        }
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }

    if (lookahead_step && !pred_ids.empty()) {
        const int tgt = lookahead_target >= 0 ? lookahead_target : (layer + 1);
        pimpl->submit_lookahead_plan(tgt, pred_ids);
    }

    // ubatch 步计数在首个 MoE 层递增
    if (layer == pimpl->first_moe_layer) {
        if (pimpl->cur.n_layers > 0) {
            pimpl->flush_ubatch(pimpl->cur.n_tokens <= 1 ? "decode" : "prefill",
                pimpl->cur.n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch);
        }
        if (n_tokens_ub <= 1) {
            pimpl->n_decode_step++;
            pimpl->miss_per_layer_steps++;
        } else {
            pimpl->n_prefill_ubatch++;
        }
        pimpl->cur.n_tokens = n_tokens_ub;
        pimpl->cur.n_used   = n_used;
    }

    const size_t count = experts.size();
    std::vector<uint8_t> requested((size_t) pimpl->n_expert, 0);
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= pimpl->n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        requested[(size_t) experts[i]] = 1;
    }
    int n_unique = 0;
    for (int32_t e = 0; e < pimpl->n_expert; ++e) {
        if (requested[(size_t) e]) {
            n_unique++;
        }
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    // 取出先前预留给本层的预测保护集
    std::vector<uint8_t> keep;
    if (window_mode && pimpl->lookahead_on) {
        std::vector<int32_t> pred_for_cur;
        {
            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
            pred_for_cur.swap(pimpl->predicted[(size_t) layer]);
        }
        if (!pred_for_cur.empty()) {
            keep.assign((size_t) pimpl->n_expert, 0);
            for (int32_t e : pred_for_cur) {
                if (e >= 0 && e < pimpl->n_expert) {
                    keep[(size_t) e] = 1;
                }
            }
        }
    }

    // ── 2. 槽位解析、在途 Join 去重、缺失紧急派发与同步置换 ─────────────────
    std::vector<int32_t> raw_slots(count, -1);
    std::vector<uint8_t> raw_was_ready(count, 0);
    std::vector<uint64_t> raw_gens(count, 0);
    std::vector<llama_moe_slot_runtime::impl::expert_load_req> urgent_misses;
    std::vector<std::pair<int32_t, int32_t>> miss_pairs;

    int layer_ready_hits    = 0;
    int layer_inflight_join = 0;
    int layer_sync_misses   = 0;
    uint64_t cur_seq        = 0;

    {
        std::unique_lock<std::mutex> lk(state.mutex);

        if (pimpl->shared_bank && !window_mode) {
            if (pimpl->prefill_pingpong) {
                const int b = state.prefill_bank_id;
                const int prev_owner = pimpl->prefill_bank_owner[b];
                if (prev_owner != layer) {
                    if (prev_owner >= 0 && prev_owner < (int) pimpl->layers.size()) {
                        auto & old_st = pimpl->layers[(size_t) prev_owner];
                        std::lock_guard<std::mutex> olk(old_st.mutex);
                        llama_moe_slot_runtime::impl::clear_layer_cache_locked(old_st);
                    }
                    llama_moe_slot_runtime::impl::clear_layer_cache_locked(state);
                    pimpl->prefill_bank_owner[b] = layer;
                }
            } else {
                llama_moe_slot_runtime::impl::clear_layer_cache_locked(state);
            }
        }
        if (!window_mode) {
            pimpl->record_prefill_tail_locked(state, experts.data(), n_used, n_rows);
        }

        const int32_t w_il = state.window_width > 0
            ? state.window_width : (pimpl->decode_window + pimpl->prefetch_slots);
        const int32_t alloc_lo = window_mode ? state.window_start : 0;
        const int32_t alloc_hi = window_mode
            ? (state.window_start + w_il - (pimpl->prefetch_unified ? 0 : pimpl->prefetch_slots))
            : pimpl->n_slots;

        if (window_mode && decode && (pimpl->n_decode_step % lfu_decay_interval()) == 0) {
            pimpl->maybe_decay_lfu_locked(state, alloc_hi);
        }

        if (window_mode && n_rows == 1) {
            pimpl->miss_pos_steps++;
            for (size_t i = 0; i < count && i < 16; ++i) {
                const int32_t s = state.expert_to_slot[(size_t) experts[i]];
                if (s < 0 || state.slot_state[(size_t) s] != slot_status::kReady) {
                    pimpl->miss_pos[i]++;
                }
            }
        }

        std::vector<uint8_t> counted_unique((size_t) pimpl->n_expert, 0);
        for (size_t pos = 0; pos < count; ++pos) {
            const int32_t e = experts[pos];
            int32_t s = state.expert_to_slot[(size_t) e];
            if (s >= 0) {
                const slot_status st_code = state.slot_state[(size_t) s];
                raw_slots[pos]     = s;
                raw_gens[pos]      = state.slot_gen[(size_t) s];
                raw_was_ready[pos] = (st_code == slot_status::kReady) ? 1 : 0;
                state.slot_freq[(size_t) s] = std::min<uint32_t>(
                    UINT32_MAX - kLfuHitBoost, state.slot_freq[(size_t) s] + kLfuHitBoost);
                state.slot_age[(size_t) s]  = ++state.age;
                if (!counted_unique[(size_t) e]) {
                    counted_unique[(size_t) e] = 1;
                    if (st_code == slot_status::kReady) {
                        layer_ready_hits++;
                        if (window_mode && decode && pimpl->pin_hot_per_layer > 0 &&
                            !state.slot_static_pin[(size_t) s] &&
                            state.slot_freq[(size_t) s] >= kLfuInitBoost + 2 * kLfuHitBoost) {
                            const int32_t pin_cap = std::min<int32_t>(
                                pimpl->pin_hot_per_layer, std::max<int32_t>(0, (alloc_hi - alloc_lo) - n_used - 2));
                            if (state.pinned_hot_count < pin_cap) {
                                state.slot_static_pin[(size_t) s] = 1;
                                state.pinned_hot_count++;
                            }
                        }
                    } else {
                        layer_inflight_join++;
                    }
                }
                continue;
            }

            uint64_t gen = 0;
            s = pimpl->claim_expert_slot_locked(
                lk, state, e, alloc_lo, alloc_hi, pimpl->n_decode_step,
                &requested, keep.empty() ? nullptr : &keep, /*allow_wait_inflight=*/true, gen);
            if (s < 0) {
                throw std::runtime_error(format(
                    "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase window/bank",
                    layer, alloc_hi - alloc_lo));
            }
            raw_slots[pos]     = s;
            raw_gens[pos]      = gen;
            raw_was_ready[pos] = 0;
            counted_unique[(size_t) e] = 1;
            layer_sync_misses++;
            urgent_misses.push_back({ layer, e, s, gen, window_mode, /*urgent=*/true });
            miss_pairs.push_back({ e, s });
        }
        cur_seq = ++state.seq;
    }

    // 锁外把同步缺失作为最高优先级任务推入传输队列队首，使后台 worker 立即并发执行
    for (const auto & req : urgent_misses) {
        pimpl->transport->submit_load(req, [this](const llama_moe_slot_runtime::impl::expert_load_result & r) {
            pimpl->on_expert_io_complete(r, /*from_prefetch=*/false);
        });
    }

    // ── 3. 构造 (permuted_slot_ids, perm_idx) 与 Wave-A / Wave-B 票据划分 ────
    const bool wave_b_split = window_mode && has_perm_plane &&
                              pimpl->matmul_split > 0 && n_used > pimpl->matmul_split;
    const int32_t split_at  = wave_b_split ? (n_used - pimpl->matmul_split) : n_used;
    const bool do_permute   = has_perm_plane && wave_b_split && permute_ready_enabled();

    std::vector<int32_t> out_slots(count);
    std::vector<int32_t> out_perm(count);
    std::vector<llama_moe_slot_runtime::impl::slot_wait_ticket> wave_a_wait;
    std::vector<llama_moe_slot_runtime::impl::slot_wait_ticket> wave_b_wait;
    wave_a_wait.reserve(count);
    if (wave_b_split) {
        wave_b_wait.reserve((size_t) (n_rows * pimpl->matmul_split));
    }

    std::vector<int32_t> row_idx((size_t) n_used);
    for (int32_t r = 0; r < n_rows; ++r) {
        std::iota(row_idx.begin(), row_idx.end(), 0);
        const size_t base_pos = (size_t) r * (size_t) n_used;
        if (do_permute) {
            std::stable_partition(row_idx.begin(), row_idx.end(), [&](int32_t j) {
                return raw_was_ready[base_pos + (size_t) j] != 0;
            });
        }
        for (int32_t j = 0; j < n_used; ++j) {
            const int32_t orig_j = row_idx[(size_t) j];
            const size_t  src_p  = base_pos + (size_t) orig_j;
            const size_t  dst_p  = base_pos + (size_t) j;
            out_slots[dst_p] = raw_slots[src_p];
            out_perm[dst_p]  = orig_j;
            if (j < split_at) {
                wave_a_wait.push_back({ raw_slots[src_p], raw_gens[src_p] });
            } else {
                wave_b_wait.push_back({ raw_slots[src_p], raw_gens[src_p] });
            }
        }
    }

    {
        const int64_t tw0 = now_ns();
        pimpl->write_i32_plane(slot_out, 0, out_slots);
        if (has_perm_plane) {
            pimpl->write_i32_plane(slot_out, 1, out_perm);
        }
        pimpl->writeids_ns.fetch_add(now_ns() - tw0, std::memory_order_relaxed);
    }

    const int64_t t_before_wait = now_ns();
    const int64_t t_plan_ns     = t_before_wait - t_enter;

    // ── 4. 双水位门控 2*seq+1：仅等待前波 Wave-A 槽位就绪，放行尾波与 GPU 重叠 ──
    {
        std::unique_lock<std::mutex> lk(state.mutex);
        state.ready_cv.wait(lk, [&] {
            for (const auto & tk : wave_a_wait) {
                if (tk.slot >= 0 && tk.slot < (int32_t) state.slot_state.size() &&
                    state.slot_gen[(size_t) tk.slot] == tk.gen &&
                    state.slot_state[(size_t) tk.slot] != slot_status::kReady) {
                    return false;
                }
            }
            return true;
        });
        if (!window_mode) {
            pimpl->stage_prefill_seed_from_active_bank_locked(state);
        }
        state.wave_b_tickets = std::move(wave_b_wait);
        state.watermark      = wave_b_split ? (2 * cur_seq + 1) : (2 * cur_seq + 2);
        state.wave_a_launch_ns = now_ns();
    }

    // 本层 Prefill Bank 已就绪并将交由 GPU 执行大微批 MoE FFN (n_rows >= 512)，立即异步预取下一层全量专家至另一侧空闲 Ping-Pong Bank
    if (!window_mode && n_rows >= 512 && pimpl->prefill_pingpong && pimpl->lookahead_on) {
        int next_il = -1;
        for (int cand = layer + 1; cand <= pimpl->last_moe_layer; ++cand) {
            if (pimpl->layers[(size_t) cand].enabled) {
                next_il = cand;
                break;
            }
        }
        if (next_il >= 0 && pimpl->layers[(size_t) next_il].prefill_bank_id != state.prefill_bank_id) {
            pimpl->submit_prefill_layer_prefetch(next_il);
        }
    }

    const int64_t t_after_wait = now_ns();
    const int64_t t_wait_a_ns  = t_after_wait - t_before_wait;
    pimpl->install_ns.fetch_add(t_wait_a_ns, std::memory_order_relaxed);

    // ── 5. 缺页审计与流水线探针汇总 ─────────────────────────────────────────
    if (window_mode) {
        const uint64_t cur_mf = current_majflt();
        const uint64_t mf_delta = cur_mf >= pimpl->majflt_at_decode_start
            ? (cur_mf - pimpl->majflt_at_decode_start) : 0;
        pimpl->majflt_decode_delta.store(mf_delta, std::memory_order_relaxed);

        if (decode) {
            pimpl->prof.decode_layers.fetch_add(1, std::memory_order_relaxed);
            pimpl->prof.compute_pre_ns.fetch_add(t_compute_pre_ns, std::memory_order_relaxed);
            pimpl->prof.plan_ns.fetch_add(t_plan_ns, std::memory_order_relaxed);
            pimpl->prof.wait_a_ns.fetch_add(t_wait_a_ns, std::memory_order_relaxed);
            pimpl->prof.ready_hits.fetch_add((uint64_t) layer_ready_hits, std::memory_order_relaxed);
            pimpl->prof.inflight_joins.fetch_add((uint64_t) layer_inflight_join, std::memory_order_relaxed);
            pimpl->prof.sync_misses.fetch_add((uint64_t) layer_sync_misses, std::memory_order_relaxed);
            if (!wave_b_split) {
                pimpl->prof.write_csv_row(
                    pimpl->n_decode_step, layer,
                    t_compute_pre_ns, t_plan_ns, t_wait_a_ns, 0, 0,
                    layer_ready_hits, layer_inflight_join, layer_sync_misses,
                    pimpl->transport->queue_depth(), mf_delta);
            } else {
                std::lock_guard<std::mutex> lk(state.mutex);
                state.csv_pending        = true;
                state.csv_step           = pimpl->n_decode_step;
                state.csv_compute_pre_ns = t_compute_pre_ns;
                state.csv_plan_ns        = t_plan_ns;
                state.csv_wait_a_ns      = t_wait_a_ns;
                state.csv_ready_hits     = layer_ready_hits;
                state.csv_inflight_joins = layer_inflight_join;
                state.csv_sync_misses    = layer_sync_misses;
            }
        }
    }

    if (!miss_pairs.empty()) {
        const auto rs = llama_moe_slot_runtime::impl::accumulate_runs(miss_pairs);
        llama_moe_slot_runtime::impl::add_runs(pimpl->cur.runs, rs);
        llama_moe_slot_runtime::impl::add_runs(pimpl->g_runs, rs);
    }

    if (pimpl->sweep_fp) {
        if (decode) {
            std::vector<int32_t> used;
            for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                if (requested[(size_t) e]) used.push_back(e);
            }
            pimpl->sweep_write(layer, used, pimpl->sweep_pred[(size_t) layer]);
        } else {
            pimpl->sweep_write_prefill(layer, experts.data(), n_used, n_rows);
        }
    }

    size_t layer_miss_bytes = 0;
    if (!miss_pairs.empty()) {
        const size_t bpe = window_mode ? state.dec_pack_stride : state.pack_stride;
        layer_miss_bytes = miss_pairs.size() * bpe;
    }

    pimpl->cur.n_layers++;
    pimpl->cur.unique_sum        += n_unique;
    pimpl->cur.miss_sum          += layer_sync_misses;
    pimpl->cur.inflight_join_sum += layer_inflight_join;
    pimpl->cur.n_th               = les_io_threads();
    pimpl->cur.pack_layers       += state.pack_ok ? 1 : 0;
    pimpl->cur.wall_ns           += t_wait_a_ns;
    pimpl->cur.bytes             += layer_miss_bytes;
    if (window_mode && n_rows <= 1 && layer < (int) pimpl->miss_per_layer.size()) {
        pimpl->miss_per_layer[(size_t) layer] += (uint64_t) layer_sync_misses;
    }

    if (layer == pimpl->last_moe_layer) {
        const char * kind = n_tokens_ub <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens_ub <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
        if (llama_moe_slot_runtime::impl::should_log_ubatch(n_tokens_ub, idx)) {
            pimpl->flush_ubatch(kind, idx);
        } else {
            pimpl->cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (idx == 8 || (idx > 8 && (idx % 32) == 0)) {
            pimpl->log_io(kind);
        }
    }

    pimpl->prof.last_gpu_resume_ns = now_ns();
}

void llama_moe_slot_runtime::process_deferred(int layer) {
    if (layer < 0 || layer >= (int) pimpl->layers.size()) {
        return;
    }
    const int64_t t_enter = now_ns();
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        return;
    }

    int64_t  wave_a_gpu_ns = 0;
    bool     do_csv        = false;
    uint64_t csv_step      = 0;
    int64_t  cpre_ns = 0, pl_ns = 0, wa_ns = 0;
    int      c_hits = 0, c_joins = 0, c_miss = 0;
    {
        std::unique_lock<std::mutex> lk(st.mutex);
        if (st.wave_a_launch_ns > 0) {
            wave_a_gpu_ns = std::max<int64_t>(0, t_enter - st.wave_a_launch_ns);
        }
        if (!st.wave_b_tickets.empty()) {
            st.ready_cv.wait(lk, [&] {
                for (const auto & tk : st.wave_b_tickets) {
                    if (tk.slot >= 0 && tk.slot < (int32_t) st.slot_state.size() &&
                        st.slot_gen[(size_t) tk.slot] == tk.gen &&
                        st.slot_state[(size_t) tk.slot] != slot_status::kReady) {
                        return false;
                    }
                }
                return true;
            });
            st.wave_b_tickets.clear();
        }
        st.watermark = 2 * st.seq + 2;
        if (st.csv_pending) {
            do_csv   = true;
            csv_step = st.csv_step;
            cpre_ns  = st.csv_compute_pre_ns;
            pl_ns    = st.csv_plan_ns;
            wa_ns    = st.csv_wait_a_ns;
            c_hits   = st.csv_ready_hits;
            c_joins  = st.csv_inflight_joins;
            c_miss   = st.csv_sync_misses;
            st.csv_pending = false;
        }
    }

    const int64_t t_wait_b_ns = now_ns() - t_enter;
    pimpl->install_ns.fetch_add(t_wait_b_ns, std::memory_order_relaxed);
    pimpl->prof.wave_a_ns.fetch_add(wave_a_gpu_ns, std::memory_order_relaxed);
    pimpl->prof.wait_b_ns.fetch_add(t_wait_b_ns, std::memory_order_relaxed);
    if (do_csv) {
        const uint64_t mf_delta = pimpl->majflt_decode_delta.load(std::memory_order_relaxed);
        pimpl->prof.write_csv_row(
            csv_step, layer,
            cpre_ns, pl_ns, wa_ns, wave_a_gpu_ns, t_wait_b_ns,
            c_hits, c_joins, c_miss,
            pimpl->transport->queue_depth(), mf_delta);
    }
    pimpl->prof.last_gpu_resume_ns = now_ns();
}
