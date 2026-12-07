#include "m4_pool.hpp"

#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace ornith {

static inline void cpu_pause() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

M4ThreadPool::M4ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t] { worker_loop(t); });
    }
}

M4ThreadPool::~M4ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        stop_.store(true, std::memory_order_release);
    }
    sleep_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void M4ThreadPool::worker_loop(int tid) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint64_t seen_epoch = 0;

    for (;;) {
        // Hybrid spin before sleeping on condvar: eliminates Darwin wake latency across intra-layer barriers
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen_epoch) {
            int spins = 0;
            while (cur == seen_epoch && !stop_.load(std::memory_order_relaxed) && spins < 4000) {
                cpu_pause();
                cur = epoch_.load(std::memory_order_acquire);
                ++spins;
            }
            if (cur == seen_epoch) {
                std::unique_lock<std::mutex> lock(sleep_mtx_);
                n_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                sleep_cv_.wait(lock, [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           epoch_.load(std::memory_order_seq_cst) != seen_epoch;
                });
                n_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_epoch = cur;

        if (is_per_thread_) {
            (*thread_fn_)(tid, n_threads_);
        } else {
            const int64_t total = task_total_;
            const int64_t min_tile = task_tile_;
            for (;;) {
                int64_t start = cursor_.load(std::memory_order_relaxed);
                if (start >= total) break;
                int64_t rem = total - start;
                // Guided/tapered dynamic tile capped at 512 so E-cores never hold huge chunks at the tail
                int64_t chunk = std::min<int64_t>(512, std::max(min_tile, rem / (n_threads_ * 3)));
                if (chunk > rem) chunk = rem;
                int64_t got = cursor_.fetch_add(chunk, std::memory_order_relaxed);
                if (got >= total) break;
                int64_t end = std::min(total, got + chunk);
                (*range_fn_)(tid, got, end);
            }
        }

        active_workers_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void M4ThreadPool::parallel_for(int64_t total, int64_t min_tile,
                                const std::function<void(int, int64_t, int64_t)>& fn) {
    if (total <= 0) return;
    if (n_threads_ == 1 || total <= min_tile) {
        fn(0, 0, total);
        return;
    }

    task_total_ = total;
    task_tile_ = std::max<int64_t>(1, min_tile);
    is_per_thread_ = false;
    range_fn_ = &fn;
    cursor_.store(0, std::memory_order_relaxed);
    active_workers_.store(n_threads_ - 1, std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (n_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        sleep_cv_.notify_all();
    }

    // Main thread (tid = 0) works too
    for (;;) {
        int64_t start = cursor_.load(std::memory_order_relaxed);
        if (start >= total) break;
        int64_t rem = total - start;
        int64_t chunk = std::min<int64_t>(512, std::max(task_tile_, rem / (n_threads_ * 3)));
        if (chunk > rem) chunk = rem;
        int64_t got = cursor_.fetch_add(chunk, std::memory_order_relaxed);
        if (got >= total) break;
        int64_t end = std::min(total, got + chunk);
        fn(0, got, end);
    }

    while (active_workers_.load(std::memory_order_acquire) > 0) {
        cpu_pause();
    }
}

void M4ThreadPool::parallel_threads(const std::function<void(int, int)>& fn) {
    if (n_threads_ == 1) {
        fn(0, 1);
        return;
    }

    is_per_thread_ = true;
    thread_fn_ = &fn;
    active_workers_.store(n_threads_ - 1, std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (n_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(sleep_mtx_);
        sleep_cv_.notify_all();
    }

    fn(0, n_threads_);

    while (active_workers_.load(std::memory_order_acquire) > 0) {
        cpu_pause();
    }
}

AsyncExpertPrefetcher::AsyncExpertPrefetcher(int n_threads) {
    if (n_threads > 0) {
        start(n_threads);
    }
}

AsyncExpertPrefetcher::~AsyncExpertPrefetcher() {
    stop();
}

void AsyncExpertPrefetcher::start(int n_threads) {
    stop();
    if (n_threads <= 0) return;
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = false;
    queue_.clear();
    head_ = 0;
    for (int i = 0; i < n_threads; ++i) {
        workers_.emplace_back([this] { run(); });
    }
}

void AsyncExpertPrefetcher::stop() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    queue_.clear();
    head_ = 0;
}

void AsyncExpertPrefetcher::prefetch_ranges(const void* const* addrs, const size_t* lens, int count) {
    if (workers_.empty() || count <= 0) return;
    std::unique_lock<std::mutex> lock(mtx_, std::try_to_lock);
    if (!lock.owns_lock()) return; // never block compute thread
    if (queue_.size() - head_ > 512) {
        queue_.clear();
        head_ = 0;
    }
    for (int i = 0; i < count; ++i) {
        queue_.push_back({reinterpret_cast<uintptr_t>(addrs[i]), lens[i]});
    }
    cv_.notify_all();
}

void AsyncExpertPrefetcher::run() {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_.wait(lock, [&] { return stop_ || head_ < queue_.size(); });
            if (stop_) return;
            j = queue_[head_++];
            if (head_ == queue_.size()) {
                queue_.clear();
                head_ = 0;
            }
        }
        const uintptr_t p0 = j.addr & ~(page - 1);
        const uintptr_t p1 = (j.addr + j.len + page - 1) & ~(page - 1);
        madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
    }
}

} // namespace ornith
