#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ornith {

// Asymmetric work-stealing thread pool designed for Apple Silicon M4 (4 P-cores + 6 E-cores).
// Unlike static N/8 splits where P-cores stall waiting on E-cores at every barrier,
// threads pull small cache-friendly tiles dynamically from an atomic cursor.
class M4ThreadPool {
public:
    explicit M4ThreadPool(int n_threads = 8);
    ~M4ThreadPool();

    M4ThreadPool(const M4ThreadPool&) = delete;
    M4ThreadPool& operator=(const M4ThreadPool&) = delete;

    int num_threads() const { return n_threads_; }

    // Runs fn(tid, start, end) across tiles of [0, total) on main thread + (n_threads - 1) workers.
    // min_tile controls granularity; larger tasks automatically start with medium tiles and shrink
    // near the tail so fast P-cores naturally absorb ~2.5x work while finishing simultaneously with E-cores.
    void parallel_for(int64_t total, int64_t min_tile, const std::function<void(int, int64_t, int64_t)>& fn);

    // Simple per-thread partition when each thread owns independent state/heads.
    void parallel_threads(const std::function<void(int, int)>& fn);

private:
    void worker_loop(int tid);

    int n_threads_;
    std::vector<std::thread> workers_;

    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> active_workers_{0};
    std::atomic<int> n_sleeping_{0};
    std::atomic<bool> stop_{false};

    // Task descriptor valid during active epoch
    std::atomic<int64_t> cursor_{0};
    int64_t task_total_{0};
    int64_t task_tile_{1};
    bool is_per_thread_{false};
    const std::function<void(int, int64_t, int64_t)>* range_fn_{nullptr};
    const std::function<void(int, int)>* thread_fn_{nullptr};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
};

// Lightweight non-blocking 2-thread I/O prefetcher (never blocks compute threads).
class AsyncExpertPrefetcher {
public:
    explicit AsyncExpertPrefetcher(int n_threads = 0);
    ~AsyncExpertPrefetcher();

    void start(int n_threads);
    void stop();
    bool enabled() const { return !workers_.empty(); }

    void prefetch_ranges(const void* const* addrs, const size_t* lens, int count);

private:
    struct Job {
        uintptr_t addr;
        size_t len;
    };

    void run();

    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<Job> queue_;
    size_t head_ = 0;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

} // namespace ornith
