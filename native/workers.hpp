#pragma once

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

// The calling thread owns one partition. Workers never touch Python objects.
// Each invocation waits for all partitions, even when one throws.
class Workers {
    std::mutex submission, mutex;
    std::condition_variable ready, finished;
    std::vector<std::thread> team;
    std::function<void(size_t)> task;
    std::exception_ptr error;
    size_t generation = 0, pending = 0;
    bool stopping = false;

    void execute(size_t slot) {
        try {
            task(slot);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
        }
    }

    void work(size_t slot) {
        size_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || seen != generation; });
            if (stopping) return;
            seen = generation;
            lock.unlock();
            execute(slot);
            lock.lock();
            if (--pending == 0) finished.notify_one();
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : team) thread.join();
    }

public:
    explicit Workers(int threads) {
        if (threads < 1 || threads > 64) throw std::invalid_argument("Expected 1 to 64 threads");
        try {
            for (int i = 1; i < threads; ++i) team.emplace_back(&Workers::work, this, i);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Workers() { stop(); }
    size_t size() const { return team.size() + 1; }

    template<class F>
    void ranges(size_t n, F f) {
        if (team.empty() || n < 2) return f(0, n);
        std::lock_guard<std::mutex> serial(submission);
        std::unique_lock<std::mutex> lock(mutex);
        task = [&](size_t i) { f(n * i / size(), n * (i + 1) / size()); };
        error = nullptr;
        pending = team.size();
        ++generation;
        lock.unlock();
        ready.notify_all();
        execute(0);
        lock.lock();
        finished.wait(lock, [&] { return !pending; });
        task = {};
        if (error) std::rethrow_exception(error);
    }
};
