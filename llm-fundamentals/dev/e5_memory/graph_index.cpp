// F631 serial C interface. Only the wrapper is instrumented in this build.
#include <chrono>
#include <cmath>
#include <memory>
#include <queue>
#include <string>
#include "graph_counter.hpp"

using Clock = std::chrono::steady_clock;
using Queue = std::priority_queue<std::pair<float,size_t>>;
constexpr size_t limit = 131072;
static_assert(sizeof(size_t) == 8);

struct Index {
    CountedIP ip;
    std::unique_ptr<Graph> h;
};

struct Result {
    uint64_t calls, ns, count;
    size_t labels[4];
    float distances[4];

    void unpack(Queue& queue) {
        count = queue.size();
        if (count > 4) throw std::runtime_error("too many results");
        // Native HNSW returns the farthest retained neighbor first.
        while (!queue.empty()) {
            size_t j = queue.size()-1;
            labels[j] = queue.top().second;
            distances[j] = queue.top().first;
            queue.pop();
        }
    }

    void finish(Clock::time_point start) {
        ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        calls = CountedIP::calls;
    }
};

template<class F> static const char* guarded(F action) noexcept {
    static thread_local std::string error;
    try {
        action();
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    } catch (...) {
        return "unknown HNSW exception";
    }
}

extern "C" {
const char* graph_open(Index** handle, size_t cap, size_t seed, const char* path) {
    return guarded([&] {
        if (!cap || cap > limit) throw std::runtime_error("invalid capacity");
        auto index = std::make_unique<Index>();
        if (!path) {
            index->h = std::make_unique<Graph>(&index->ip,cap,16,200,seed);
        } else {
            index->h = std::make_unique<Graph>(&index->ip,std::string(path),false,cap);
            auto& h = *index->h;
            // hnswlib omits the random engine in snapshots. All F631 labels
            // are new and consecutive, consuming one level draw per insertion.
            h.level_generator_.seed(seed);
            for (size_t i=0; i<h.getCurrentElementCount(); ++i) {
                if (h.getExternalLabel(i) != i ||
                    h.getRandomLevel(h.mult_) != h.element_levels_[i])
                    throw std::runtime_error("invalid snapshot labels or seed");
            }
        }
        *handle = index.release();
    });
}

const char* graph_add(Index* index, size_t id, const float* row, Result* result) {
    return guarded([&] {
        auto& h = *index->h;
        if (id != h.getCurrentElementCount() || id >= h.getMaxElements())
            throw std::runtime_error("invalid insertion address");
        CountedIP::calls = 0;
        auto start = Clock::now();
        h.addPoint(row,id);
        result->finish(start);
    });
}

const char* graph_search(Index* index, const float* row, size_t ef, Result* result) {
    return guarded([&] {
        auto& h = *index->h;
        if (ef < 4 || ef > limit) throw std::runtime_error("invalid search width");
        h.setEf(ef);
        CountedIP::calls = 0;
        auto start = Clock::now();
        auto queue = h.searchKnn(row,4);
        result->unpack(queue);
        result->finish(start);
    });
}

// Diagnostic scan only. Use exactly the same AVX accumulation as the graph
// and keep the smaller label for equal distances.
const char* graph_scan(const float* x, size_t n, const float* row, Result* result) {
    return guarded([&] {
        if (n > limit) throw std::runtime_error("invalid scan size");
        CountedIP ip;
        Queue queue;
        CountedIP::calls = 0;
        auto start = Clock::now();
        for (size_t i=0; i<n; ++i) {
            float d = ip.measured(row,x + i*ip.width,ip.get_dist_func_param());
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite distance");
            if (queue.size() < 4) queue.emplace(d,i);
            else if (d < queue.top().first) {
                queue.pop();
                queue.emplace(d,i);
            }
        }
        result->unpack(queue);
        result->finish(start);
    });
}

const char* graph_save(Index* index, const char* path) {
    return guarded([&] { index->h->saveIndex(path); });
}

int graph_level(Index* index) { return index->h->maxlevel_; }
size_t graph_bytes(Index* index) { return index->h->indexFileSize(); }
void graph_close(Index* index) { delete index; }
}
