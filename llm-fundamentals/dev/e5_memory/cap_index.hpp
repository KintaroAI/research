#pragma once
// A bounded, serial HNSW variant. Stock hnswlib is used for its IP kernel
// and for read-only controls, never to insert into the bounded graph.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include "graph_counter.hpp"

namespace cap {
using Id = uint32_t;
using Clock = std::chrono::steady_clock;
constexpr Id none = UINT32_MAX;
constexpr unsigned width = CountedIP::width, max_n = 131072, max_height = 4;
constexpr unsigned ef = 32, upper_budget = 64, repair_budget = 64;
constexpr unsigned max_search = 1010, max_calls = max_search + 5*repair_budget;

inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline int log_size(unsigned n) { return n ? 31-__builtin_clz(n) : 0; }
inline int height(unsigned n) { return log_size(n)/4; }
inline unsigned budget(unsigned n) { return n ? 352+94*std::max(0, log_size(n)-10) : 0; }
inline int draw(std::default_random_engine& rng) {
    std::uniform_real_distribution<double> uniform(0.,1.);
    return static_cast<int>(-std::log(uniform(rng))*(1./std::log(16.)));
}
inline uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

// Keep this order synchronized with cap_index.FIELDS.
struct Counts {
    int64_t reads, ns, budget, bound, level, upper, base, repair;
    int64_t upper_stops, base_stops, repair_stops, expansions, edge_reads, edge_writes;
    int64_t queue_checks, queue_writes, visit_reads, visit_writes, visit_resets;
    int64_t cache_reads, offers, accepted, evicted, chain_edges, entry_updates, bytes_written;
};
static_assert(sizeof(Counts)==26*8);
struct Trace { int32_t level, left, right; float distance; };
struct Edge { Id id; float distance; };
static_assert(sizeof(Edge)==8 && sizeof(Trace)==16);
inline bool closer(Edge a, Edge b) {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
}
struct Result {
    Counts counts;
    int64_t size;
    Id ids[4];
    float distances[4];
    void append(Edge edge) {
        check(size < 4, "top four overflow");
        ids[size] = edge.id;
        distances[size++] = edge.distance;
    }
};
struct Node {
    Id level;
    unsigned count[max_height+1];
    Edge base[30], upper[max_height][16];
    Edge* links(unsigned l) { return l ? upper[l-1] : base; }
};
struct Selected { unsigned count; Edge edges[16]; };
struct Candidate { Edge edge; bool expanded; };
struct Beam {
    unsigned count;
    Candidate data[ef];
    void offer(Edge edge, Counts& t) {
        unsigned i = count;
        while (i) {
            ++t.queue_checks;
            if (!closer(edge, data[i-1].edge)) break;
            if (i<ef) { data[i] = data[i-1]; ++t.queue_writes; }
            --i;
        }
        if (i<ef) {
            data[i] = {edge, false};
            ++t.queue_writes;
            if (count < ef) ++count;
        }
    }
    Id take(Counts& t) {
        for (unsigned i=0; i<count; ++i) {
            ++t.queue_checks;
            if (data[i].expanded) continue;
            data[i].expanded = true;
            ++t.queue_writes;
            return data[i].edge.id;
        }
        return none;
    }
};

// The visited array never needs a generation reset. Clear precisely the
// entries marked at this level, even on an invalid floating-point result.
struct Visited {
    uint8_t* flags;
    Id* touched;
    Counts& t;
    unsigned used = 0;
    bool seen(Id id) { ++t.visit_reads; return flags[id]; }
    void mark(Id id) {
        check(used < max_search, "visited overflow");
        flags[id] = 1;
        touched[used++] = id;
        ++t.visit_writes;
    }
    ~Visited() {
        t.visit_resets += used;
        while (used) flags[touched[--used]] = 0;
    }
};
struct Header {
    uint32_t magic, version, n, seed, levels, entry;
    uint64_t edges;
};
static_assert(sizeof(Header)==32);
struct Audit {
    int64_t n, reachable, edges, checked, max_base_degree, max_upper_degree, chain_edges, level, ns;
};
struct Info {
    int64_t n, capacity, seed, level, entry, edges, chain_edges, size_bytes;
    int64_t allocated_bytes, scratch_bytes, setup_ns;
};
static_assert(sizeof(Info)==11*8 && sizeof(Audit)==9*8 && sizeof(Result)==31*8);

struct Index {
    CountedIP ip;
    std::unique_ptr<Graph> stock;
    std::unique_ptr<float[]> vectors;
    std::unique_ptr<Node[]> nodes;
    std::unique_ptr<uint8_t[]> flags;
    std::default_random_engine rng;
    unsigned capacity, seed, n = 0;
    int top = -1;
    Id entry = none;
    uint64_t edges = 0, lists = 0, setup_ns = 0, stock_bytes = 0;

    // Fixed scratch, private to the single serial stream.
    Id touched[max_search];
    Beam beam;
    Selected selected[max_height+1];
    Trace* trace = nullptr;
    Edge prefix[4];
    unsigned prefix_size, prefix_limit;

    Index(unsigned cap, unsigned seed, const char* path=nullptr, bool native=false);
    void save(const char* path);
    void load(const char* path);
    void load_stock(const char* path);
    Info info();
    Audit audit(const float* originals);
    static float stock_dot(const void* a, const void* b, const void* param);
    void probe(const float* row, unsigned limit, Result& full, Result& cut, Trace* events);

    const float* row(Id id) {
        return stock ? reinterpret_cast<const float*>(stock->getDataByInternalId(id))
                     : vectors.get() + size_t(id)*width;
    }
    unsigned level(Id id) { return stock ? stock->element_levels_[id] : nodes[id].level; }
    template<class F> void neighbors(Id id, unsigned l, F visit) {
        if (stock) {
            auto* links = stock->get_linklist_at_level(id, l);
            unsigned len = stock->getListCount(links);
            for (unsigned i=0; i<len; ++i) if (!visit(links[i+1])) return;
        } else {
            if (!l && id && !visit(id-1)) return;
            if (!l && id+1<n && !visit(id+1)) return;
            Node& v = nodes[id];
            for (unsigned i=0; i<v.count[l]; ++i)
                if (!visit(v.links(l)[i].id)) return;
        }
    }

    float dot(int l, Id left, const float* a, Id right, Counts& t, bool repair=false) {
        // The stage-specific limits are checked by the callers before every call.
        check(CountedIP::calls < uint64_t(t.bound), "comparison bound");
        float d = ip.measured(a,row(right),ip.get_dist_func_param());
        check(std::isfinite(d), "nonfinite distance");
        if (trace) trace[CountedIP::calls-1] = {l,left==none ? -1 : int(left),int(right),d};
        if (repair) ++t.repair;
        else if (l) ++t.upper;
        else ++t.base;
        return d;
    }

    // Charge a fresh entry call at each upper level. A partially scanned
    // list still contributes its last allowed score to the descent.
    Id greedy(Id cur, int l, Id left, const float* q, unsigned remaining, Counts& t) {
        if (!remaining) { ++t.upper_stops; return cur; }
        float best = dot(l,left,q,cur,t);
        --remaining;
        for (;;) {
            Id prev = cur;
            bool stopped = false;
            ++t.expansions;
            neighbors(prev,l,[&](Id j) {
                ++t.edge_reads;
                if (!remaining) { ++t.upper_stops; stopped = true; return false; }
                float d = dot(l,left,q,j,t);
                --remaining;
                if (d < best) { cur = j; best = d; }
                return true;
            });
            if (stopped || cur == prev) return cur;
        }
    }

    Id explore(Id start, int l, Id left, const float* q, unsigned remaining, Counts& t) {
        beam.count = 0;
        Visited visited{flags.get(), touched, t};
        bool stopped = false;
        auto consider = [&](Id id) {
            if (visited.seen(id)) return true;
            if (!remaining) {
                ++(l ? t.upper_stops : t.base_stops);
                stopped = true;
                return false;
            }
            --remaining;
            float d = dot(l,left,q,id,t);
            visited.mark(id);
            beam.offer({id,d},t);
            return true;
        };
        consider(start);
        while (!stopped) {
            Id cur = beam.take(t);
            if (cur == none) break;
            ++t.expansions;
            neighbors(cur,l,[&](Id j){ ++t.edge_reads; return consider(j); });
        }
        return beam.count ? beam.data[0].edge.id : start;
    }

    void diversify(int l, Counts& t) {
        auto& choices = selected[l];
        unsigned remaining = repair_budget;
        bool fallback = false;
        for (unsigned i=0; i<beam.count && choices.count<16; ++i) {
            Edge candidate = beam.data[i].edge;
            if (!l && candidate.id+1==n) continue;  // implicit predecessor
            bool good = true;
            // As in getNeighborsByHeuristic2, short lists need no thinning.
            if (beam.count>=16 && !fallback) {
                for (unsigned j=0; j<choices.count; ++j) {
                    if (!remaining) { fallback = true; ++t.repair_stops; break; }
                    --remaining;
                    Id accepted = choices.edges[j].id;
                    if (dot(l,accepted,row(accepted),candidate.id,t,true) < candidate.distance) {
                        good = false;
                        break;
                    }
                }
            }
            if (good) choices.edges[choices.count++] = candidate;
        }
    }

    void store(Id id, unsigned l, Edge edge, Counts& t) {
        Node& node = nodes[id];
        Edge* links = node.links(l);
        unsigned& count = node.count[l];
        unsigned slot = count;
        if (count == (l ? 16u : 30u)) {
            // Full reciprocal list. Cache each inspected distance, then
            // replace only the single worst neighbor if the offer improves it.
            slot = 0;
            Edge worst = links[0];
            ++t.cache_reads;
            for (unsigned i=1; i<count; ++i) {
                Edge existing = links[i];
                ++t.cache_reads;
                if (closer(worst,existing)) { worst = existing; slot = i; }
            }
            if (!closer(edge,worst)) return;
            ++t.evicted;
        } else {
            ++count;
            ++edges;
            t.bytes_written += sizeof(count) + sizeof(edges);
        }
        links[slot] = edge;
        t.bytes_written += sizeof(Edge);
        ++t.edge_writes;
        if (id != n) ++t.accepted;
    }

    void publish(const float* q, unsigned l, Counts& t) {
        std::memcpy(vectors.get()+size_t(n)*width,q,width*sizeof(float));
        Node& add = nodes[n];
        add = {};
        add.level = l;
        lists += l+1;
        t.bytes_written += width*sizeof(float)+sizeof(Node)+sizeof(add.level)+sizeof(lists);
        if (n) t.chain_edges = 2;
        for (unsigned k=0; k<=l; ++k) {
            const auto& choices = selected[k];
            for (unsigned i=0; i<choices.count; ++i) {
                Edge e = choices.edges[i];
                ++t.offers;
                store(n,k,e,t);
                store(e.id,k,{n,e.distance},t);
            }
        }
        if (int(l)>top) {
            entry = n;
            top = l;
            ++t.entry_updates;
            t.bytes_written += sizeof(top)+sizeof(entry);
        }
        ++n;
        t.bytes_written += sizeof(n);
    }

    void run(const float* q, bool add, unsigned limit, Result& answer, Trace* events=nullptr) {
        check(!add || (!stock && n<capacity), "cannot append");
        unsigned visible = n + unsigned(add);
        check(limit<=budget(visible), "budget increased");
        auto start = Clock::now();
        CountedIP::calls = 0;
        trace = events;
        answer = {};
        Counts& t = answer.counts;
        t.budget = limit;
        t.bound = limit + (add ? repair_budget*(height(visible)+1) : 0);
        auto next = rng;
        int join = add ? std::min(draw(next),height(visible)) : -1;
        t.level = add ? join : top;
        for (int l=0; l<=join; ++l) selected[l].count = 0;
        Id cur = entry, left = add ? n : none;
        for (int l=top; l>=0; --l) {
            unsigned remaining = limit - (t.upper + t.base);
            if (l) {
                unsigned reserve = std::min(n,4u);
                remaining = std::min(upper_budget,remaining>reserve ? remaining-reserve : 0u);
            }
            if (l && l>join) cur = greedy(cur,l,left,q,remaining,t);
            else {
                cur = explore(cur,l,left,q,remaining,t);
                if (add) diversify(l,t);
            }
        }
        t.reads = CountedIP::calls;
        check(t.reads==t.upper+t.base+t.repair && t.upper+t.base<=t.budget &&
              t.reads<=t.bound && t.visit_writes==t.visit_resets, "count mismatch");
        if (add) {
            publish(q,join,t);
            rng = next;
        } else if (n) {
            for (unsigned i=0; i<std::min(beam.count,4u); ++i) answer.append(beam.data[i].edge);
        }
        t.ns = elapsed(start);
    }
};
} // namespace cap
