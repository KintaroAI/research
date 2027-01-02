// F649. Extend a frozen F639 graph's search after its original beam is exhausted.
// The original graph entry points, AVX callback and cap_run remain available.
#include "cap_index.cpp"

namespace pending {
using namespace cap;

struct Event {
    int32_t parent=-1, original_admit=-1, pending_admit=-1;
    int32_t step=-1, before=-1, attempts=-1, size=-1, rank=-1;
};
struct Extra {
    int64_t prefix_reads, prefix_expansions, base_expansions;
    int64_t old_checks, old_writes, pending_checks, pending_writes, result_checks, result_writes;
};
static_assert(sizeof(Event)==8*4 && sizeof(Extra)==9*8 && ef==32);

struct Item { Edge edge; unsigned call; };
template<unsigned width> struct Ranked {
    Item items[width];
    unsigned count = 0;

    bool insert(Item value, int64_t& checks, int64_t& writes) {
        unsigned pos = count;
        while (pos) {
            ++checks;
            if (!closer(value.edge, items[pos-1].edge)) break;
            if (pos<width) { items[pos]=items[pos-1]; ++writes; }
            --pos;
        }
        if (pos==width) return false;
        items[pos]=value;
        ++writes;
        if (count<width) ++count;
        return true;
    }

    Item pop(unsigned rank, int64_t& writes) {
        Item elt = items[rank];
        for (unsigned i=rank+1; i<count; ++i) {
            items[i-1]=items[i];
            ++writes;
        }
        --count;
        return elt;
    }
};

void run(Index& graph, const float* q, unsigned limit, bool shift, Result& output,
         Trace* trace, Event* events, Extra& x) {
    check(!graph.stock && graph.n && limit<=budget(graph.n), "invalid pending request");
    auto start = Clock::now();
    output = {};
    x = {};
    Counts& t = output.counts;
    CountedIP::calls = 0;
    graph.trace = trace;
    t.bound = t.budget = limit;
    t.level = graph.top;
    Id cur = graph.entry;
    const unsigned reserve = std::min(graph.n,4u);
    for (int l=graph.top; l>0; --l) {
        unsigned left = limit-t.upper;
        cur = graph.greedy(cur,l,none,q,std::min(upper_budget,left>reserve ? left-reserve : 0u),t);
    }
    std::fill_n(events,t.upper,Event{});
    Ranked<ef> active;
    Ranked<4> answer;
    graph.beam.count = 0;
    {
        Visited visited{graph.flags.get(),graph.touched,t};
        bool prefix = true, stopped = false;
        auto mark = [&] {
            x.prefix_reads = CountedIP::calls;
            x.prefix_expansions = x.base_expansions;
            prefix = false;
        };
        auto consider = [&](Id parent, Id id) {
            if (visited.seen(id)) return true;
            if (CountedIP::calls==limit) {
                ++t.base_stops;
                stopped = true;
                return false;
            }
            unsigned call = CountedIP::calls;
            Edge e{id, graph.dot(0,none,q,id,t)};
            visited.mark(id);
            Event& r=events[call];
            r = {};
            if (parent!=none) r.parent = int(parent);
            if (prefix) {
                auto writes = t.queue_writes;
                graph.beam.offer(e,t);
                r.original_admit = t.queue_writes!=writes;
            }
            r.pending_admit = active.insert({e,call},x.pending_checks,x.pending_writes);
            answer.insert({e,call},x.result_checks,x.result_writes);
            return true;
        };
        consider(none,cur);
        while (!stopped) {
            if (prefix) {
                // Any unexpanded member of the original best 32 was also in
                // the best 32 pending at every preceding offer, so it survived.
                Id chosen = graph.beam.take(t);
                if (chosen==none) {
                    mark();
                    if (CountedIP::calls==limit) break;
                } else {
                    check(active.count && active.items[0].edge.id==chosen,"lost prefix vertex");
                }
            }
            if (!active.count) break;
            unsigned size = active.count, rank = (!prefix && shift) ? size/2 : 0;
            Item item = active.pop(rank,x.pending_writes);
            Event& r = events[item.call];
            r.step = x.base_expansions++;
            r.before = CountedIP::calls;
            r.attempts = 0;
            r.size = size;
            r.rank = rank;
            ++t.expansions;
            graph.neighbors(item.edge.id,0,[&](Id j) {
                ++r.attempts;
                ++t.edge_reads;
                return consider(item.edge.id,j);
            });
        }
        if (prefix) mark(); // The cap interrupted an original expansion.
    }
    x.old_checks = t.queue_checks;
    x.old_writes = t.queue_writes;
    t.queue_checks += x.pending_checks + x.result_checks;
    t.queue_writes += x.pending_writes + x.result_writes;
    t.reads = CountedIP::calls;
    check(t.reads==t.upper+t.base && t.reads<=limit && t.visit_writes==t.visit_resets
          && t.visit_writes==t.base && x.prefix_reads<=t.reads, "pending work mismatch");
    for (unsigned i=0; i<answer.count; ++i) output.append(answer.items[i].edge);
    graph.trace = nullptr;
    t.ns = elapsed(start);
}
} // namespace pending

extern "C" const char* cap_pending(cap::Index* h, const float* q, unsigned limit, int shift,
                                    cap::Result* out, cap::Trace* trace,
                                    pending::Event* events, pending::Extra* extra) {
    return guard([&] {
        cap::check(h && q && out && trace && events && extra && (shift==0 || shift==1),
                   "invalid extension arguments");
        pending::run(*h,q,limit,shift!=0,*out,trace,events,*extra);
    });
}
