// F652. Change only the query-time schedule of the implicit chronological edges.
// Keep the pinned F649 and F639 entry points in the same translation unit.
#include "pending.cpp"

namespace deferred {
using namespace cap;

enum Policy { Pending, Last, Deferred };
enum Kind { Entry, Semantic, Chain };

struct Event {
    int32_t parent=-1, original_admit=-1, pending_admit=-1;
    int32_t step=-1, before=-1, attempts=-1, size=-1, rank=-1, fifo_step=-1;
};
struct Extra {
    int64_t prefix_reads, prefix_expansions, base_expansions;
    int64_t old_checks, old_writes, pending_checks, pending_writes, result_checks, result_writes;
    int64_t semantic_attempts, semantic_reads, chain_attempts, chain_reads;
    int64_t fifo_checks, fifo_writes, fifo_skips, fifo_peak, rescues, semantic_prefix_reads;
};
static_assert(sizeof(Event)==9*4 && sizeof(Extra)==19*8);

// At most two entries per scored vertex. Pack the originating step, 17-bit
// arrival ID and edge direction in one word. A deferred ID is not visited.
struct Fifo {
    static_assert(max_n<=(1u<<17) && max_search<=(1u<<14));
    uint32_t items[2*max_search], head=0, tail=0;
    void push(Id parent, bool right, unsigned step, Extra& x) {
        check(tail<2*max_search,"chain queue overflow");
        items[tail++] = (step<<18) | (parent<<1) | unsigned(right);
        ++x.fifo_writes;
        x.fifo_peak = std::max<int64_t>(x.fifo_peak,tail-head);
    }
    bool empty() const { return head==tail; }
};
static_assert(sizeof(Fifo)==8088);

void run(Index& graph, const float* q, unsigned limit, Policy policy, Result& output,
         Trace* trace, Event* events, Extra& x) {
    check(!graph.stock && graph.n && limit<=budget(graph.n),"invalid deferred request");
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
    pending::Ranked<ef> active;
    pending::Ranked<4> answer;
    Fifo fifo;
    graph.beam.count = 0;
    {
        Visited visited{graph.flags.get(),graph.touched,t};
        bool prefix = true, stopped = false;
        auto mark = [&] {
            x.prefix_reads = CountedIP::calls;
            x.prefix_expansions = x.base_expansions;
            prefix = false;
        };
        auto consider = [&](Id parent, Id id, Kind kind, int rescue=-1) {
            if (visited.seen(id)) {
                if (rescue>=0) ++x.fifo_skips;
                return;
            }
            if (CountedIP::calls==limit) {
                ++t.base_stops;
                stopped = true;
                return;
            }
            const unsigned call = CountedIP::calls;
            if (kind==Semantic) ++x.semantic_reads;
            if (kind==Chain) ++x.chain_reads;
            if (rescue>=0 && x.rescues++==0) x.semantic_prefix_reads = call;
            Edge e{id,graph.dot(0,none,q,id,t)};
            visited.mark(id);
            Event& r = events[call];
            r = {};
            if (parent!=none) r.parent = int(parent);
            r.fifo_step = rescue;
            if (prefix) {
                auto writes = t.queue_writes;
                graph.beam.offer(e,t);
                r.original_admit = t.queue_writes!=writes;
            }
            r.pending_admit = active.insert({e,call},x.pending_checks,x.pending_writes);
            answer.insert({e,call},x.result_checks,x.result_writes);
        };
        consider(none,cur,Entry);
        while (!stopped) {
            // Preserve the original beam ledger, including its exact-cap exit.
            if (prefix) {
                Id chosen = graph.beam.take(t);
                if (chosen==none) {
                    mark();
                    if (CountedIP::calls==limit) break;
                } else {
                    check(active.count && active.items[0].edge.id==chosen,"lost prefix vertex");
                }
            }
            if (!active.count) {
                if (CountedIP::calls==limit) break;
                while (!active.count && !fifo.empty()) {
                    uint32_t packed = fifo.items[fifo.head++];
                    ++x.fifo_checks;
                    Id parent = (packed>>1)&0x1ffffu;
                    consider(parent,(packed&1u) ? parent+1 : parent-1,Chain,int(packed>>18));
                }
                if (!active.count) break;
            }
            unsigned size = active.count;
            auto item = active.pop(0,x.pending_writes);
            Id id = item.edge.id;
            Event& r = events[item.call];
            r.step = x.base_expansions++;
            r.before = CountedIP::calls;
            r.attempts = 0;
            r.size = size;
            r.rank = 0;
            ++t.expansions;
            auto chain = [&](bool right) {
                ++r.attempts;
                ++t.edge_reads;
                ++x.chain_attempts;
                if (policy==Deferred) fifo.push(id,right,r.step,x);
                else consider(id,right ? id+1 : id-1,Chain);
            };
            auto chronological = [&] {
                if (id) chain(false);
                if (!stopped && id+1<graph.n) chain(true);
            };
            if (policy==Pending) chronological();
            const auto& node = graph.nodes[id];
            for (unsigned j=0; !stopped && j<node.count[0]; ++j) {
                ++r.attempts;
                ++t.edge_reads;
                ++x.semantic_attempts;
                consider(id,node.base[j].id,Semantic);
            }
            if (!stopped && policy!=Pending) chronological();
        }
        if (prefix) mark();
    }
    x.old_checks = t.queue_checks;
    x.old_writes = t.queue_writes;
    t.queue_checks += x.pending_checks + x.result_checks + x.fifo_checks;
    t.queue_writes += x.pending_writes + x.result_writes + x.fifo_writes;
    t.reads = CountedIP::calls;
    if (!x.rescues) x.semantic_prefix_reads = t.reads;
    check(t.reads==t.upper+t.base && t.reads<=limit && t.base==t.visit_writes &&
          t.visit_writes==t.visit_resets && x.prefix_reads<=t.reads &&
          t.base==x.semantic_reads+x.chain_reads+(t.base>0) &&
          x.fifo_checks==x.fifo_skips+x.rescues &&
          t.visit_reads==1+x.semantic_attempts+x.chain_attempts-x.fifo_writes+x.fifo_checks,
          "deferred accounting");
    for (unsigned i=0; i<answer.count; ++i) output.append(answer.items[i].edge);
    graph.trace = nullptr;
    t.ns = elapsed(start);
}
} // namespace deferred

extern "C" const char* cap_deferred(cap::Index* h, const float* q, unsigned limit, int policy,
                                     cap::Result* out, cap::Trace* trace,
                                     deferred::Event* events, deferred::Extra* extra) {
    return guard([&] {
        cap::check(h && q && out && trace && events && extra && 0<=policy && policy<=2,
                   "invalid deferred arguments");
        deferred::run(*h,q,limit,deferred::Policy(policy),*out,trace,events,*extra);
    });
}
