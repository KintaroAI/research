// Synthetic probe compiled against a second, instrumented copy of space_ip.h.
#include <cstdint>
static inline uint64_t kernel_calls = 0;
#include "cap_index.cpp"
#include <iostream>

using namespace cap;

static void verify_counts(Index& graph, const float* q, bool add, unsigned b, Result& ans) {
    auto before = kernel_calls;
    graph.run(q,add,b,ans);
    const auto& c = ans.counts;
    check(kernel_calls-before==uint64_t(c.reads) && c.upper+c.base+c.repair==c.reads,
          "AVX kernel count");
    check(c.reads<=c.bound && c.upper+c.base<=c.budget &&
          c.repair<=(add ? 64*(c.level+1) : 0) &&
          c.accepted<=c.offers && c.evicted<=c.accepted &&
          c.edge_writes==c.offers+c.accepted && c.visit_writes==c.visit_resets,
          "work accounting");
}

// A path with four artificially tall levels exercises every descent
// cap in one operation. No such fixture is persisted or used for scoring.
static void greedy_chain() {
    Index graph(300,624);
    Result ans;
    float q[width]{1};
    Trace trace[max_calls];
    for (unsigned j=0; j<300; ++j) {
        float x[width]{float(j)/300};
        verify_counts(graph,x,true,0,ans);
        Node& v = graph.nodes[j];
        v.level = max_height;
        if (j+1<300) for (unsigned l=1; l<=max_height; ++l) {
            v.links(l)[0] = {j+1,0};
            v.count[l] = 1;
        }
    }
    graph.top=max_height;
    graph.entry=0;
    graph.run(q,false,352,ans,trace);
    check(ans.counts.upper==256 && ans.counts.upper_stops==4 &&
          trace[256].right==252 && ans.size==4 && ans.ids[0]==299,"partial descent");
    graph.run(q,false,4,ans,trace);
    check(ans.counts.upper==0 && ans.counts.base==4 && ans.counts.base_stops==1 &&
          ans.ids[0]==3 && ans.size==4,"base call reservation");
}

static void reset_and_ties() {
    Index graph(4,624);
    Result ans;
    float q[width]{1};
    for (int j=0; j<4; ++j) verify_counts(graph,q,true,352,ans);
    for (int j=0; j<65537; ++j) {
        verify_counts(graph,q,false,352,ans);
        check(ans.size==4 && ans.counts.visit_writes==4 && ans.counts.reads==4,"reset count");
        for (unsigned k=0; k<4; ++k)
            check(ans.ids[k]==k && ans.distances[k]==0,"tied neighbors");
    }
}

int main() {
    Index graph(512,624);
    std::mt19937 rng(624);
    std::uniform_real_distribution<float> dist(-.06f,.06f);
    std::vector<float> x(512*width);
    for (float& v : x) v=dist(rng);
    uint64_t writes=0, reads=0, maintenance=0, saturated=0, fallback=0;
    Result ans;
    for (unsigned i=0; i<512; ++i) {
        verify_counts(graph,x.data()+i*width,true,budget(i+1),ans);
        writes+=ans.counts.reads;
        maintenance+=ans.counts.repair;
        saturated+=ans.counts.cache_reads;
        fallback+=ans.counts.repair_stops;
    }
    for (int i=0; i<49; ++i) {
        verify_counts(graph,x.data()+i*width,false,budget(512),ans);
        reads+=ans.counts.reads;
        check(ans.size==4,"result count");
    }
    auto audit = graph.audit(x.data());
    check(maintenance && saturated && fallback && audit.checked>0 && audit.reachable==512,
          "unexercised repair");
    greedy_chain();
    reset_and_ties();
    std::cout << 512 << ' ' << 49 << ' ' << writes << ' ' << reads << ' ' << maintenance
              << ' ' << audit.checked << ' ' << 65537 << std::endl;
}
