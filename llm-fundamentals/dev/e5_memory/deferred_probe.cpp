// F652. Synthetic traversal controls with the pinned SIMD function instrumented.
#include <cstdint>
static inline uint64_t kernel_calls = 0;
#include "deferred.cpp"
#include <iostream>
#include <set>

using namespace cap;

struct Trials {
    Result answer[3];
    Trace trace[3][max_search];
    deferred::Event events[3][max_search];
    deferred::Extra extra[3];
    unsigned popped[3][max_search];

    void test(Index& tree,const float* q,unsigned limit) {
        Result ref;
        Trace calls[max_search];
        pending::Event log[max_search];
        pending::Extra costs;
        auto start = kernel_calls;
        pending::run(tree,q,limit,false,ref,calls,log,costs);
        check(kernel_calls-start==uint64_t(ref.counts.reads),"reference kernel count");
        for (int a=0; a<3; ++a) {
            auto& ans = answer[a];
            auto& x = extra[a];
            auto t = trace[a];
            auto e = events[a];
            start = kernel_calls;
            deferred::run(tree,q,limit,deferred::Policy(a),ans,t,e,x);
            const auto& r = ans.counts;
            check(kernel_calls-start==uint64_t(r.reads) && r.reads<=limit &&
                  r.reads==r.base+r.upper && r.upper==ref.counts.upper &&
                  !memcmp(t,calls,r.upper*sizeof(Trace)), "kernel or descent");
            if (a==deferred::Pending) {
                // Compare every F649 counter except timing, and all eight event fields.
                Counts actual = r;
                actual.ns = ref.counts.ns;
                check(!memcmp(&actual,&ref.counts,sizeof(actual)) &&
                      !memcmp(t,calls,r.reads*sizeof(Trace)) &&
                      !memcmp(&x,&costs,sizeof(costs)), "F649 trace or work");
                for (int i=0; i<r.reads; ++i)
                    check(!memcmp(&e[i],&log[i],sizeof(log[i])),"F649 expansion");
            }
            std::vector<std::pair<float,int>> ordered;
            std::set<int> expanded;
            int rescues=0;
            for (int i=r.upper; i<r.reads; ++i) {
                ordered.emplace_back(t[i].distance,t[i].right);
                const auto& v = e[i];
                if (v.step>=0) {
                    check(v.step<x.base_expansions && expanded.insert(v.step).second &&
                          v.rank==0 && v.before>i && v.before<=r.reads &&
                          0<=v.attempts && v.attempts<=32 && 1<=v.size && v.size<=32,
                          "expansion metadata");
                    popped[a][v.step]=i;
                }
                if (v.fifo_step>=0) {
                    if (!rescues++) check(i==x.semantic_prefix_reads,"semantic cutoff");
                    check(a==deferred::Deferred && v.step>v.fifo_step && v.before==i+1 &&
                          v.size==1 && v.pending_admit==1 &&
                          std::abs(t[i].right-v.parent)==1,"rescue event");
                }
            }
            for (int i=r.upper; i<r.reads; ++i)
                if (e[i].fifo_step>=0)
                    check(e[i].parent==t[popped[a][e[i].fifo_step]].right,"rescue origin");
            check(expanded.size()==size_t(x.base_expansions) && x.rescues==rescues &&
                  (rescues || x.semantic_prefix_reads==r.reads) &&
                  (a==deferred::Deferred ? x.chain_attempts==x.fifo_writes &&
                   x.chain_reads==x.rescues : x.fifo_writes==0), "FIFO ledger");
            std::sort(ordered.begin(),ordered.end());
            check(ans.size==int(std::min<size_t>(ordered.size(),4)),"result size");
            for (int i=0; i<ans.size; ++i)
                check(ordered[i].second==int(ans.ids[i]) && ordered[i].first==ans.distances[i],
                      "top four");
        }
        // Last sees the same neighbors per completed expansion. Only the
        // expansion interrupted by the final novel neighbor can change the set.
        const auto& a = answer[0].counts;
        const auto& b = answer[1].counts;
        check(a.reads==b.reads && a.base_stops==b.base_stops &&
              extra[0].base_expansions==extra[1].base_expansions,"Last cutoff");
        for (int s=0; s<extra[0].base_expansions; ++s) {
            unsigned u = popped[0][s], v = popped[1][s];
            check(trace[0][u].right==trace[1][v].right && events[0][u].before==events[1][v].before,
                  "changed pop before cutoff");
            if (a.base_stops && s+1==extra[0].base_expansions) continue;
            int end = s+1<extra[0].base_expansions ? events[0][popped[0][s+1]].before : a.reads;
            std::vector<int> l,r;
            for (int j=events[0][u].before; j<end; ++j) {
                l.push_back(trace[0][j].right);
                r.push_back(trace[1][j].right);
            }
            std::sort(l.begin(),l.end());
            std::sort(r.begin(),r.end());
            check(l==r,"complete expansion changed candidate set");
        }
    }
};

static void fixtures() {
    Index g(80,624);
    g.n = 80;
    g.entry = 0;
    g.top = 0;
    std::fill_n(g.vectors.get(),g.n*width,0.f);
    for (Id i=0; i<g.n; ++i) {
        g.nodes[i]={};
        g.vectors[i*width]=.90f-i*.005f;
    }
    float q[width]{1};
    Trials test;
    auto& x = test.extra[2];
    auto t = test.trace[2];
    auto e = test.events[2];
    test.test(g,q,352);
    check(x.semantic_prefix_reads==1 && x.rescues==79 && x.fifo_skips==79 &&
          x.fifo_checks==158 && x.fifo_writes==158 && test.answer[2].counts.reads==80,
          "chain-only rescue");
    test.test(g,q,33);
    check(test.extra[0].prefix_reads==33 && !test.answer[0].counts.base_stops &&
          test.extra[0].base_expansions==32,"F649 exact-cap stop");

    // A deferred edge becomes redundant after another vertex discovers its
    // endpoint. The earliest expansion that queued a novel endpoint wins.
    g.n=8;
    auto link = [&](Id a,Id b) { g.nodes[a].base[g.nodes[a].count[0]++]={b,0}; };
    link(0,3);
    link(3,1);
    test.test(g,q,352);
    check(x.semantic_prefix_reads==3 && x.fifo_skips>0 && t[2].right==1 &&
          e[2].fifo_step==-1 && t[3].right==2 && e[3].parent==3 && e[3].fifo_step==1,
          "displaced and duplicate deferred links");
    g.nodes[0]={};
    g.nodes[3]={};
    link(1,6);
    g.vectors[6*width]=1;
    test.test(g,q,3);
    check(x.semantic_prefix_reads==1 && x.rescues==1 && t[1].right==1 &&
          e[1].fifo_step==0 && t[2].right==6 && e[2].fifo_step==-1 &&
          test.answer[2].ids[0]==6 && test.answer[0].ids[0]==0,"chronological bridge");

    g.entry=4;
    link(4,7);
    link(4,1);
    test.test(g,q,2);
    check(test.trace[0][1].right==3 && test.trace[1][1].right==7 && t[1].right==7 &&
          x.fifo_writes==0 && test.answer[2].counts.base_stops==1,"partial list");
    test.test(g,q,3);
    check(x.fifo_writes>=2 && x.rescues==0,"exact fit of semantic neighbors");
    for (Id i=0; i<g.n; ++i) g.vectors[i*width]=1;
    test.test(g,q,352);
    for (const auto& a : test.answer)
        for (Id j=0; j<4; ++j) check(a.ids[j]==j,"equal distances");
}

int main() {
    Index graph(512,624);
    std::mt19937 rng(652);
    std::uniform_real_distribution<float> uniform(-.06f,.06f);
    std::vector<float> data(512*width);
    for (auto& v : data) v=uniform(rng);
    Result a;
    for (unsigned i=0; i<512; ++i) graph.run(data.data()+i*width,true,budget(i+1),a);
    auto edges=graph.audit(data.data()).checked;
    Trials test;
    auto start=kernel_calls;
    float q[width];
    for (int i=0; i<128; ++i) {
        for (float& v : q) v=uniform(rng);
        test.test(graph,q,i<8 ? i : i%2 ? 352 : rng()%353);
    }
    fixtures();
    auto calls=kernel_calls-start;
    check(graph.audit(data.data()).checked==edges,"changed graph");
    std::cout<<"128 3 1 1 1 1 1 "<<calls<<' '<<sizeof(deferred::Fifo)<<std::endl;
}
