// Tests against a private instrumented copy of the pinned AVX header.
#include <cstdint>
static inline uint64_t kernel_calls = 0;
#include "pending.cpp"
#include <iostream>
using namespace cap;

static void top4(const Result& r, const Trace* trace) {
    std::vector<std::pair<float,int>> seen;
    for (int i=0; i<r.counts.reads; ++i)
        if (!trace[i].level) seen.emplace_back(trace[i].distance,trace[i].right);
    std::sort(seen.begin(),seen.end());
    check(r.size==int(std::min<size_t>(seen.size(),4)), "top four size");
    for (int i=0; i<r.size; ++i)
        check(r.ids[i]==unsigned(seen[i].second) && r.distances[i]==seen[i].first,"top four");
}

struct Pair {
    Result old,ans[2];
    Trace original[max_search], trace[2][max_search];
    pending::Event events[2][max_search];
    pending::Extra extra[2];

    void test(Index& tree,const float* q,unsigned b) {
        auto before = kernel_calls;
        tree.run(q,false,b,old,original);
        auto& c = old.counts;
        check(kernel_calls-before==uint64_t(c.reads),"reference reads");
        top4(old,original);
        for (int a=0; a<2; ++a) {
            before = kernel_calls;
            auto& x = extra[a];
            pending::run(tree,q,b,a,ans[a],trace[a],events[a],x);
            auto& t = ans[a].counts;
            check(kernel_calls-before==uint64_t(t.reads) && t.reads<=b &&
                  c.reads<=t.reads && !t.edge_writes && t.reads==t.upper+t.base,"extension work");
            check(x.prefix_reads==c.reads && !memcmp(trace[a],original,sizeof(Trace)*c.reads)
                  && x.old_checks==c.queue_checks && x.old_writes==c.queue_writes &&
                  t.expansions-x.base_expansions+x.prefix_expansions==c.expansions,"prefix");
            top4(ans[a],trace[a]);
            int pops=0;
            for (int i=t.upper; i<t.reads; ++i) {
                auto& e = events[a][i];
                check((e.original_admit==-1)==(i>=c.reads) && e.pending_admit>=0 &&
                      (e.parent==-1)==(i==t.upper),"base event");
                if (e.step<0) continue;
                ++pops;
                check(e.before>i && e.before<=t.reads && e.size>0 && e.size<=32 &&
                      e.attempts>=0 && e.attempts<=32 &&
                      e.rank==(a && e.step>=x.prefix_expansions ? e.size/2 : 0),"expansion event");
            }
            check(pops==x.base_expansions,"pop count");
        }
    }
};

static void fixtures() {
    Index g(80,624);
    g.n=80;
    g.entry=0;
    g.top=0;
    std::fill_n(g.vectors.get(),g.n*width,0.f);
    for (Id i=0; i<g.n; ++i) {
        g.nodes[i]={};
        g.vectors[i*width]=.90f-i*.005f;
    }
    float q[width]{1};
    Pair p;
    g.vectors[35*width]=1;
    p.test(g,q,352);
    auto& e = p.events[0][32];
    check(p.old.counts.reads==33 && e.original_admit==0 && e.pending_admit==1 &&
          e.step==32 && p.ans[0].ids[0]==35 && p.ans[0].counts.reads==80,"chain");
    g.vectors[35*width]=.90f-35*.005f;
    // Two survivors in pending, each with a different first unvisited edge.
    for (Id i=0; i<30; ++i) {
        g.nodes[0].base[i]={2+i,0};
        g.nodes[1].base[i]={32+i,0};
    }
    g.nodes[0].count[0]=g.nodes[1].count[0]=30;
    g.nodes[32].count[0]=g.nodes[33].count[0]=1;
    g.nodes[32].base[0]={70,0};
    g.nodes[33].base[0]={71,0};
    g.vectors[70*width]=1;
    p.test(g,q,63);
    check(p.old.counts.reads==62 && p.ans[0].counts.reads==63 && p.ans[1].counts.reads==63
          && p.events[0][62].parent==32 && p.events[1][62].parent==33
          && p.ans[0].ids[0]==70 && p.ans[1].ids[0]==0,"rank shift");
    p.test(g,q,10);
    check(p.old.counts.reads==10 && p.events[0][0].attempts==10 &&
          p.ans[0].counts.base_stops==1 && p.ans[1].counts.base_stops==1,"mid-list cutoff");
    for (Id i=0; i<g.n; ++i) g.vectors[i*width]=1;
    p.test(g,q,352);
    for (Id i=0; i<4; ++i) check(p.ans[0].ids[i]==i && p.ans[1].ids[i]==i,"tied rows");
}

int main() {
    Index g(512,624);
    std::mt19937 rng(649);
    std::uniform_real_distribution<float> dist(-.06f,.06f);
    std::vector<float> x(512*width);
    for (float& v : x) v=dist(rng);
    Result ans;
    for (unsigned i=0; i<512; ++i) g.run(x.data()+i*width,true,budget(i+1),ans);
    auto audit=g.audit(x.data());
    Pair p;
    float q[width];
    auto before=kernel_calls;
    for (int i=0; i<128; ++i) {
        for (float& v : q) v=dist(rng);
        p.test(g,q,i<8 ? i : i%2 ? 352 : rng()%353);
    }
    fixtures();
    auto calls=kernel_calls-before;
    check(g.audit(x.data()).checked==audit.checked,"graph changed");
    std::cout << "1 128 256 1 1 1 1 " << calls << ' '
              << sizeof(pending::Ranked<32>)+sizeof(pending::Ranked<4>) << std::endl;
}
