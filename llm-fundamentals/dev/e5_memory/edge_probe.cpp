// F642. Targeted full-list tests and an independent kernel witness through
// the same exported C functions used by the Python runner.
#include <cstdint>
static inline uint64_t kernel_calls = 0;
#include "cap_index.cpp"
#include <iostream>

using namespace cap;

static void fixture() {
    Index tree(64,624);
    tree.n=50;
    auto reset = [&]() -> Node& {
        Node& u = tree.nodes[0];
        u = {};
        u.count[0]=30;
        for (unsigned j=0; j<30; ++j) u.base[j]={j+2,.2f};
        u.base[0].distance=.80f;  // F639 victim, no replacement route
        u.base[1].distance=.65f;
        u.base[2].distance=.65f;  // larger ID wins worst-eligible tie
        u.base[3].distance=.69f;  // equal second leg is ineligible
        u.base[4].distance=.50f;  // equal first leg is ineligible
        Index::step()={};
        return u;
    };

    // The replacement route 0->50->4 uses a selected edge published later
    // in the same atomic insertion. Keep the longest unsupported link to 2.
    Counts t{};
    for (Id i=0; i<tree.n; ++i) tree.nodes[i]={};
    Node& u = reset();
    tree.selected[0]={5,{{6,.4f},{0,.5f},{3,.51f},{4,.53f},{5,.69f}}};
    float x[width]{};
    tree.publish(x,0,t);
    auto& work = Index::step();
    check(u.base[0].id==2 && u.base[1].id==3 && u.base[2].id==50 &&
          u.base[2].distance==.5f && tree.nodes[50].base[3].id==4 &&
          tree.nodes[50].base[3].distance==.53f && t.evicted==1 && t.cache_reads==30 &&
          t.accepted==5 && t.edge_writes==10, "alternate route");
    check(work==Index::Step{5,1,1,2,1,1,30,17,3,1},"route counters");

    // No strict second leg: fall back to the original victim.
    reset();
    t={};
    tree.selected[0]={2,{{0,.5f},{3,.65f}}};
    tree.store(0,0,{tree.n,.5f},t);
    check(u.base[0].id==tree.n && t.evicted==1 && !work[Index::ELIGIBLE_LISTS] &&
          !work[Index::CHANGED], "fallback");
    // Both rules pick the same victim. Count eligibility separately.
    reset();
    t={};
    tree.selected[0]={2,{{0,.5f},{2,.6f}}};
    tree.store(0,0,{tree.n,.5f},t);
    check(u.base[0].id==tree.n && work[Index::ELIGIBLE_LISTS]==1 &&
          !work[Index::CHANGED], "unchanged eligible victim");
    // Tied incoming distance with larger label is refused as in F639.
    reset();
    t={};
    tree.selected[0]={1,{{0,.8f}}};
    tree.store(0,0,{tree.n,.8f},t);
    check(!t.evicted && !t.edge_writes && t.cache_reads==30 &&
          work==Index::Step{1,1,0,0,0,0,30,0,0,0}, "refused offer");
    // Upper layers and unfilled lists keep their original behavior.
    reset();
    t={};
    u.level=1;
    u.count[1]=16;
    std::copy_n(u.base,16,u.links(1));
    tree.selected[1]={2,{{0,.5f},{4,.53f}}};
    tree.store(0,1,{tree.n,.5f},t);
    check(u.links(1)[0].id==tree.n && t.evicted==1 && t.cache_reads==16 &&
          work==Index::Step{}, "changed upper layer");
    reset();
    t={};
    u.count[0]=29;
    tree.store(0,0,{tree.n,.5f},t);
    check(u.count[0]==30 && u.base[29].id==tree.n && t.accepted==1 &&
          work==Index::Step{1,0,0,0,0,0,0,0,0,0}, "changed open slot");
    check(!kernel_calls && !CountedIP::calls, "extra similarity in repair");
}

int main() {
    fixture();
    Index* h=nullptr;
    check(!cap_open(&h,512,624,nullptr,0),"create graph");
    std::mt19937 rng(624);
    std::uniform_real_distribution<float> dist(-.06f,.06f);
    std::vector<float> x(512*width);
    for (float& v : x) v=dist(rng);
    Index::Step total{};
    uint64_t peak=0;
    Result result;
    for (unsigned i=0; i<512; ++i) {
        auto before = kernel_calls;
        check(!cap_run(h,x.data()+i*width,1,budget(i+1),&result,nullptr),"append");
        auto& c = result.counts;
        auto& w = Index::step();
        uint64_t saturated = c.offers-c.accepted+c.evicted;
        check(kernel_calls-before==uint64_t(c.reads) &&
              uint64_t(c.cache_reads)==16*saturated+14*w[Index::BASE_FULL] &&
              w[Index::BASE_OFFERS]<=16 && w[Index::BASE_FULL]<=w[Index::BASE_OFFERS] &&
              w[Index::BASE_EVICTIONS]<=w[Index::BASE_FULL] &&
              w[Index::ELIGIBLE_LISTS]<=w[Index::BASE_EVICTIONS] &&
              w[Index::CHANGED]<=w[Index::ELIGIBLE_LISTS] &&
              w[Index::EDGE_CHECKS]==30*w[Index::BASE_FULL] &&
              w[Index::ID_CHECKS]<=16*w[Index::EDGE_CHECKS] &&
              w[Index::LEG_CHECKS]<=w[Index::EDGE_CHECKS] &&
              w[Index::ELIGIBLE_EDGES]<=w[Index::LEG_CHECKS] &&
              w[Index::VICTIM_CHECKS]+w[Index::ELIGIBLE_LISTS]==w[Index::ELIGIBLE_EDGES],
              "counter identity");
        for (size_t j=0; j<w.size(); ++j) total[j]+=w[j];
        peak = std::max(peak,w[Index::ID_CHECKS]);
    }
    auto audit = h->audit(x.data());
    check(audit.reachable==512 && audit.checked==audit.edges && total[Index::CHANGED],
          "actual graph links");
    check(!cap_run(h,x.data(),0,budget(512),&result,nullptr),"read graph");
    std::array<uint64_t,12> exported{};
    cap_edge_stats(h,exported.data());
    check(std::equal(total.begin(),total.end(),exported.begin()) && exported[10]==peak &&
          exported[11]==sizeof(Index::Step)*2+sizeof(uint64_t),"handle summary");
    cap_close(h);
    std::cout<<6;
    for (auto value : exported) std::cout<<' '<<value;
    std::cout<<std::endl;
}
