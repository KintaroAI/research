#include "cap_index.hpp"
#include <string>
#include <vector>

namespace cap {
constexpr uint32_t magic = 0x47504143;  // CAPG, little endian

Index::Index(unsigned cap, unsigned seed, const char* path, bool native)
    : rng(seed), capacity(cap), seed(seed) {
    auto start = Clock::now();
    check(cap && cap<=max_n, "capacity");
    flags.reset(new uint8_t[cap]());
    if (native) {
        check(path,"missing stock graph");
        load_stock(path);
    } else {
        nodes.reset(new Node[cap]);
        vectors.reset(new float[size_t(cap)*width]);
        if (path) load(path);
    }
    setup_ns = elapsed(start);
}

Info Index::info() {
    int64_t scratch = capacity + sizeof(touched)+sizeof(beam)+sizeof(selected)+sizeof(prefix);
    int64_t allocated = sizeof(Index) + capacity*(1+sizeof(Node)+width*sizeof(float));
    int64_t bytes = sizeof(Header) + n*(sizeof(Id)+width*sizeof(float))
                    + lists*sizeof(unsigned)+edges*sizeof(Edge);
    if (stock) bytes = stock_bytes;
    return {n,capacity,seed,top,entry==none ? -1 : int(entry),int64_t(edges),
            !stock && n ? 2*(n-1) : 0,bytes,stock ? 0 : allocated,scratch,int64_t(setup_ns)};
}

void Index::save(const char* path) {
    check(!stock, "stock graph is read-only");
    std::ofstream f(path,std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    auto write = [&](const void* ptr, size_t size){ f.write(static_cast<const char*>(ptr),size); };
    Header h{magic,1,n,seed,unsigned(top+1),entry,edges};
    write(&h,sizeof(h));
    for (Id i=0; i<n; ++i) {
        Node& v = nodes[i];
        write(row(i),width*sizeof(float));
        write(&v.level,sizeof(v.level));
        for (unsigned l=0; l<=v.level; ++l) {
            write(&v.count[l],sizeof(unsigned));
            write(v.links(l),v.count[l]*sizeof(Edge));
        }
    }
    f.close();
}

void Index::load(const char* path) {
    std::ifstream f(path,std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    auto read = [&](void* ptr, size_t size){ f.read(static_cast<char*>(ptr),size); };
    Header h{};
    read(&h,sizeof(h));
    check(h.magic==magic && h.version==1 && h.n<=capacity && h.seed==seed, "bad snapshot header");
    n = h.n;
    for (Id i=0; i<n; ++i) {
        Node& v = nodes[i];
        read(vectors.get()+size_t(i)*width,width*sizeof(float));
        read(&v.level,sizeof(v.level));
        check(v.level==unsigned(std::min(draw(rng),height(i+1))), "bad level");
        if (int(v.level)>top) { top=v.level; entry=i; }
        lists += v.level+1;
        for (unsigned l=0; l<=v.level; ++l) {
            read(&v.count[l],sizeof(unsigned));
            check(v.count[l]<=(l ? 16u : 30u), "bad degree");
            read(v.links(l),v.count[l]*sizeof(Edge));
            edges += v.count[l];
        }
    }
    check(h.levels==unsigned(top+1) && h.entry==entry && h.edges==edges &&
          f.peek()==std::char_traits<char>::eof(), "snapshot metadata or length");
    audit(nullptr);  // Never expose an unvalidated link or cached score.
}

void Index::load_stock(const char* path) {
    // Trusted local F631 snapshots only. The Python wrapper checks its
    // fixed-format header and bounds before invoking the native loader.
    stock = std::make_unique<Graph>(&ip,std::string(path),false,capacity);
    n = stock->getCurrentElementCount();
    check(n<=capacity,"stock capacity");
    top = stock->maxlevel_;
    entry = stock->enterpoint_node_;
    for (Id i=0; i<n; ++i) {
        check(stock->getExternalLabel(i)==i && !stock->isMarkedDeleted(i) &&
              level(i)==unsigned(draw(rng)), "stock order, deletion or seed");
        for (unsigned l=0; l<=level(i); ++l) {
            unsigned count = stock->getListCount(stock->get_linklist_at_level(i,l));
            check(count<=(l ? 16u : 32u),"stock degree");
            edges += count;
        }
    }
    audit(nullptr);
    stock_bytes = stock->indexFileSize();  // Linear pass, charged once at setup.
    stock->fstdistfunc_ = stock_dot;
    stock->dist_func_param_ = this;
    stock->setEf(32);
}

// Independent expression of the frozen kernel's summation order. No
// hnswlib calls and no access to an existing edge's stored distance.
static float reference_distance(const float* a, const float* b) {
    float sums[8]{};
    for (unsigned i=0; i<width; ++i) sums[i%8] += a[i]*b[i];
    float total = sums[0];
    for (unsigned i=1; i<8; ++i) total += sums[i];
    return 1.f-total;
}

Audit Index::audit(const float* originals) {
    auto start = Clock::now();
    Audit result{};
    result.n = n;
    result.level = top;
    result.chain_edges = !stock && n ? 2*(n-1) : 0;
    int highest = -1;
    Id first = none;
    std::default_random_engine replay(seed);
    for (Id i=0; i<n; ++i) {
        int l = draw(replay);
        if (!stock) l = std::min(l,height(i+1));
        check(level(i)==unsigned(l),"level schedule");
        if (l>highest) { highest=l; first=i; }
        auto* p = row(i);
        if (originals) check(std::memcmp(p,originals+size_t(i)*width,width*sizeof(float))==0,
                             "stored vector changed");
        for (unsigned j=0; j<width; ++j) check(std::isfinite(p[j]),"invalid vector");
        for (int k=0; k<=l; ++k) {
            Id ids[32];
            unsigned count=0;
            neighbors(i,k,[&](Id j){
                check(count<(k ? 16u : 32u) && i!=j && j<n && level(j)>=unsigned(k),
                      "invalid directed link");
                check(std::find(ids,ids+count,j)==ids+count,"duplicate link");
                ids[count++] = j;
                ++result.edges;
                return true;
            });
            auto& max_degree = k ? result.max_upper_degree : result.max_base_degree;
            max_degree = std::max(max_degree,int64_t(count));
            if (!stock) {
                Node& v = nodes[i];
                for (unsigned z=0; z<v.count[k]; ++z) {
                    Edge e = v.links(k)[z];
                    float d = reference_distance(p,row(e.id));
                    check(std::isfinite(d) && std::memcmp(&d,&e.distance,sizeof(float))==0,
                          "cached distance changed");
                    ++result.checked;
                }
            }
        }
    }
    result.edges -= result.chain_edges;
    check(top==highest && entry==first && uint64_t(result.edges)==edges &&
          (stock || result.checked==result.edges),"graph metadata");
    // Independent linear-size diagnostic, never used in a live operation.
    if (n) {
        std::vector<uint8_t> seen(n);
        std::vector<Id> queue{entry};
        seen[entry] = 1;
        for (size_t j=0; j<queue.size(); ++j) neighbors(queue[j],0,[&](Id v){
            if (!seen[v]) { seen[v]=1; queue.push_back(v); }
            return true;
        });
        result.reachable = queue.size();
        check(stock || queue.size()==n,"unreachable base");
    }
    result.ns = elapsed(start);
    return result;
}

// Diagnostic only. Follow native H32 to completion, recording the best
// distinct IDs in its first B calls without perturbing the traversal.
float Index::stock_dot(const void* a, const void* b, const void* param) {
    auto& self = *static_cast<Index*>(const_cast<void*>(param));
    float d = CountedIP::measured(a,b,self.ip.get_dist_func_param());
    if (CountedIP::calls<=self.prefix_limit) {
        auto offset = static_cast<const char*>(b)-self.stock->getDataByInternalId(0);
        Id id = offset/self.stock->size_data_per_element_;
        if (self.trace) self.trace[CountedIP::calls-1] = {-1,-1,int(id),d};
        for (unsigned i=0; i<self.prefix_size; ++i) if (self.prefix[i].id==id) return d;
        Edge current{id,d};
        unsigned slot = self.prefix_size;
        while (slot && closer(current,self.prefix[slot-1])) {
            if (slot<4) self.prefix[slot]=self.prefix[slot-1];
            --slot;
        }
        if (slot<4) {
            self.prefix[slot]=current;
            if (self.prefix_size<4) ++self.prefix_size;
        }
    }
    return d;
}

void Index::probe(const float* q, unsigned limit, Result& full, Result& cut, Trace* events) {
    check(stock && limit<=budget(n), "invalid stock probe");
    auto start = Clock::now();
    full = cut = {};
    trace = events;
    prefix_limit = limit;
    prefix_size = 0;
    CountedIP::calls = 0;
    auto queue = stock->searchKnn(q,4);
    full.size = queue.size();
    check(full.size<=4,"stock result size");
    while (!queue.empty()) {
        size_t j = queue.size()-1;
        full.ids[j]=queue.top().second;
        full.distances[j]=queue.top().first;
        queue.pop();
    }
    full.counts.reads = CountedIP::calls;
    full.counts.ns = elapsed(start);
    if (CountedIP::calls<=limit) {
        cut = full;
        cut.counts.ns = 0;
    } else {
        cut.counts.reads = limit;
        for (unsigned i=0; i<prefix_size; ++i) cut.append(prefix[i]);
    }
}
} // namespace cap

template<class F> static const char* guard(F action) noexcept {
    static thread_local std::string error;
    try { action(); return nullptr; }
    catch (const std::exception& e) { error=e.what(); return error.c_str(); }
    catch (...) { return "unknown cap error"; }
}

extern "C" {
const char* cap_open(cap::Index** handle, unsigned capacity, unsigned seed,
                     const char* path, int stock) {
    return guard([&]{ *handle = new cap::Index(capacity,seed,path,stock!=0); });
}
const char* cap_run(cap::Index* h, const float* row, int add, unsigned limit,
                    cap::Result* answer, cap::Trace* events) {
    return guard([&]{ h->run(row,add!=0,limit,*answer,events); });
}
const char* cap_probe(cap::Index* h, const float* row, unsigned limit,
                      cap::Result* full, cap::Result* cut, cap::Trace* events) {
    return guard([&]{ h->probe(row,limit,*full,*cut,events); });
}
const char* cap_save(cap::Index* h, const char* path) {
    return guard([&]{ h->save(path); });
}
const char* cap_audit(cap::Index* h, const float* x, cap::Audit* result) {
    return guard([&]{ *result = h->audit(x); });
}
const char* cap_info(cap::Index* h, cap::Info* result) {
    return guard([&]{ *result = h->info(); });
}
void cap_close(cap::Index* h) { delete h; }
}
