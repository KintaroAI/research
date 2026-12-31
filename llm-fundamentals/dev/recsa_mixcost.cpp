// F565. Use F550's stored posts and integer units, add two clue budgets and a tree.
#include "recsa_fastpost.cpp"
#include <immintrin.h>

namespace {
using I = std::int32_t;

// Expand the eight FP16 coefficients only when their node is visited.
// The two four-lane accumulators are binary64, with no FMA contraction.
inline double inner(const Token *a,const double *q) {
    __m256d left=_mm256_setzero_pd(), right=left;
    for (U i=0; i<128; i+=8) {
        const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i));
        const __m256 vals=_mm256_cvtph_ps(raw);
        const auto x=_mm256_cvtps_pd(_mm256_castps256_ps128(vals));
        const auto y=_mm256_cvtps_pd(_mm256_extractf128_ps(vals,1));
        left=_mm256_add_pd(left,_mm256_mul_pd(x,_mm256_loadu_pd(q+i)));
        right=_mm256_add_pd(right,_mm256_mul_pd(y,_mm256_loadu_pd(q+i+4)));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes,_mm256_add_pd(left,right));
    return (lanes[0]+lanes[1])+(lanes[2]+lanes[3]);
}

void beam(const Token *keys,const Token *tree,const I *order,const double *q,
          U beam_width,I *visited,I *top,I *counts) {
    // Heap order. Each of the 16,384 bottom nodes holds three original addresses.
    U active[64]={0},children[128];
    std::pair<double,U> rank[192];
    U retained=1,internal=0;
    for (U level=0; level<14; ++level) {
        U n=retained*2;
        internal+=n;
        for (U j=0; j<n; ++j) {
            U slot=2*active[j/2]+1+(j&1);
            children[j]=slot;
            // Earlier child position breaks ties, even after a prior reordering.
            rank[j]={-inner(tree+slot*128,q),j};
        }
        retained=std::min(n,beam_width);
        std::partial_sort(rank,rank+retained,rank+n);
        for (U j=0; j<retained; ++j) active[j]=children[rank[j].second];
    }
    U leaves=retained*3;
    for (U j=0; j<leaves; ++j) {
        U address=order[3*(active[j/3]-16383)+(j%3)];
        visited[j]=static_cast<I>(address);
        rank[j]={-inner(keys+128*address,q),address};
    }
    std::partial_sort(rank,rank+16,rank+leaves);
    for (U j=0; j<16; ++j) top[j]=static_cast<I>(rank[j].second);
    counts[0]=internal;
    counts[1]=leaves;
}

// The F550 rule at either clue budget. Score the complete union but only
// sort the first 16 results that the reader can actually use.
void lexical(const Index &idx,const Token *base,const std::uint8_t *letters,
             const Token *q,U k,I *top,I *work) {
    Terms words,record;
    words.fill(q,96,letters);
    Wide rates[local];
    std::pair<U,U> clues[192];
    U active=0;
    for (U j=0; j<words.size; ++j) {
        U id=words.at(j);
        const Entry& e=idx.table[idx.find(id)];
        if (e.key!=empty) clues[active++]={e.count,id};
        rates[words.slots[j]]=e.key==empty ? 0 : idx.value[e.count];
    }
    U count=std::min(active,k);
    std::partial_sort(clues,clues+count,clues+active);
    U ids[width],visits=0;
    for (U j=0; j<count; ++j) {
        U next=idx.table[idx.find(clues[j].second)].head;
        while (next!=empty) {
            ids[visits++]=idx.links[next].row;
            next=idx.links[next].next;
        }
    }
    std::sort(ids,ids+visits);
    U original=static_cast<U>(std::unique(ids,ids+visits)-ids);
    U n=original;
    for (U address=0; n<16; ++address)
        if (std::find(ids,ids+n,address)==ids+n) ids[n++]=address;
    U read=0,hits=0;
    std::pair<double,U> rank[width];
    for (U j=0; j<n; ++j) {
        record.fill(base+128*ids[j],128,letters);
        read+=record.size;
        Wide sum=0;
        for (U h=0; h<record.size; ++h) {
            U pos=words.find(record.at(h));
            if (words.table[pos]!=empty) {
                sum+=rates[pos];
                ++hits;
            }
        }
        rank[j]={-std::ldexp(static_cast<double>(sum),-68),ids[j]};
    }
    std::partial_sort(rank,rank+16,rank+n);
    for (U j=0; j<16; ++j) top[j]=static_cast<I>(rank[j].second);
    const U stats[7]={words.size,count,visits,original,n-original,read,hits};
    std::copy(stats,stats+7,work);
}
}

extern "C" {
int mc_tree(const Token *keys,const Token *nodes,const I *order,const double *q,
            U n,U breadth,I *visited,I *top,I *counts) noexcept {
    if (!keys || !nodes || !order || !q || n==0 || (breadth!=29 && breadth!=64)
        || !visited || !top || !counts) return 1;
    for (U i=0; i<n; ++i)
        beam(keys,nodes,order,q+i*128,breadth,visited+i*breadth*3,top+i*16,counts+i*2);
    return 0;
}
int mc_lex(const Index *idx,const Token *base,const std::uint8_t *letters,
           const Token *q,U n,U k,I *top,I *work) noexcept {
    if (!idx || idx->rows!=limit || !base || !letters || !q || n==0 || (k!=8 && k!=16)
        || !top || !work) return 1;
    for (U i=0; i<n; ++i) lexical(*idx,base,letters,q+i*96,k,top+i*16,work+i*7);
    return 0;
}
}
