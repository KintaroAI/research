// F583. The F565 FP16 beam at 15 levels, exact weighted lexical ranking,
// and the F578 pair directories supplied only with live query tags.
#include "recsa_mixcost.cpp"
#include "recsa_pairstop.cpp"

namespace {
void deep_beam(const Token *keys,const Token *tree,const I *order,const double *q,
          U beam_width,I *visited,I *top,I *counts) {
    // Heap order. Each of the 32,768 bottom nodes holds three original addresses.
    U active[64]={0},children[128];
    std::pair<double,U> rank[192];
    U retained=1,internal=0;
    for (U level=0; level<15; ++level) {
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
        U address=order[3*(active[j/3]-32767)+(j%3)];
        visited[j]=static_cast<I>(address);
        rank[j]={-inner(keys+128*address,q),address};
    }
    std::partial_sort(rank,rank+16,rank+leaves);
    for (U j=0; j<16; ++j) top[j]=static_cast<I>(rank[j].second);
    counts[0]=internal;
    counts[1]=leaves;
}

constexpr U mask = (1U<<20)-1;
U find_key(const U *table,U key) {
    U slot=hash_key(key)&mask;
    while(table[3*slot]!=empty && table[3*slot]!=key) slot=(slot+1)&mask;
    return 3*slot;
}

int literal(const U *table,const U *links,const double *weight,
            const Token *base,const u8 *flags,const Token *q,U mode,
            const U *df,const double *rarity,const U *row,const Token *col,
            const U *ptr,const u8 *slots,I *top,I *work,I *post,U *bill) {
    Terms words,record;
    words.fill(q,96,flags);
    Wide rates[local];
    std::pair<U,U> clues[192],tags[96];
    U active=0,m=0;
    for (U j=0;j<words.size;++j) {
        U id=words.at(j),at=find_key(table,id),count=table[at+1];
        if (mode<2 && id<10000) tags[m++]={df[id],id};
        if (table[at]!=empty) clues[active++]={count,id};
        rates[words.slots[j]]=table[at]==empty ? 0 : Wide(std::ldexp(weight[count],72));
    }
    U count=std::min(active,mode==4 ? 16U : 8U);
    std::partial_sort(clues,clues+count,clues+active);
    U budget=0;
    for(U j=0;j<count;++j) budget+=std::min(16U,clues[j].first);
    U ids[width],visits=0;
    if(mode<2) {
        if(m<16) return 3;
        std::partial_sort(tags,tags+16,tags+m);
        Token query[16];
        for(U j=0;j<16;++j) query[j]=tags[j].second;
        std::sort(query,query+16);
        U allowed=budget/2;
        // lookup writes 64 outputs. It is called before the lexical append.
        if(lookup(mode==0?3:0,1,row,col,ptr,slots,query,&allowed,rarity,post,bill)) return 4;
        visits=bill[6];
        for(U i=0;i<visits;++i) ids[i]=post[i];
    }
    for(U j=0;j<count && visits<budget;++j) {
        U start=table[find_key(table,clues[j].second)+2];
        U used=std::min({16U,budget-visits,clues[j].first});
        for(U i=0;i<used;++i) {
            ids[visits]=links[start+i];
            if(mode<2) post[visits]=static_cast<I>(ids[visits]);
            ++visits;
        }
    }
    if(mode<2) std::fill(post+visits,post+128,-1);
    if(visits!=budget) return 5;
    std::sort(ids,ids+visits);
    U original=static_cast<U>(std::unique(ids,ids+visits)-ids);
    U n=original;
    for (U address=0; n<16; ++address)
        if (std::find(ids,ids+n,address)==ids+n) ids[n++]=address;
    U read=0,hits=0;
    std::pair<double,U> rank[width];
    for (U j=0; j<n; ++j) {
        record.fill(base+128*ids[j],128,flags);
        read+=record.size;
        Wide sum=0;
        for (U h=0; h<record.size; ++h) {
            U pos=words.find(record.at(h));
            if (words.table[pos]!=empty) {
                sum+=rates[pos];
                ++hits;
            }
        }
        rank[j]={-std::ldexp(static_cast<double>(sum),-72),ids[j]};
    }
    std::partial_sort(rank,rank+16,rank+n);
    for (U j=0; j<16; ++j) top[j]=static_cast<I>(rank[j].second);
    const U stats[7]={words.size,count,visits,original,n-original,read,hits};
    std::copy(stats,stats+7,work);
    return 0;
}
}

extern "C" void pc_tree(const Token *keys,const Token *nodes,const I *order,const double *q,
                        U n,U breadth,I *visited,I *top,I *counts) {
    for(U j=0;j<n;++j)
        deep_beam(keys,nodes,order,q+j*128,breadth,visited+j*breadth*3,top+j*16,counts+j*2);
}

extern "C" void pc_map(U *table,const U *data,U n) {
    for(U i=0;i<n;++i) {
        U at=find_key(table,data[3*i]);
        std::copy(data+3*i,data+3*i+3,table+at);
    }
}

extern "C" int pc_lex(const U *table,const U *links,const double *weight,
        const Token *base,const u8 *flags,const Token *q,U n,U mode,
        const U *df,const double *rarity,const U *row,const Token *col,
        const U *ptr,const u8 *slots,I *top,I *work,I *post,U *bill) {
    for(U i=0;i<n;++i) {
        int result=literal(table,links,weight,base,flags,q+96*i,mode,df,rarity,
                     row,col,ptr,slots,top+16*i,work+7*i,post+128*i,bill+8*i);
        if(result) return result;
    }
    return 0;
}
