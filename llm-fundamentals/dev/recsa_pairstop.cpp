// F578. Per-query pair lookup. The caller supplies immutable, checked arrays.
#include <algorithm>
#include <cstdint>
#include <tuple>

using u16=uint16_t;
using u32=uint32_t;
using u8=uint8_t;

struct Request {
    double weight;
    u32 a,b,pos,n,i;
};

struct Bill {
    u32 sorted=0, requests=0, matches=0, rows=0, columns=0, ptrs=0, visits=0;
    u32 listed=0;
};

bool earlier(const Request& x, const Request& y) {
    if (x.weight!=y.weight) return x.weight>y.weight;
    return std::tie(x.n,x.a,x.b)<std::tie(y.n,y.a,y.b);
}

// No per-pair offsets. Find the left endpoint, then the run length
// by exponential search followed by binary refinement.
void repeated(Request& r,const u16* col,u32 lo,u32 end,Bill& m) {
    u32 hi=end;
    bool found=false;
    while (lo<hi) {
        u32 mid=lo+(hi-lo)/2;
        u32 value=col[mid];
        m.columns++;
        if (value==r.b) found=true;
        if (value<r.b) lo=mid+1;
        else hi=mid;
    }
    if (!found) return;
    r.pos=lo;
    ++lo;
    u32 jump=1;
    hi=end;
    while(lo<end) {
        u32 mid=std::min(end-lo,jump)+lo-1;
        m.columns++;
        if (col[mid]!=r.b) {
            hi=mid;
            break;
        }
        lo=mid+1;
        jump*=2;
    }
    while(lo<hi) {
        u32 mid=lo+(hi-lo)/2;
        m.columns++;
        if (col[mid]==r.b) lo=mid+1;
        else hi=mid;
    }
    r.n=lo-r.pos;
}

void original(Request& r,const u16* col,const u32* ptr,u32 lo,u32 hi,Bill& m) {
    while(lo<hi) {
        u32 mid=lo+(hi-lo)/2;
        u32 value=col[mid];
        m.columns++;
        if (value==r.b) {
            r.pos=ptr[mid];
            r.n=ptr[mid+1]-r.pos;
            m.ptrs+=2;
            return;
        }
        if (value<r.b) lo=mid+1;
        else hi=mid;
    }
}

extern "C" int lookup(int mode,int queries,const u32* row,const u16* col,
        const u32* ptr,const u8* slots,const u16* tags,const u32* limits,
        const double* weights,int32_t* result,u32* costs) {
    const bool packed=mode>=2,stop=(mode&1)!=0;
    for(int q=0;q<queries;++q) {
        auto ids=tags+16*q;
        auto out=result+64*q;
        u32 cap=limits[q];
        if (cap>64) return 1;
        Bill m;
        Request request[120], hits[120];
        u32 left[16],right[16];
        bool visited[16]={};
        int n=0;
        for(u32 i=0;i<16;++i) {
            for(u32 j=i+1;j<16;++j) {
                u32 a=ids[i],b=ids[j];
                if (a>=b || b>=10000) return 2;
                request[n++]={weights[a]+weights[b],a,b,0,0,i};
            }
        }
        if(stop) {
            std::sort(request,request+n,earlier);
            m.sorted=n;
        }
        for(int j=0;j<n;++j) {
            Request r=request[j];
            if (stop && m.listed>=cap &&
                (j==0 || request[j-1].weight!=r.weight)) break;
            m.requests++;
            if(packed) {
                u32 k=16*r.a+r.b/625;
                m.rows+=2;
                repeated(r,col,row[k],row[k+1],m);
            } else {
                if(!visited[r.i]) {
                    left[r.i]=row[r.a];
                    right[r.i]=row[r.a+1];
                    m.rows+=2;
                    visited[r.i]=true;
                }
                original(r,col,ptr,left[r.i],right[r.i],m);
            }
            if(r.n) {
                m.listed+=r.n;
                hits[m.matches++]=r;
            }
        }
        std::sort(hits,hits+m.matches,earlier);
        for(u32 j=0;j<m.matches && m.visits<cap;++j) {
            auto r=hits[j];
            u32 take=std::min(cap-m.visits,r.n);
            for(u32 k=0;k<take;++k) {
                u32 at=r.pos+((2*k+1)*r.n)/(2*take);
                u32 slot;
                if(packed) {
                    const u8* b=slots+3*at;
                    slot=u32(b[0])+(u32(b[1])<<8)+(u32(b[2])<<16);
                } else {
                    slot=reinterpret_cast<const u32*>(slots)[at];
                }
                out[m.visits++]=int32_t(slot);
            }
        }
        std::fill(out+m.visits,out+64,-1);
        u32 counts[]={m.sorted,m.requests,m.matches,m.rows,m.columns,m.ptrs,m.visits,m.listed};
        std::copy(counts,counts+8,costs+8*q);
    }
    return 0;
}
