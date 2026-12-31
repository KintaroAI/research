// F550. Incremental capped postings and exact lexical scores on the reached records.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {
using U = std::uint32_t;
using Token = std::uint16_t;
using Wide = unsigned __int128;
constexpr U empty = std::numeric_limits<U>::max();
constexpr U limit = 49152;
constexpr U cap = 16;
constexpr U width = cap * cap;
constexpr U local = 512;

inline U hash_key(U key) {
    key ^= key >> 16;
    key *= 0x7feb352dU;
    key ^= key >> 15;
    return key;
}

// At most 128 IDs and 127 adjacent pairs. Scratch is reused for each row.
struct Terms {
    U table[local], slots[256], size;
    U find(U id) const {
        U pos = hash_key(id) & (local - 1);
        while (table[pos] != empty && table[pos] != id) pos = (pos+1) & (local-1);
        return pos;
    }
    void add(U id) {
        U pos = find(id);
        if (table[pos] == empty) {
            table[pos] = id;
            slots[size++] = pos;
        }
    }
    void fill(const Token *row, U n, const std::uint8_t *letters) {
        std::fill(table,table+local,empty);
        size = 0;
        for (U i = 0; i < n; ++i) {
            if (letters[row[i]]) add(row[i]);
            if (i && (letters[row[i-1]] || letters[row[i]]))
                add(10000U + 10000U*row[i-1] + row[i]);
        }
    }
    U at(U i) const { return table[slots[i]]; }
};

struct Entry { U key=empty, count=0, head=empty, tail=empty; };
struct Link { U row, next; };
struct Index {
    std::vector<Entry> table;
    std::vector<Link> links;
    std::vector<Wide> value;
    U size=0, rows=0;
    Index() : table(16) {}
    U find(U key) const {
        U mask = static_cast<U>(table.size()-1);
        U pos = hash_key(key) & mask;
        while (table[pos].key != key && table[pos].key != empty) pos = (pos+1)&mask;
        return pos;
    }
    void grow() {
        std::vector<Entry> next(2*table.size());
        next.swap(table);
        for (const auto& item : next)
            if (item.key != empty) table[find(item.key)] = item;
    }
    void insert(U key) {
        U pos = find(key);
        if (table[pos].key == empty) {
            if ((size+1)*4 > table.size()*3) {
                grow();
                pos = find(key);
            }
            ++size;
            table[pos].key = key;
        }
        Entry& node = table[pos];
        if (++node.count > cap) return;
        U index = static_cast<U>(links.size());
        links.push_back({rows,empty});
        if (node.head==empty) node.head=index;
        else links[node.tail].next=index;
        node.tail=index;
    }

    void query(const Token *base, const std::uint8_t *letters, const Token *q,
               std::int32_t *pool, double *scores, std::int32_t *work) const {
        Terms words, record;
        words.fill(q,96,letters);
        Wide rates[local];
        std::pair<U,U> keys[192];
        U active = 0;
        for (U i=0; i<words.size; ++i) {
            U id = words.at(i);
            const auto& e = table[find(id)];
            if (e.key != empty) {
                keys[active++]={e.count,id};
                rates[words.slots[i]]=value[e.count];
            } else {
                rates[words.slots[i]]=0;
            }
        }
        U count = std::min(active,cap);
        std::partial_sort(keys,keys+count,keys+active);
        U ids[width], visits=0;
        for (U i=0; i<count; ++i) {
            U index=table[find(keys[i].second)].head;
            while (index!=empty) {
                ids[visits++]=links[index].row;
                index=links[index].next;
            }
        }
        std::sort(ids,ids+visits);
        U original=static_cast<U>(std::unique(ids,ids+visits)-ids);
        U n=original;
        for (U address=0; n<cap; ++address)
            if (std::find(ids,ids+n,address)==ids+n) ids[n++]=address;
        U read=0,hits=0;
        std::pair<double,U> ranked[width];
        for (U i=0; i<n; ++i) {
            record.fill(base+128*ids[i],128,letters);
            read+=record.size;
            Wide total=0;
            for (U j=0; j<record.size; ++j) {
                U pos=words.find(record.at(j));
                if (words.table[pos]!=empty) {
                    total+=rates[pos];
                    ++hits;
                }
            }
            ranked[i]={-std::ldexp(static_cast<double>(total),-68),ids[i]};
        }
        std::sort(ranked,ranked+n);
        for (U i=0; i<n; ++i) {
            pool[i]=static_cast<std::int32_t>(ranked[i].second);
            scores[i]=-ranked[i].first;
        }
        const U stats[7]={words.size,count,visits,original,n-original,read,hits};
        std::copy(stats,stats+7,work);
    }
};
}

extern "C" {
Index* fp_create() noexcept {
    try { return new Index(); } catch (...) { return nullptr; }
}
void fp_destroy(Index *p) noexcept { delete p; }

int fp_insert(Index *p,const Token *x,U n,const std::uint8_t *letters,const double *weights) noexcept {
    if (!p || !x || !letters || !weights || !n || n>limit-p->rows) return 1;
    try {
        Terms row;
        for (U i=0; i<n; ++i) {
            row.fill(x+128*i,128,letters);
            for (U j=0; j<row.size; ++j) p->insert(row.at(j));
            ++p->rows;
        }
        // Each nonzero binary64 log weight through 49,152 records is > 2^-16.
        // Scaling by 2^68 makes every weight integral. Even 191 maximal terms
        // sum to < 2^80. Round back to binary64 once, after the exact sum.
        p->value.resize(p->rows+1);
        for (U i=1; i<=p->rows; ++i) {
            double scaled=std::ldexp(weights[i],68);
            if (!std::isfinite(scaled) || scaled<0 || scaled>std::ldexp(1.,72)
                || scaled!=std::floor(scaled)) return 2;
            p->value[i]=static_cast<Wide>(scaled);
        }
    } catch (...) { return 3; }
    return 0;
}

int fp_query(const Index *p,const Token *base,const std::uint8_t *letters,
             const Token *q,U n,std::int32_t *ids,double *scores,std::int32_t *work) noexcept {
    if (!p || p->rows<cap || !q || !n || !base || !letters || !ids || !scores || !work) return 1;
    for (U i=0; i<n; ++i)
        p->query(base,letters,q+96*i,ids+width*i,scores+width*i,work+7*i);
    return 0;
}

void fp_counts(const Index *p,std::uint64_t *summary) noexcept {
    summary[0]=p->rows;
    summary[1]=p->size;
    summary[2]=p->links.size();
    summary[3]=sizeof(Index);
    summary[4]=sizeof(Entry)*p->table.capacity();
    summary[5]=sizeof(Link)*p->links.capacity();
    summary[6]=sizeof(Wide)*p->value.capacity();
}

int fp_snapshot(const Index *p,U n,U *history) noexcept {
    if (!p || p->size!=n) return 1;
    for (const auto& e:p->table) {
        if (e.key==empty) continue;
        history[0]=e.key;
        history[1]=e.count;
        U index=e.head, offset=2;
        while (index!=empty) {
            history[offset++]=p->links[index].row;
            index=p->links[index].next;
        }
        history+=2+cap;
    }
    return 0;
}
}
