// F562. Compile the original posting and scoring implementation into this module.
#include "recsa_fastpost.cpp"

namespace {
// The 49,152-row limit and binary64 rounding are identical to F550.
inline bool refresh(Index *p, U count) {
    double rate = std::log2(static_cast<double>(p->rows+1)/(count+1));
    double scaled = std::ldexp(rate,68);
    if (!std::isfinite(scaled) || scaled<0 || scaled>std::ldexp(1.,72)
        || scaled!=std::floor(scaled)) return false;
    p->value[count]=static_cast<Wide>(scaled);
    return true;
}
}

extern "C" {
Index* lp_create() noexcept {
    Index *p=fp_create();
    if (!p) return nullptr;
    // Charge the maximum weight capacity once for both methods. Only the
    // active prefix is initialized. Reads and writes are single-threaded.
    try {
        p->value.reserve(limit+1);
        return p;
    } catch (...) { fp_destroy(p); return nullptr; }
}

// Return the actual number of weights computed or a negative status.
int lp_insert(Index *p,const Token *x,U n,const std::uint8_t *letters,U eager) noexcept {
    if (!p || !x || !letters || !n || n>limit-p->rows) return -1;
    try {
        Terms row;
        for (U i=0; i<n; ++i) {
            row.fill(x+128*i,128,letters);
            for (U j=0; j<row.size; ++j) p->insert(row.at(j));
            ++p->rows;
        }
        p->value.resize(p->rows+1);
        U calls=0;
        if (eager) {
            for (U i=1; i<=p->rows; ++i) {
                if (!refresh(p,i)) return -2;
                ++calls;
            }
        }
        return static_cast<int>(calls);
    } catch (...) { return -3; }
}

int lp_query(Index *p,const Token *base,const std::uint8_t *letters,
             const Token *q,U n,std::int32_t *ids,double *scores,std::int32_t *work,
             std::uint32_t *calls,U eager) noexcept {
    if (!p || p->rows<cap || !q || !n || !base || !letters || !ids || !scores || !work || !calls)
        return 1;
    for (U i=0; i<n; ++i) {
        calls[i]=0;
        if (!eager) {
            // Refresh every weight that query() could read. Equal frequencies
            // may be encountered more than once. No invalidation list needed.
            Terms words;
            words.fill(q+96*i,96,letters);
            for (U j=0; j<words.size; ++j) {
                const auto& e=p->table[p->find(words.at(j))];
                if (e.key!=empty) {
                    if (!refresh(p,e.count)) return 2;
                    ++calls[i];
                }
            }
        }
        p->query(base,letters,q+96*i,ids+width*i,scores+width*i,work+7*i);
    }
    return 0;
}
}
