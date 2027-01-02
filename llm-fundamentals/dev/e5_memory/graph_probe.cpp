// F631 synthetic qualification only. A separate header copy increments
// kernel_calls inside the native AVX distance function on each invocation.
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

static uint64_t kernel_calls = 0;
#include "graph_counter.hpp"

static void check(bool ok) {
    if (!ok) throw std::runtime_error("native kernel or stock graph mismatch");
}

int main() {
    constexpr size_t n = 512;
    std::mt19937 rng(624);
    std::normal_distribution<float> normal;
    std::vector<std::array<float, CountedIP::width>> data(n+16);
    for (auto& row : data) {
        double sum = 0;
        for (auto& x : row) { x = normal(rng); sum += x*x; }
        for (auto& x : row) x /= std::sqrt(sum);
    }
    CountedIP space;
    hnswlib::InnerProductSpace stock(CountedIP::width);
    Graph counted(&space,n,16,200,624), plain(&stock,n,16,200,624);
    uint64_t additions = 0, searches = 0, queries = 0;
    auto query = [&](const float* row, size_t k) {
        CountedIP::calls = kernel_calls = 0;
        auto result = counted.searchKnn(row,k);
        check(kernel_calls == CountedIP::calls && result.size() == k);
        searches += kernel_calls;
        ++queries;
        kernel_calls = 0;
        auto reference = plain.searchKnn(row,k);
        check(kernel_calls == CountedIP::calls && reference.size() == k);
        while (!result.empty()) {
            check(result.top() == reference.top());
            result.pop();
            reference.pop();
        }
    };
    for (size_t i=0; i<n; ++i) {
        CountedIP::calls = kernel_calls = 0;
        counted.addPoint(data[i].data(),i);
        check(kernel_calls == CountedIP::calls);
        additions += kernel_calls;
        kernel_calls = 0;
        plain.addPoint(data[i].data(),i);
        check(kernel_calls == CountedIP::calls);
        if (i == 0) {
            check(additions == 0);
            query(data[0].data(),1);
            check(searches == 2);
        }
    }
    for (size_t ef : {16,32,64,128}) {
        counted.setEf(ef);
        plain.setEf(ef);
        for (size_t i=n; i<n+12; ++i) query(data[i].data(),4);
    }
    std::cout << n << ' ' << queries << ' ' << additions << ' ' << searches << '\n';
}
