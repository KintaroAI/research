#pragma once
#include <cstdint>
#include <stdexcept>
#include <hnswlib/hnswlib.h>

// F631 uses one thread and a fixed 768-float AVX inner product. Count at
// the distance callback so graph maintenance and repeated visits count too.
struct CountedIP : hnswlib::InnerProductSpace {
    using Kernel = hnswlib::DISTFUNC<float>;
    static inline thread_local uint64_t calls = 0;
    static constexpr size_t width = 768;

    CountedIP() : InnerProductSpace(width) {
        if (InnerProductSpace::get_dist_func() != hnswlib::InnerProductDistanceSIMD16ExtAVX)
            throw std::runtime_error("unexpected hnswlib IP kernel");
    }

    static float measured(const void* a, const void* b, const void* dim) {
        ++calls;
        return hnswlib::InnerProductDistanceSIMD16ExtAVX(a, b, dim);
    }
    Kernel get_dist_func() override { return measured; }
};

using Graph = hnswlib::HierarchicalNSW<float>;
