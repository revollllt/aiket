// Opt-in nvcc recorder. Include aiket_markers.cuh with AIKET_SOURCE_CAPACITY set.
#pragma once

#include <cuda_runtime.h>

#define AIKET_SOURCE_STRING(value) #value
#define AIKET_SOURCE_SIZE(value) AIKET_SOURCE_STRING(value)
static __device__ __constant__ __attribute__((used)) const char aiketSourceCapacity[] =
    "AIKET_SOURCE_CAPACITY:" AIKET_SOURCE_SIZE(AIKET_SOURCE_CAPACITY);
#undef AIKET_SOURCE_SIZE
#undef AIKET_SOURCE_STRING

namespace aiket {

class SourceRecorder {
    static constexpr unsigned capacity = AIKET_SOURCE_CAPACITY;
    static_assert(AIKET_SOURCE_CAPACITY > 0 && AIKET_SOURCE_CAPACITY <= 0x7fffffff,
                  "Expected a positive source capacity in 8-byte slots");
    // Four header words, plus room for a straddling sync and the overflow tag.
    static constexpr size_t stride = 4ull + capacity + 2;
    volatile unsigned long long* slab;
    unsigned cursor = 0;
    bool leader;

    __device__ __forceinline__ void anchor(unsigned offset, unsigned sm) {
        unsigned long long globalNs;
        unsigned cycles;
        asm volatile("mov.u64 %0, %%globaltimer;\n\tmov.u32 %1, %%clock;"
                     : "=l"(globalNs), "=r"(cycles) :: "memory");
        slab[offset] = globalNs;
        slab[offset + 1] = (static_cast<unsigned long long>(sm) << 32) | cycles;
    }

    template<unsigned Site>
    __device__ __forceinline__ void writeEvent(unsigned cycles, unsigned payload) {
        static_assert(Site > 0 && Site <= 63, "AIKET site IDs are 1..63");
        // All active lanes advance their own cursor. Only lane 0 commits records,
        // so a path taken by other lanes cannot consume the leader's slots.
        const unsigned long long word = (static_cast<unsigned long long>(payload) << 32) | (cycles << 6) | Site;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; @p st.volatile.global.u64 [%1], %2; }"
                     :: "r"(unsigned(leader)), "l"(slab + 4 + cursor), "l"(word) : "memory");
        // A sync starting at capacity - 1 owns slot capacity as well.
        // Saturate at the last guard slot to preserve that continuation.
        cursor = min(cursor + 1, capacity + 1);
    }

public:
    __device__ __forceinline__ explicit SourceRecorder(void* buffer) {
        const unsigned thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
        leader = (thread & 31) == 0;
        const size_t block = blockIdx.x + size_t(gridDim.x) * (blockIdx.y + size_t(gridDim.y) * blockIdx.z);
        const unsigned warps = blockDim.x * blockDim.y * blockDim.z / 32;
        slab = static_cast<unsigned long long*>(buffer) + (block * warps + thread / 32) * stride;
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        if (!leader) {
            return;
        }
        anchor(0, sm);
    }

    SourceRecorder(const SourceRecorder&) = delete;
    SourceRecorder& operator=(const SourceRecorder&) = delete;

    __device__ __forceinline__ ~SourceRecorder() {
        if (!leader) {
            return;
        }
        anchor(2, 0);
    }

    template<unsigned Site, bool Sync = false>
    __device__ __forceinline__ void record(unsigned payload) {
        unsigned cycles;
        if constexpr (Sync) {
            static_assert(Site > 0 && Site <= 63, "AIKET site IDs are 1..63");
            if (!leader) {
                return;
            }
            if (cursor >= capacity) {
                slab[4 + cursor] = Site;
                return;
            }
            unsigned long long globalNs;
            asm volatile("mov.u64 %0, %%globaltimer;\n\tmov.u32 %1, %%clock;"
                         : "=l"(globalNs), "=r"(cycles) :: "memory");
            slab[4 + cursor++] = (globalNs << 32) | (cycles << 6) | Site;
            slab[4 + cursor++] = (globalNs & 0xffffffff00000000ull) | cycles;
        } else {
            asm volatile("mov.u32 %0, %%clock;" : "=r"(cycles) :: "memory");
            writeEvent<Site>(cycles, payload);
        }
    }

    template<unsigned End, unsigned Start>
    __device__ __forceinline__ void boundary(unsigned payload) {
        unsigned cycles;
        asm volatile("mov.u32 %0, %%clock;" : "=r"(cycles) :: "memory");
        writeEvent<End>(cycles, 0);
        writeEvent<Start>(cycles, payload);
    }
};

}  // namespace aiket
