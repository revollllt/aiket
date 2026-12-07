// SM90 (Hopper H100/H20) hardware calibration & %warpid <-> SMSP verification probe.
//
// Build (on an SM90 Linux GPU host):
//   nvcc -O3 -arch=sm_90a tools/calibrate_sm90/sm90_calibrate.cu -o sm90_calibrate
//
// Run (prints one JSON object to stdout for tools/calibrate_sm90/run_calibrate.py):
//   ./sm90_calibrate
//
// Verify emitted SASS and per-SMSP NCU metrics (see tools/calibrate_sm90/README.md).

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        } else {                                                                         \
            (void)0;                                                                     \
        }                                                                                \
    } while (0)

__device__ __forceinline__ uint32_t read_smid() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
    return v;
}

__device__ __forceinline__ uint32_t read_warpid() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(v));
    return v;
}

__device__ __forceinline__ uint32_t read_clock32() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(v));
    return v;
}

// Set to zero at runtime. Each dependent read must resolve the trap guard before reading the timer.
__constant__ uint32_t timer_floor;

__device__ __forceinline__ uint32_t read_clock32_after(uint32_t dep) {
    uint32_t v = 0;
    asm volatile("{ .reg .pred p;\n"
                 "  setp.lt.u32 p, %1, %2;\n"
                 "  @p trap;\n"
                 "  mov.u32 %0, %%clock;\n"
                 "}"
                 : "=r"(v) : "r"(dep), "r"(timer_floor) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t read_globaltimer64() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__device__ __forceinline__ uint64_t read_globaltimer64_after(uint32_t dep) {
    uint64_t v = 0;
    asm volatile("{ .reg .pred p;\n"
                 "  setp.lt.u32 p, %1, %2;\n"
                 "  @p trap;\n"
                 "  mov.u64 %0, %%globaltimer;\n"
                 "}"
                 : "=l"(v) : "r"(dep), "r"(timer_floor) : "memory");
    return v;
}

struct WarpIdRecord {
    uint32_t cta_x;
    uint32_t warp_in_cta;
    uint32_t entry_smid;
    uint32_t exit_smid;
    uint32_t entry_warpid;
    uint32_t exit_warpid;
    uint32_t start_clk;
    uint32_t end_clk;
    uint64_t start_ns;
    uint64_t end_ns;
    float sink;
};

// Probe %smid and %warpid at both entry and exit, placing an SFU (XU) hotspot on
// hotspot_warp_in_cta for independent Nsight Compute per-SMSP correlation.
__global__ void probe_warpid_smsp(
    WarpIdRecord* out,
    uint32_t hotspot_warp_in_cta,
    uint32_t sfu_iters
) {
    extern __shared__ uint8_t dyn_smem[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t global_warp = blockIdx.x * warps_per_cta + warp_in_cta;

    const uint32_t entry_smid = read_smid();
    const uint32_t entry_wid = read_warpid();
    const uint64_t g0 = read_globaltimer64();
    const uint32_t t0 = read_clock32();

    float acc = 0.001f * static_cast<float>(lane + 1u);
    if (warp_in_cta == hotspot_warp_in_cta) {
        #pragma unroll 1
        for (uint32_t i = 0; i < sfu_iters; ++i) {
            asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(acc) : "f"(acc));
            acc = acc * 0.5f + 0.001f;
        }
    } else if (lane == 0 && dyn_smem != nullptr) {
        dyn_smem[warp_in_cta] = static_cast<uint8_t>(entry_wid);
    } else {
        acc += 0.0f;
    }

    const uint32_t t1 = read_clock32_after(__float_as_uint(acc));
    const uint64_t g1 = read_globaltimer64();
    const uint32_t exit_smid = read_smid();
    const uint32_t exit_wid = read_warpid();

    if (lane == 0) {
        out[global_warp] = WarpIdRecord{
            blockIdx.x, warp_in_cta, entry_smid, exit_smid, entry_wid, exit_wid,
            t0, t1, g0, g1, acc,
        };
    } else {
        return;
    }
}

// Measure sustained SM clock (MHz) directly via (%clock, %globaltimer) on a single warp.
__global__ void bench_clock_mhz(uint32_t* out_cycles, uint64_t* out_ns, float* out_sink, uint32_t iters, float mul, float add) {
    if (threadIdx.x >= 32) {
        return;
    } else {
        float x = 1.0001f + 0.0001f * static_cast<float>(threadIdx.x);
        const uint64_t g0 = read_globaltimer64();
        const uint32_t c0 = read_clock32();
        #pragma unroll 1
        for (uint32_t i = 0; i < iters; ++i) {
            asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(mul), "f"(add));
        }
        const uint32_t c1 = read_clock32_after(__float_as_uint(x));
        const uint64_t g1 = read_globaltimer64_after(c1);
        if (threadIdx.x == 0) {
            *out_cycles = c1 - c0;
            *out_ns = g1 - g0;
            *out_sink = x;
        } else {
            return;
        }
    }
}

struct WarpSample {
    uint32_t start, end, slot, sink;
    bool verified;
};

enum class Pipe { fma, add, logic, pair, ex2 };

template<Pipe op, int count, int chains>
__device__ __forceinline__ void compute_sample(WarpSample* out, uint32_t seed) {
    uint32_t x[chains], y[chains], z[chains];
    float f[chains];
    const float multiplier = 0.999f + float(threadIdx.x & 31) * 0.000001f;
    const float increment = float(seed + (threadIdx.x & 31)) * 0.0001f;
    uint32_t ready = min(__float_as_uint(multiplier), __float_as_uint(increment));
    #pragma unroll
    for (int j = 0; j < chains; ++j) {
        x[j] = seed + threadIdx.x + j;
        y[j] = (threadIdx.x + 3) * (j + 1);
        f[j] = 0.001f * float(x[j]);
        ready = min(ready, min(x[j], min(y[j], __float_as_uint(f[j]))));
        if constexpr (op == Pipe::add || op == Pipe::logic || op == Pipe::pair) {
            z[j] = seed ^ ((threadIdx.x + 1u) * (2u * j + 3u));
            ready = min(ready, z[j]);
        } else { /* Floating-point probes use f[j]. */ }
    }
    const uint32_t slot = read_warpid();
    __syncthreads();
    uint32_t start = read_clock32_after(ready);
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const int j = i % chains;
        if constexpr (op == Pipe::fma) {
            asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f[j]) : "f"(multiplier), "f"(increment));
        } else if constexpr (op == Pipe::ex2) {
            asm volatile("{ .reg .f32 neg; neg.f32 neg, %0; ex2.approx.ftz.f32 %0, neg; }" : "+f"(f[j]));
        } else {
            // Three live inputs select IADD3 and keep the nonlinear LUT recurrence intact.
            uint32_t next;
            if (op == Pipe::add || (op == Pipe::pair && ((i / chains) & 1) == 0)) {
                asm volatile("{ .reg .u32 t; add.u32 t, %1, %2; add.u32 %0, t, %3; }"
                             : "=r"(next) : "r"(x[j]), "r"(y[j]), "r"(z[j]));
            } else {
                asm volatile("lop3.b32 %0, %1, %2, %3, 0x6b;"
                             : "=r"(next) : "r"(x[j]), "r"(y[j]), "r"(z[j]));
            }
            z[j] = y[j];
            y[j] = x[j];
            x[j] = next;
        }
    }
    uint32_t sink = 0xffffffffu;
    #pragma unroll
    for (int j = 0; j < chains; ++j) {
        if constexpr (op == Pipe::fma || op == Pipe::ex2) {
            sink = min(sink, __float_as_uint(f[j]));
        } else {
            sink = min(sink, x[j]);
        }
    }
    uint32_t end = read_clock32_after(sink);
    sink = __reduce_xor_sync(0xffffffffu, sink);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        out[threadIdx.x / 32] = {start, end, slot, sink, true};
    } else { return; }
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint64_t make_smem_desc(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);           // start_address >> 4
    desc |= static_cast<uint64_t>(128u >> 4) << 16;                  // LBO = 128 B (next 8x8 K-core)
    desc |= static_cast<uint64_t>(256u >> 4) << 32;                  // SBO = 256 B (next 8-row M/N-core)
    return desc;
}

__device__ __forceinline__ void wgmma_m64n128k16_bf16_ss(float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),  "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b)
    );
}
#endif

template<int count, bool serialized>
__device__ __forceinline__ void matrix_sample(WarpSample* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ alignas(128) uint16_t smem_a[64 * 16];
    __shared__ alignas(128) uint16_t smem_b[128 * 16];
    for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x) {
        const bool hi_k = (i & 127) >= 64;
        smem_a[i] = hi_k ? 0x4000u : 0x3F80u;  // BF16 2.0 vs 1.0
    }
    for (int i = threadIdx.x; i < 128 * 16; i += blockDim.x) {
        const bool hi_k = (i & 127) >= 64;
        smem_b[i] = hi_k ? 0x4040u : 0x3F80u;  // BF16 3.0 vs 1.0
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        acc[i] = 0.0f;
    }
    const uint64_t desc_a = make_smem_desc(smem_a);
    const uint64_t desc_b = make_smem_desc(smem_b);

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    __syncthreads();
    uint32_t slot = read_warpid();
    const uint32_t descriptor_bits = static_cast<uint32_t>(desc_a) ^ static_cast<uint32_t>(desc_a >> 32)
                                   ^ static_cast<uint32_t>(desc_b) ^ static_cast<uint32_t>(desc_b >> 32);
    uint32_t start = read_clock32_after(slot ^ descriptor_bits);
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        wgmma_m64n128k16_bf16_ss(acc, desc_a, desc_b);
        if constexpr (serialized) {
            asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
        } else if ((i + 1) % 16 == 0) {
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            if (i + 1 < count) {
                asm volatile("wgmma.wait_group.sync.aligned 3;" ::: "memory");
            } else { /* Terminal drain below. */ }
        } else { /* Open group. */ }
    }
    if constexpr (!serialized) {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    } else { /* Every operation already drained. */ }
    uint32_t sink = __float_as_uint(acc[0] + acc[63]);
    uint32_t end = read_clock32_after(sink);
    sink = __reduce_xor_sync(0xffffffffu, sink);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        out[threadIdx.x / 32] = {start, end, slot, sink, acc[0] == 56.f * count && acc[63] == 56.f * count};
    } else { return; }
#else
    asm volatile("trap;");
#endif
}

template<int count>
__device__ __forceinline__ void chase_sample(WarpSample* out) {
    __shared__ uint32_t chain[1024];
    uint32_t base = __cvta_generic_to_shared(chain);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        chain[i] = base + 4 * ((i + 37) & 1023);
    }
    uint32_t addr = base + 4 * threadIdx.x;
    uint32_t slot = read_warpid();
    __syncthreads();
    uint32_t start = read_clock32_after(addr);
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        asm volatile("ld.shared.u32 %0, [%0];" : "+r"(addr) :: "memory");
    }
    uint32_t end = read_clock32_after(addr);
    bool all_lanes_correct = __all_sync(0xffffffffu, addr - base == 4u * ((threadIdx.x + 37 * count) & 1023));
    if (threadIdx.x == 0) {
        out[0] = {start, end, slot, addr - base, all_lanes_correct};
    } else { return; }
}

template<int count>
__device__ __forceinline__ void bandwidth_sample(WarpSample* out) {
    __shared__ alignas(128) uint4 buf[512];
    buf[threadIdx.x] = make_uint4(threadIdx.x, threadIdx.x + 1, threadIdx.x + 2, threadIdx.x + 3);
    uint32_t addr = __cvta_generic_to_shared(buf + threadIdx.x);
    uint32_t slot = read_warpid();
    uint32_t sums[4] = {};
    __syncthreads();
    uint32_t start = read_clock32_after(addr);
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        uint32_t x, y, z, w;
        asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(addr) : "memory");
        sums[i % 4] ^= x ^ y ^ z ^ w;
    }
    uint32_t sink = sums[0] ^ sums[1] ^ sums[2] ^ sums[3];
    uint32_t end = read_clock32_after(sink);
    sink = __reduce_xor_sync(0xffffffffu, sink);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        out[threadIdx.x / 32] = {start, end, slot, sink, true};
    } else { return; }
}

// Stable function names identify both the measured binary and its timed SASS.
#define COMPUTE(name, op, chains, n) \
extern "C" __global__ void name##_##n(WarpSample* out, uint32_t seed) { compute_sample<Pipe::op, n, chains>(out, seed); }
#define LENGTHS(name, op, chains) COMPUTE(name, op, chains, 64) COMPUTE(name, op, chains, 128) COMPUTE(name, op, chains, 192)
LENGTHS(fma_lat, fma, 1)
LENGTHS(fma_tput, fma, 8)
LENGTHS(add_lat, add, 1)
LENGTHS(add_tput, add, 8)
LENGTHS(logic_lat, logic, 1)
LENGTHS(logic_tput, logic, 8)
LENGTHS(pair_lat, pair, 1)
LENGTHS(pair_tput, pair, 8)
LENGTHS(ex2_lat, ex2, 1)
LENGTHS(ex2_tput, ex2, 8)

#define MEMORY(name, probe, n) \
extern "C" __global__ void name##_##n(WarpSample* out, uint32_t) { probe<n>(out); }
#define MATRIX(name, n, serial) \
extern "C" __global__ __launch_bounds__(128, 1) void name##_##n(WarpSample* out, uint32_t) { matrix_sample<n, serial>(out); }
MEMORY(chase, chase_sample, 64) MEMORY(chase, chase_sample, 128) MEMORY(chase, chase_sample, 192)
MEMORY(smem_bw, bandwidth_sample, 64) MEMORY(smem_bw, bandwidth_sample, 128) MEMORY(smem_bw, bandwidth_sample, 192)
MATRIX(matrix_tput, 64, false) MATRIX(matrix_tput, 128, false) MATRIX(matrix_tput, 192, false)
MATRIX(matrix_lat, 16, true) MATRIX(matrix_lat, 32, true) MATRIX(matrix_lat, 48, true)

using Probe = void (*)(WarpSample*, uint32_t);
struct PairedMeasurement {
    double elapsed_cycles_per_step;
    bool verified;
};

static PairedMeasurement measure_series(const char* name, std::array<Probe, 3> probes, int n, int warps, WarpSample* device) {
    std::array<WarpSample, 16> samples{};
    int cycles[9][3] = {};
    std::array<int, 4> counts{};
    bool verified = true;
    uint32_t seed = 7;
    void* args[] = {&device, &seed};
    for (int pass = 0; pass < 2; ++pass) {
        for (Probe probe : probes) {
            CUDA_CHECK(cudaLaunchKernel((const void*)probe, 1, warps * 32, args, 0, nullptr));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int repeat = 0; repeat < 9; ++repeat) {
        for (int step = 0; step < 3; ++step) {
            int length = (step + repeat + 1) % 3;
            CUDA_CHECK(cudaLaunchKernel((const void*)probes[length], 1, warps * 32, args, 0, nullptr));
            CUDA_CHECK(cudaMemcpy(samples.data(), device, warps * sizeof(WarpSample), cudaMemcpyDeviceToHost));
            counts.fill(0);
            // Signed offsets from one warp's start also work across a clock32 wrap.
            int first = 0, last = 0;
            for (int w = 0; w < warps; ++w) {
                const WarpSample& sample = samples[w];
                first = std::min(first, int32_t(sample.start - samples[0].start));
                last = std::max(last, int32_t(sample.end - samples[0].start));
                ++counts[sample.slot % 4];
                verified &= sample.verified && sample.end != sample.start;
                if (!std::strcmp(name, "chase")) {
                    verified &= sample.sink == 4u * ((37 * n * (length + 1)) & 1023);
                } else { /* The other probes consume register results. */ }
            }
            verified &= warps == 1 || std::all_of(counts.begin(), counts.end(),
                                                  [warps](int count) { return count == warps / 4; });
            cycles[repeat][length] = last - first;
        }
    }
    std::printf("{\"probe\":\"%s\",\"warps\":%d,\"lengths\":[%d,%d,%d],\"repeats\":9,"
                "\"smsp_warp_counts\":[%d,%d,%d,%d],\"verified\":%s,\"cycles\":[",
                name, warps, n, 2*n, 3*n, counts[0], counts[1], counts[2], counts[3], verified ? "true" : "false");
    std::array<double, 9> slopes{};
    for (int i = 0; i < 9; ++i) {
        std::printf("%s[%d,%d,%d]", i ? "," : "", cycles[i][0], cycles[i][1], cycles[i][2]);
        slopes[i] = double(cycles[i][1] - cycles[i][0]) / n;
    }
    std::sort(slopes.begin(), slopes.end());
    std::printf("],\"median_elapsed_cycles_per_step\":%.9f", slopes[4]);
    if (!std::strcmp(name, "smem_bw")) {
        std::printf(",\"bytes_per_warp_load\":512");
    } else { /* Instruction units. */ }
    std::printf("}");
    return {slopes[4], verified};
}

// Streaming uint4 global reads using ld.global.cg (L1 bypass -> targets L2 / HBM).
// Repeating inside the kernel avoids kernel-launch overhead on small L2-resident buffers.
__global__ void bench_global_bw_cg(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_vec, int reps) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    #pragma unroll 1
    for (int r = 0; r < reps; ++r) {
        for (size_t i = tid; i < n_vec; i += stride) {
            uint32_t x, y, z, w;
            const uint4* ptr = src + i;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(ptr));
            acc ^= x ^ y ^ z ^ w;
        }
    }
    if (acc == 0xDEADBEEFu) {
        sink[tid & 255u] = acc;
    } else {
        return;
    }
}

static double measure_global_gbps(const uint4* d_buf, uint32_t* d_sink, size_t bytes, int reps, int sm_count) {
    const size_t n_vec = bytes / sizeof(uint4);
    const int blocks = sm_count * 8;
    const int threads = 256;
    bench_global_bw_cg<<<blocks, threads>>>(d_buf, d_sink, n_vec, 2);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    bench_global_bw_cg<<<blocks, threads>>>(d_buf, d_sink, n_vec, reps);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    if (ms <= 0.0f) {
        return 0.0;
    } else {
        const double total_bytes = static_cast<double>(bytes) * static_cast<double>(reps);
        return total_bytes / (static_cast<double>(ms) * 1e6);
    }
}

static int compute_peak_concurrent_ctas(const std::vector<WarpIdRecord>& sm_rows) {
    std::vector<std::pair<uint64_t, int>> events;
    // Build one envelope per CTA on this SM.
    std::vector<uint32_t> ctas;
    for (const auto& r : sm_rows) {
        if (std::find(ctas.begin(), ctas.end(), r.cta_x) == ctas.end()) {
            ctas.push_back(r.cta_x);
        } else {
            continue;
        }
    }
    for (uint32_t cta : ctas) {
        uint64_t lo = UINT64_MAX;
        uint64_t hi = 0;
        for (const auto& r : sm_rows) {
            if (r.cta_x == cta) {
                lo = std::min(lo, r.start_ns);
                hi = std::max(hi, r.end_ns);
            } else {
                continue;
            }
        }
        events.push_back({lo, 1});
        events.push_back({std::max(lo, hi), -1});
    }
    std::sort(events.begin(), events.end());
    int active = 0;
    int peak = 0;
    for (const auto& ev : events) {
        active += ev.second;
        if (active > peak) {
            peak = active;
        } else {
            continue;
        }
    }
    return peak;
}

static void run_warpid_probe(int sm_count, int ctas_per_sm, int threads_per_cta, size_t smem_bytes,
                             uint32_t hotspot_warp, const char* label) {
    const int grid = sm_count * ctas_per_sm;
    const int warps_per_cta = threads_per_cta / 32;
    const int total_warps = grid * warps_per_cta;
    WarpIdRecord* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(WarpIdRecord) * total_warps));
    if (smem_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(probe_warpid_smsp, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_bytes)));
    } else {
        (void)0;
    }
    probe_warpid_smsp<<<grid, threads_per_cta, smem_bytes>>>(d_out, hotspot_warp, 4096u);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<WarpIdRecord> h_out(total_warps);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(WarpIdRecord) * total_warps, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    int migrated = 0;
    uint32_t max_smid = 0;
    uint32_t max_warpid = 0;
    int sample_sm = static_cast<int>(h_out[0].entry_smid);
    std::vector<WarpIdRecord> sample_rows;
    for (const auto& r : h_out) {
        if (r.entry_warpid != r.exit_warpid || r.entry_smid != r.exit_smid) {
            migrated += 1;
        } else {
            (void)0;
        }
        if (r.entry_smid > max_smid) {
            max_smid = r.entry_smid;
        } else {
            (void)0;
        }
        if (r.entry_warpid > max_warpid) {
            max_warpid = r.entry_warpid;
        } else {
            (void)0;
        }
        if (static_cast<int>(r.entry_smid) == sample_sm) {
            sample_rows.push_back(r);
        } else {
            (void)0;
        }
    }
    const int obs_conc = compute_peak_concurrent_ctas(sample_rows);

    std::printf("    \"%s\": {\n", label);
    std::printf("      \"grid\": %d, \"warps_per_cta\": %d, \"hotspot_warp_in_cta\": %u,\n",
                grid, warps_per_cta, hotspot_warp);
    std::printf("      \"migrated_warps\": %d, \"max_smid\": %u, \"max_warpid\": %u,\n",
                migrated, max_smid, max_warpid);
    std::printf("      \"sample_sm\": %d, \"observed_max_concurrent_ctas\": %d, \"sample_sm_warps\": [\n",
                sample_sm, obs_conc);
    for (size_t i = 0; i < sample_rows.size(); ++i) {
        const auto& r = sample_rows[i];
        if (i > 0) {
            std::printf(",\n");
        } else {
            (void)0;
        }
        std::printf("        {\"cta_x\": %u, \"warp_in_cta\": %u, \"entry_smid\": %u, \"exit_smid\": %u, "
                    "\"entry_warpid\": %u, \"exit_warpid\": %u, \"cycles\": %u}",
                    r.cta_x, r.warp_in_cta, r.entry_smid, r.exit_smid, r.entry_warpid, r.exit_warpid,
                    r.end_clk - r.start_clk);
    }
    std::printf("\n      ]\n    }");
}

int main(int argc, char** argv) {
    bool warpid_only = (argc > 1 && std::strcmp(argv[1], "--warpid-only") == 0);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpyToSymbol(timer_floor, &zero, sizeof(zero)));
    const int sm_count = prop.multiProcessorCount;
    const int arch = prop.major * 10 + prop.minor;

    std::printf("{\n  \"schema_version\": 2, \"calibration_method\": \"differential_saturated_v2\", \"compiler_version\": \"%d.%d\",\n", __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    std::printf("  \"device_name\": \"%s\",\n", prop.name);
    std::printf("  \"arch\": %d,\n", arch);
    std::printf("  \"sm_count\": %d,\n", sm_count);
    std::printf("  \"l2_cache_bytes\": %d,\n", prop.l2CacheSize);
    std::printf("  \"smem_per_sm_bytes\": %zu,\n", prop.sharedMemPerMultiprocessor);
    std::printf("  \"hbm_total_bytes\": %zu,\n", prop.totalGlobalMem);

    std::printf("  \"warpid_probes\": {\n");
    run_warpid_probe(sm_count, 1, 384, 128u * 1024u, 11u, "single_cta_12w");
    std::printf(",\n");
    run_warpid_probe(sm_count, 4, 128, 1024u, 0u, "multi_cta_4w");
    std::printf("\n  }");

    if (warpid_only) {
        std::printf("\n}\n");
        return 0;
    } else {
        (void)0;
    }

    uint32_t* d_cyc = nullptr;
    uint64_t* d_ns = nullptr;
    float* d_fsink = nullptr;
    uint32_t* d_usink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ns, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_fsink, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_usink, 256 * sizeof(uint32_t)));

    // 1. Measured SM clock (MHz).
    bench_clock_mhz<<<1, 32>>>(d_cyc, d_ns, d_fsink, 200000u, 1.00001f, 0.0001f);
    CUDA_CHECK(cudaDeviceSynchronize());
    bench_clock_mhz<<<1, 32>>>(d_cyc, d_ns, d_fsink, 200000u, 1.00001f, 0.0001f);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t clk_cyc = 0;
    uint64_t clk_ns = 0;
    CUDA_CHECK(cudaMemcpy(&clk_cyc, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&clk_ns, d_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    const double measured_clock_mhz = (clk_ns > 0)
        ? (static_cast<double>(clk_cyc) * 1000.0) / static_cast<double>(clk_ns)
        : 0.0;

    WarpSample* device_samples;
    CUDA_CHECK(cudaMalloc(&device_samples, 16 * sizeof(WarpSample)));
    std::printf(",\n  \"measurements\": {\"series\":[");
    bool first = true;
    std::map<std::string, double> summaries;
    auto measure = [&](const char* name, std::array<Probe, 3> kernels, int n, int warps) {
        std::printf("%s",first?"":",");
        first = false;
        const PairedMeasurement sample = measure_series(name, kernels, n, warps, device_samples);
        const std::string probe(name);
        if (probe == "smem_bw") {
            summaries[probe] = sample.elapsed_cycles_per_step > 0 ? 512.0 * warps / sample.elapsed_cycles_per_step : 0.0;
        } else if (probe.find("_tput") != std::string::npos && probe != "matrix_tput") {
            summaries[probe] = 4.0 * sample.elapsed_cycles_per_step / warps;
        } else {
            summaries[probe] = sample.elapsed_cycles_per_step;
        }
        return sample.verified;
    };
#define SERIES(name, warps) measure(#name, {name##_64, name##_128, name##_192}, 64, warps)
    SERIES(fma_lat, 1);
    SERIES(add_lat, 1);
    SERIES(logic_lat, 1);
    SERIES(pair_lat, 1);
    SERIES(ex2_lat, 1);
    for (int warps : {4,8,16}) {
        SERIES(fma_tput, warps);
        SERIES(add_tput, warps);
        SERIES(logic_tput, warps);
        SERIES(pair_tput, warps);
        SERIES(ex2_tput, warps);
    }
    bool chase_ok = SERIES(chase, 1);
    for (int warps : {8,16}) SERIES(smem_bw, warps);
    bool matrix_ok = SERIES(matrix_tput, 4);
    matrix_ok &= measure("matrix_lat", {matrix_lat_16,matrix_lat_32,matrix_lat_48},16,4);
    CUDA_CHECK(cudaFree(device_samples));

    // 5. L2 (16 MiB working set with L1-bypass .cg loads) & HBM (512 MiB working set) aggregate bandwidth.
    const size_t l2_bytes = 16ull * 1024ull * 1024ull;
    const size_t hbm_bytes = 512ull * 1024ull * 1024ull;
    uint4* d_mem = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mem, hbm_bytes));
    CUDA_CHECK(cudaMemset(d_mem, 1, hbm_bytes));
    const double l2_gbps = measure_global_gbps(d_mem, d_usink, l2_bytes, 64, sm_count);
    const double hbm_gbps = measure_global_gbps(d_mem, d_usink, hbm_bytes, 8, sm_count);
    CUDA_CHECK(cudaFree(d_mem));

    CUDA_CHECK(cudaFree(d_cyc));
    CUDA_CHECK(cudaFree(d_ns));
    CUDA_CHECK(cudaFree(d_fsink));
    CUDA_CHECK(cudaFree(d_usink));

    std::printf("],\n    \"measured_clock_mhz\": %.3f,\n", measured_clock_mhz);
    std::printf("    \"differential_summary\": {");
    first = true;
    for (const auto& item : summaries) {
        std::printf("%s\"%s\":%.9f", first ? "" : ",", item.first.c_str(), item.second);
        first = false;
    }
    std::printf("},\n");
    std::printf("    \"wgmma_verified\": %s, \"smem_chase_verified\": %s,\n", matrix_ok?"true":"false", chase_ok?"true":"false");
    std::printf("    \"l2_bw_gb_per_s_total\": %.3f,\n", l2_gbps);
    std::printf("    \"hbm_bw_gb_per_s_total\": %.3f\n", hbm_gbps);
    std::printf("  }\n}\n");
    return 0;
}
