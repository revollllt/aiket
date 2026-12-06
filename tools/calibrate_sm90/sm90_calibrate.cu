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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__device__ __forceinline__ uint32_t read_clock32_after(uint32_t dep) {
    uint32_t v;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(v) : "r"(dep));
    return v;
}

__device__ __forceinline__ uint64_t read_globaltimer64() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__device__ __forceinline__ uint64_t read_globaltimer64_after(uint32_t dep) {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) : "r"(dep));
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

// Per-SMSP compute pipe benchmarks: latency (ILP=1) and throughput (ILP=8, 32 ops/iter).
// ALU alternates add.s32 + xor.b32 with live runtime operands so ptxas emits pure IADD3/LOP3
// without folding into LEA/IMAD.
// mode: 0=fma_lat, 1=fma_tput, 2=alu_lat, 3=alu_tput, 4=sfu_lat, 5=sfu_tput
__global__ void bench_compute_pipe(
    uint32_t* out_cycles,
    float* out_sink,
    int mode,
    int outer_iters,
    int32_t alu_step,
    int32_t alu_mask,
    float fma_mul,
    float fma_add
) {
    const uint32_t lane = threadIdx.x & 31u;
    float f0 = 0.01f * static_cast<float>(lane + 1u);
    float f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    float f4 = f0 + 0.4f, f5 = f0 + 0.5f, f6 = f0 + 0.6f, f7 = f0 + 0.7f;
    int32_t a0 = static_cast<int32_t>(lane + 1u);
    int32_t a1 = a0 + alu_step, a2 = a1 + alu_step, a3 = a2 + alu_step;
    int32_t a4 = a3 + alu_step, a5 = a4 + alu_step, a6 = a5 + alu_step, a7 = a6 + alu_step;

    __syncwarp();
    const uint32_t c0 = read_clock32();

    if (mode == 0) {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(fma_mul), "f"(fma_add));
            }
        }
    } else if (mode == 1) {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f4) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f5) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f6) : "f"(fma_mul), "f"(fma_add));
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f7) : "f"(fma_mul), "f"(fma_add));
            }
        }
    } else if (mode == 2) {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a0) : "r"(alu_step));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a0) : "r"(alu_mask));
            }
        }
    } else if (mode == 3) {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a0) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a1) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a2) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a3) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a4) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a5) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a6) : "r"(alu_step));
                asm volatile("add.s32 %0, %0, %1;" : "+r"(a7) : "r"(alu_step));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a0) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a1) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a2) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a3) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a4) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a5) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a6) : "r"(alu_mask));
                asm volatile("xor.b32 %0, %0, %1;" : "+r"(a7) : "r"(alu_mask));
            }
        }
    } else if (mode == 4) {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f0));
            }
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < outer_iters; ++i) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f0));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f1));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f2));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f3));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f4));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f5));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f6));
                asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(f7));
            }
        }
    }

    const float combined = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7
                         + static_cast<float>(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    __syncwarp();
    const uint32_t c1 = read_clock32_after(__float_as_uint(combined));
    if (lane == 0) {
        *out_cycles = c1 - c0;
        *out_sink = combined;
    } else {
        return;
    }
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

// Unrolled WGMMA throughput stream (64 pipelined WGMMAs, 1 commit/wait) with __launch_bounds__(128, 1)
// so ptxas keeps full register budget and does not serialize across a loop backedge.
__global__ __launch_bounds__(128, 1) void bench_wgmma_bf16_tput(uint32_t* out_cycles, float* out_check) {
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
    const uint32_t c0 = read_clock32();

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        wgmma_m64n128k16_bf16_ss(acc, desc_a, desc_b);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    __syncthreads();
    const uint32_t c1 = read_clock32_after(__float_as_uint(acc[0] + acc[63]));
    if (threadIdx.x == 0) {
        *out_cycles = c1 - c0;
        out_check[0] = acc[0];
        out_check[1] = acc[63];
    } else {
        return;
    }
#else
    if (threadIdx.x == 0) {
        *out_cycles = 0;
        out_check[0] = 0.0f;
        out_check[1] = 0.0f;
    } else {
        return;
    }
#endif
}

// Serialized WGMMA completion latency (32 back-to-back commit+wait_group 0).
__global__ __launch_bounds__(128, 1) void bench_wgmma_bf16_lat(uint32_t* out_cycles, float* out_check, int iters) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ alignas(128) uint16_t smem_a[64 * 16];
    __shared__ alignas(128) uint16_t smem_b[128 * 16];
    for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x) {
        const bool hi_k = (i & 127) >= 64;
        smem_a[i] = hi_k ? 0x4000u : 0x3F80u;
    }
    for (int i = threadIdx.x; i < 128 * 16; i += blockDim.x) {
        const bool hi_k = (i & 127) >= 64;
        smem_b[i] = hi_k ? 0x4040u : 0x3F80u;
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
    const uint32_t c0 = read_clock32();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        wgmma_m64n128k16_bf16_ss(acc, desc_a, desc_b);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }

    __syncthreads();
    const uint32_t c1 = read_clock32_after(__float_as_uint(acc[0] + acc[63]));
    if (threadIdx.x == 0) {
        *out_cycles = c1 - c0;
        out_check[0] = acc[0];
        out_check[1] = acc[63];
    } else {
        return;
    }
#else
    if (threadIdx.x == 0) {
        *out_cycles = 0;
        out_check[0] = 0.0f;
        out_check[1] = 0.0f;
    } else {
        return;
    }
#endif
}

// SMEM pointer-chase latency with explicit data dependency into the closing %clock read.
__global__ void bench_smem_latency(uint32_t* out_cycles, uint32_t* out_sink, int iters) {
    __shared__ uint32_t chain[1024];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 1024; ++i) {
            chain[i] = static_cast<uint32_t>((i + 37) & 1023);
        }
        uint32_t idx = 0;
        const uint32_t c0 = read_clock32();
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            idx = chain[idx];
        }
        const uint32_t c1 = read_clock32_after(idx);
        *out_cycles = c1 - c0;
        *out_sink = idx;
    } else {
        return;
    }
}

// Bank-conflict-free LDS.128 per-SM bandwidth consuming all 4 vector lanes per load.
__global__ void bench_smem_bw(uint32_t* out_cycles, uint32_t* out_sink, int iters, uint32_t step) {
    __shared__ alignas(128) uint4 buf[256];
    buf[threadIdx.x] = make_uint4(threadIdx.x, threadIdx.x + 1, threadIdx.x + 2, threadIdx.x + 3);
    __syncthreads();

    uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(&buf[0]));
    uint32_t idx = threadIdx.x;
    uint32_t acc = 0;
    const uint32_t c0 = read_clock32();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        const uint32_t a0 = base + (((idx + 0u) & 255u) << 4);
        const uint32_t a1 = base + (((idx + 32u) & 255u) << 4);
        const uint32_t a2 = base + (((idx + 64u) & 255u) << 4);
        const uint32_t a3 = base + (((idx + 96u) & 255u) << 4);
        uint32_t x0, y0, z0, w0, x1, y1, z1, w1, x2, y2, z2, w2, x3, y3, z3, w3;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(y0), "=r"(z0), "=r"(w0) : "r"(a0));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1), "=r"(y1), "=r"(z1), "=r"(w1) : "r"(a1));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x2), "=r"(y2), "=r"(z2), "=r"(w2) : "r"(a2));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x3), "=r"(y3), "=r"(z3), "=r"(w3) : "r"(a3));
        acc ^= (x0 ^ y0 ^ z0 ^ w0) ^ (x1 ^ y1 ^ z1 ^ w1) ^ (x2 ^ y2 ^ z2 ^ w2) ^ (x3 ^ y3 ^ z3 ^ w3);
        idx = (idx + step) & 255u;
    }
    __syncthreads();
    const uint32_t c1 = read_clock32_after(acc);
    if (threadIdx.x == 0) {
        *out_cycles = c1 - c0;
        *out_sink = acc;
    } else {
        return;
    }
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
    const int sm_count = prop.multiProcessorCount;
    const int arch = prop.major * 10 + prop.minor;

    std::printf("{\n");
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
    float* d_wgmma_chk = nullptr;
    uint32_t* d_usink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ns, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_fsink, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wgmma_chk, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_usink, 256 * sizeof(uint32_t)));

    // 1. Measured SM clock (MHz).
    bench_clock_mhz<<<1, 32>>>(d_cyc, d_ns, d_fsink, 200000u, 1.00001f, 0.0001f);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t clk_cyc = 0;
    uint64_t clk_ns = 0;
    CUDA_CHECK(cudaMemcpy(&clk_cyc, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&clk_ns, d_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    const double measured_clock_mhz = (clk_ns > 0)
        ? (static_cast<double>(clk_cyc) * 1000.0) / static_cast<double>(clk_ns)
        : 0.0;

    // 2. Per-SMSP compute pipes (32 ops per outer_iter).
    auto run_pipe = [&](int mode, int outer) -> double {
        bench_compute_pipe<<<1, 32>>>(d_cyc, d_fsink, mode, outer, 3, 0x5A5A5A5A, 0.9999f, 0.0001f);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t c = 0;
        CUDA_CHECK(cudaMemcpy(&c, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return static_cast<double>(c) / static_cast<double>(outer * 32);
    };
    const double fma_lat_cyc = run_pipe(0, 256);
    const double fma_cyc_per_warp = run_pipe(1, 256);
    const double alu_lat_cyc = run_pipe(2, 256);
    const double alu_cyc_per_warp = run_pipe(3, 256);
    const double sfu_lat_cyc = run_pipe(4, 128);
    const double sfu_cyc_per_warp = run_pipe(5, 128);

    // 3. WGMMA m64n128k16 BF16 throughput stream & completion latency + exact numerical check.
    uint32_t wgmma_tput_c = 0, wgmma_lat_c = 0;
    float h_chk_tput[2] = {0.0f, 0.0f};
    float h_chk_lat[2] = {0.0f, 0.0f};
    bench_wgmma_bf16_tput<<<1, 128>>>(d_cyc, d_wgmma_chk);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&wgmma_tput_c, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_chk_tput, d_wgmma_chk, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    bench_wgmma_bf16_lat<<<1, 128>>>(d_cyc, d_wgmma_chk, 32);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&wgmma_lat_c, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_chk_lat, d_wgmma_chk, 2 * sizeof(float), cudaMemcpyDeviceToHost));
    const double wgmma_m64n128k16_tput_cyc = static_cast<double>(wgmma_tput_c) / 64.0;
    const double wgmma_m64n128k16_lat_cyc = static_cast<double>(wgmma_lat_c) / 32.0;
    const float exp_tput = 56.0f * 64.0f;
    const float exp_lat = 56.0f * 32.0f;
    const bool wgmma_verified = (
        wgmma_tput_c > 0 && wgmma_lat_c > 0
        && std::fabs(h_chk_tput[0] - exp_tput) < 1e-2f
        && std::fabs(h_chk_tput[1] - exp_tput) < 1e-2f
        && std::fabs(h_chk_lat[0] - exp_lat) < 1e-2f
        && std::fabs(h_chk_lat[1] - exp_lat) < 1e-2f
    );

    // 4. SMEM latency & per-SM bandwidth.
    uint32_t smem_lat_c = 0, smem_bw_c = 0;
    bench_smem_latency<<<1, 32>>>(d_cyc, d_usink, 2048);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&smem_lat_c, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    bench_smem_bw<<<1, 256>>>(d_cyc, d_usink, 512, 16u);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&smem_bw_c, d_cyc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const double smem_lat_cyc = static_cast<double>(smem_lat_c) / 2048.0;
    const double smem_bw_b_per_cyc = (smem_bw_c > 0)
        ? (256.0 * 4.0 * 16.0 * 512.0) / static_cast<double>(smem_bw_c)
        : 0.0;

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
    CUDA_CHECK(cudaFree(d_wgmma_chk));
    CUDA_CHECK(cudaFree(d_usink));

    std::printf(",\n  \"measurements\": {\n");
    std::printf("    \"measured_clock_mhz\": %.3f,\n", measured_clock_mhz);
    std::printf("    \"vec_fma_lat_cycles\": %.3f,\n", fma_lat_cyc);
    std::printf("    \"vec_fma_cycles_per_warp\": %.3f,\n", fma_cyc_per_warp);
    std::printf("    \"vec_alu_lat_cycles\": %.3f,\n", alu_lat_cyc);
    std::printf("    \"vec_alu_cycles_per_warp\": %.3f,\n", alu_cyc_per_warp);
    std::printf("    \"sfu_lat_cycles\": %.3f,\n", sfu_lat_cyc);
    std::printf("    \"sfu_cycles_per_warp\": %.3f,\n", sfu_cyc_per_warp);
    std::printf("    \"wgmma_m64n128k16_bf16_tput_cycles\": %.3f,\n", wgmma_m64n128k16_tput_cyc);
    std::printf("    \"wgmma_m64n128k16_bf16_lat_cycles\": %.3f,\n", wgmma_m64n128k16_lat_cyc);
    std::printf("    \"wgmma_verified\": %s,\n", wgmma_verified ? "true" : "false");
    std::printf("    \"wgmma_check_observed\": [%.2f, %.2f, %.2f, %.2f],\n",
                h_chk_tput[0], h_chk_tput[1], h_chk_lat[0], h_chk_lat[1]);
    std::printf("    \"smem_lat_cycles\": %.3f,\n", smem_lat_cyc);
    std::printf("    \"smem_bw_bytes_per_cycle_per_sm\": %.3f,\n", smem_bw_b_per_cyc);
    std::printf("    \"l2_bw_gb_per_s_total\": %.3f,\n", l2_gbps);
    std::printf("    \"hbm_bw_gb_per_s_total\": %.3f\n", hbm_gbps);
    std::printf("  }\n}\n");
    return 0;
}
