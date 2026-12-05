#include <cuda_runtime.h>
#ifdef IKET_ENABLE
#include <iket/iket.cuh>
IKET_DECLARE_RANGE(example_compute, 1, "affine_iterations", ::iket::Payload::U32);
#endif

extern "C" __global__ void affine_iterations(const float* input, float* output, unsigned size) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) { return; }
    float value = input[index];
#ifdef IKET_ENABLE
    IKET_RANGE_PUSH(example_compute, 0u);
#endif
#pragma unroll 1
    for (unsigned iteration = 0; iteration < 256; ++iteration) {
        value = __fmaf_rn(value, 0.999f, 0.001f);
    }
#ifdef IKET_ENABLE
    IKET_RANGE_POP();
#endif
    output[index] = value;
}
