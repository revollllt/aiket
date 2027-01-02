// One warp, one loop visit per sample. Keep the arithmetic recurrence in registers.
extern "C" __global__ void probe_chain(float *out, int iterations, float scale, float bias) {
    float x = 1.0f;
    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            x = fmaf(x, scale, bias);
        }
    }
    out[threadIdx.x] = x;
}
