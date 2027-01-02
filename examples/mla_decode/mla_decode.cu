#include "aiket_markers.cuh"
#include <math.h>
enum class Event { qk_scores, softmax_weights, pv_reduce, normalize_output };
extern "C" __global__ void mla_decode_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ page_table,
    float* __restrict__ out,
    int num_kv_blocks,
    int head_dim
) {
    __shared__ float s_scores[128];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    float q_val = q[bid * head_dim + tid];
    const int* block_pages = page_table + bid * num_kv_blocks;
    float m_i = -1e20f;
    float l_i = 0.0f;
    float acc = 0.0f;

    #pragma unroll 1
    for (int kv = 0; kv < num_kv_blocks; ++kv) {
        AIKET_BEGIN(Event::qk_scores, kv);
        int page_id = block_pages[kv];
        const float* k_ptr = k + page_id * head_dim;
        float score = (float)kv * 1e-3f;
        #pragma unroll 4
        for (int d = 0; d < 16; ++d) {
            score = fmaf(q_val, k_ptr[(tid + d) & 127], score);
        }
        s_scores[tid] = score * 0.125f;
        __syncthreads();
        AIKET_END(Event::qk_scores);

        AIKET_BEGIN(Event::softmax_weights, kv);
        float s_val = s_scores[tid], s_nb = s_scores[tid ^ 1];
        __syncwarp();  // Finish the neighbor reads before replacing scores with probabilities.
        float m_new = fmaxf(m_i, fmaxf(s_val, s_nb));
        float alpha = __expf(m_i - m_new);
        float p = __expf(s_val - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        s_scores[tid] = p;
        __syncthreads();
        AIKET_END(Event::softmax_weights);

        AIKET_BEGIN(Event::pv_reduce, kv);
        float p_val = s_scores[tid];
        const float* v_ptr = v + page_id * head_dim;
        float v_sum = p_val * v_ptr[tid & 127];
        #pragma unroll 4
        for (int d = 1; d < 16; ++d) {
            v_sum = fmaf(p_val, v_ptr[(tid + d) & 127], v_sum);
        }
        acc = acc * alpha + v_sum;
        __syncthreads();
        AIKET_END(Event::pv_reduce);
    }
    AIKET_BEGIN(Event::normalize_output);
    const float result = acc / (l_i + 1e-6f);
    out[bid * head_dim + tid] = result;
    AIKET_END(Event::normalize_output);
}
