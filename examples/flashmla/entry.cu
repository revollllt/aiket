#include "kernels/sm90/decode/dense/splitkv_mla.cuh"
template void sm90::decode::dense::run_flash_splitkv_mla_kernel<cutlass::bfloat16_t>(DenseAttnDecodeParams &params);
