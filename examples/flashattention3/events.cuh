// FlashAttention-3 Hopper forward, excerpts from Dao-AILab/flash-attention.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// See LICENSE. AIKET scans the marked excerpts against the original -lineinfo.
#include "aiket_markers.cuh"

enum class Event {
    first_qk_gemm,
    first_qk_wait,
    first_softmax_pack,
    qk_gemm,
    rescale,
    pv_gemm,
    qk_wait,
    softmax_pack,
    pv_wait,
    final_pv_gemm,
    final_pv_wait,
};

AIKET_BEGIN(Event::first_qk_gemm);
#line 1169 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
AIKET_BEGIN(Event::first_qk_wait);
#line 1170 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
warpgroup_wait<0>();
AIKET_END(Event::first_qk_wait);
AIKET_END(Event::first_qk_gemm);

AIKET_BEGIN(Event::first_softmax_pack);
#line 1179 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);

Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
// Don't need to store scales to send to WG1 (in the case of LargeHeadDimV) since it's 1.f

softmax.template online_softmax</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
convert_type_out(tOrP_acc, tOrP);
AIKET_END(Event::first_softmax_pack);

// QK(n) and PV(n + 1) overlap. The first wait permits one pending group.
AIKET_BEGIN(Event::qk_gemm);
#line 1207 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
AIKET_BEGIN(Event::rescale);
#line 1208 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
AIKET_END(Event::rescale);

#line 1209 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
if constexpr(!HasQv) {
    if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
}
AIKET_BEGIN(Event::pv_gemm);
#line 1212 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
warp_scheduler_barrier_arrive();
AIKET_BEGIN(Event::qk_wait);
#line 1214 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
warpgroup_wait<1>();
AIKET_END(Event::qk_wait);
AIKET_END(Event::qk_gemm);

#line 1215 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
pipeline_k.consumer_release(smem_pipe_read);  // release K
if constexpr (HasQv) {
    warpgroup_wait<0>();
    pipeline_v.consumer_release(smem_pipe_read_v);  // release V
    consumer_wait(pipeline_v, smem_pipe_read);
    flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
}
scoremod_premask_fn(tSrS);
mask_fn(tSrS, n_block);
AIKET_BEGIN(Event::softmax_pack);
#line 1224 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
cute::copy(softmax.template max_get_scale</*Is_first=*/false, Check_inf>(tSrS), scores_scale);
if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
softmax.template online_softmax</*Is_first=*/false, Check_inf>(tSrS);
if constexpr (!HasQv) {
    AIKET_BEGIN(Event::pv_wait);
#line 1228 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
    warpgroup_wait<0>();
    AIKET_END(Event::pv_wait);
    AIKET_END(Event::pv_gemm);
#line 1229 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
    pipeline_v.consumer_release(smem_pipe_read_v);  // release V
}
if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
AIKET_END(Event::softmax_pack);

AIKET_BEGIN(Event::final_pv_gemm);
#line 1270 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
cute::copy(softmax.finalize(v_descale), scores_scale);
if constexpr (LargeHeadDimV) {
    cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
    store_scales(scores_scale, smem_pipe_read.index());
    cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
}
AIKET_BEGIN(Event::final_pv_wait);
#line 1278 "mainloop_fwd_sm90_tma_gmma_ws.hpp"
warpgroup_wait<0>();
AIKET_END(Event::final_pv_wait);
AIKET_END(Event::final_pv_gemm);
