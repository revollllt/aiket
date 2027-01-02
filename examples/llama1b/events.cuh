// Llama 3.2 1B decode, excerpts from HazyResearch/Megakernels.
// Copyright (c) 2025 HazyResearch
// See LICENSE. AIKET scans the marked excerpts against the original -lineinfo.
#include "aiket_markers.cuh"

enum class Event {
    MatvecTile,
    StoreTile,
    RmsInputPrep,
    QkvStore,
    QkvStoreWait,
    LogitsSourceRelease,
};

AIKET_BEGIN(Event::MatvecTile);
#line 176 "matvec_pipeline.cuh"
int weight_page = get_weight_page(s, input_stage, page_index);
kittens::wait(weights_arrived(s, input_stage),
     (i % (2 * INPUT_PIPELINE_STAGES)) >= INPUT_PIPELINE_STAGES);
kittens::wait(outputs_finished(s, output_stage),
     (i % (2 * OUTPUT_PIPELINE_STAGES)) < OUTPUT_PIPELINE_STAGES);
kittens::st_bf<16, REDUCTION_DIM_PER_WARP> &weights =
    reinterpret_cast<kittens::st_bf<16, REDUCTION_DIM_PER_WARP> *>(
        s.pages[weight_page].ptr())[kittens::warpid() % WARPS_PER_PAGE];

kittens::sv_fl<16> &out_smem = *reinterpret_cast<kittens::sv_fl<16> *>(
    get_output_start(s, output_stage) +
    (kittens::warpid() * SCRATCH_BYTES_PER_WARP));

if (i == 0) {
    s.record(megakernel::TEVENT_FIRST_USE);
} else if (i == inst.iters - 1) {
    s.record(megakernel::TEVENT_LAST_USE);
}

matvec(out_smem, weights, activations_vec);

kittens::warp::sync();
kittens::warp::arrive(outputs_arrived(s, output_stage));
AIKET_END(Event::MatvecTile);

AIKET_BEGIN(Event::StoreTile);
#line 225 "matvec_pipeline.cuh"
kittens::wait(sem, bit);

if (i == 0) {
    s.record(megakernel::TEVENT_FIRST_STORE);
} else if (i == inst.iters - 1) {
    s.record(megakernel::TEVENT_LAST_STORE);
}

pipeline_specifics::store(s, g, inst, i, output_stage);

if ((i + 1) % iter_scale == 0) {
    for (int j = 0; j < iter_scale; j++) {
        auto stage_to_arrive = (i - j) % OUTPUT_PIPELINE_STAGES;
        kittens::warp::arrive(outputs_finished(s, stage_to_arrive));
    }
}
output_stage = (output_stage + 1) % OUTPUT_PIPELINE_STAGES;
AIKET_END(Event::StoreTile);

AIKET_BEGIN(Event::RmsInputPrep);
#line 312 "matvec_pipeline.cuh"
if (kittens::laneid() == 0 && kittens::warpid() == 0) {
    parsed_instruction inst{s};

    int activation_page = get_activation_page(s);

    s.wait_page_ready(activation_page);
    auto &activations = get_activations(s);

    auto &sem = activations_arrived(s);

    // kittens::tma::expect(sem, activations);

    // Activation
    s.record(megakernel::TEVENT_AT_GMEM_WAIT);
    pipeline_specifics::gmem_wait(g, s);
    s.record(megakernel::TEVENT_DONE_GMEM_WAIT);

    // kittens::tma::load_async<cache_policy::EVICT_LAST>(activations, g.*ActPtr,
    // {}, sem);
}
kittens::group<Config::NUM_CONSUMER_WARPS>::sync(3);

kittens::warp::load(activations_smem, g.*ActPtr, {kittens::warpid()});

auto activation_page = get_activation_page(s);

kittens::wait(rms_scale_arrived(s), 0);
AIKET_END(Event::RmsInputPrep);

AIKET_BEGIN(Event::QkvStore);
#line 127 "rms_matvec_rope_append.cu"
if (kittens::laneid() == 0) {

    if (block_idx < K_BLK_START) { // Q
        kittens::tma::store_async<cache_policy::EVICT_LAST>(
            g.q_post_rope, qkv_proj_smem_bf, {0, 0, 0, block_idx});
    } else if (block_idx < V_BLK_START) { // K
        int base_index =
            (block_idx - K_BLK_START) * Globals::matvec_block_size;
        int head_idx = base_index / Globals::head_dim;
        int dim_idx = (base_index % Globals::head_dim) /
                      Globals::matvec_block_size;
        kittens::tma::store_async<cache_policy::EVICT_LAST>(
            g.k_cache, qkv_proj_smem_bf,
            {inst.layer_idx, static_cast<int>(g.pos_id), head_idx,
             dim_idx});
    } else { // V
        int base_index =
            (block_idx - V_BLK_START) * Globals::matvec_block_size;
        int head_idx = base_index / Globals::head_dim;
        int dim_idx = (base_index % Globals::head_dim) /
                      Globals::matvec_block_size;
        kittens::tma::store_async<cache_policy::EVICT_LAST>(
            g.v_cache, qkv_proj_smem_bf,
            {inst.layer_idx, static_cast<int>(g.pos_id), head_idx,
             dim_idx});
    }

    s.record(megakernel::TEVENT_AT_GMEM_STORE);

    AIKET_BEGIN(Event::QkvStoreWait);
#line 156 "rms_matvec_rope_append.cu"
    kittens::tma::store_async_wait();
    AIKET_END(Event::QkvStoreWait);

#line 161 "rms_matvec_rope_append.cu"
    atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1, block_idx / 4}],
              1);
    s.record(megakernel::TEVENT_DONE_GMEM_STORE);
}

kittens::warp::sync();
AIKET_END(Event::QkvStore);

AIKET_BEGIN(Event::LogitsSourceRelease);
#line 68 "rms_lm_head.cu"
if (kittens::warp::laneid() == 0) {
    s.record(megakernel::TEVENT_OUTPUT_READY);

    kittens::tma::store_async<cache_policy::EVICT_LAST>(
        g.logits, logits_smem_bf, {0, 0, 0, block_idx});
    kittens::tma::store_async_read_wait();
}

kittens::warp::sync();
AIKET_END(Event::LogitsSourceRelease);
