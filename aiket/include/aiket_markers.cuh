/*
 * CUDA source markers for AIKET.
 *
 * Compile clean U.cubin with -DAIKET_ENABLE=0 (default): all macros expand to no-ops.
 * Compile marked M.cubin with -DAIKET_ENABLE=1 -lineinfo: emits 1-2 non-memory PTX
 * sentinel instructions (pmevent.mask) plus ELF metadata strings so `aiket match`
 * deterministically recovers exact PCs and payload registers in clean U.cubin.
 * Alternatively, -DAIKET_SOURCE_CAPACITY=N compiles an actual recorder into
 * the kernel. Use explicit site IDs and AIKET_TRACE_SCOPE in this mode.
 */
#pragma once

#include <stdint.h>

#ifndef AIKET_ENABLE
#define AIKET_ENABLE 0
#endif

#define AIKET_CAT2_(a, b) a##b
#define AIKET_CAT_(a, b) AIKET_CAT2_(a, b)

#if AIKET_ENABLE && defined(AIKET_SOURCE_CAPACITY)
#error "Choose either AIKET sentinel matching or source recording"
#endif

#if AIKET_ENABLE || defined(AIKET_SOURCE_CAPACITY)

#define AIKET_DECLARE_SITE(id, phase_str, name_str)                                   \
    __device__ __constant__ __attribute__((used)) const char                          \
        AIKET_CAT_(__aiket_site_meta_, id)[] = "AIKET_SITE:" #id ":" phase_str ":"    \
                                               name_str

#define AIKET_DECLARE_RANGE(start_id, end_id, name_str)                               \
    AIKET_DECLARE_SITE(start_id, "start", name_str);                                  \
    AIKET_DECLARE_SITE(end_id, "end", name_str)

#define AIKET_DECLARE_PUSH_POP(push_id, pop_id, name_str)                             \
    AIKET_DECLARE_SITE(push_id, "push", name_str);                                    \
    AIKET_DECLARE_SITE(pop_id, "pop", name_str)

#define AIKET_DECLARE_POINT(id, name_str)                                             \
    AIKET_DECLARE_SITE(id, "point", name_str)

#define AIKET_DECLARE_SYNC(id, name_str)                                              \
    AIKET_DECLARE_SITE(id, "sync", name_str)

#ifdef AIKET_SOURCE_CAPACITY
#include "aiket_source.cuh"
#define AIKET_DECLARE_PAYLOAD(id)                                                     \
    __device__ __constant__ __attribute__((used)) const char                          \
        AIKET_CAT_(__aiket_payload_meta_, id)[] = "AIKET_PAYLOAD:" #id
#define AIKET_TRACE_SCOPE(buffer) ::aiket::SourceRecorder aiketRecorder(buffer)
#define AIKET_MARK(id) aiketRecorder.record<id>(0u)
#define AIKET_MARK_PAYLOAD(id, payload_u32) aiketRecorder.record<id>(payload_u32)
#define AIKET_SYNC_ANCHOR(id) aiketRecorder.record<id, true>(0u)
#else
#define AIKET_MARK(id)                                                                \
    do {                                                                              \
        asm volatile("pmevent.mask %0;" : : "n"(0x100u | (unsigned int)(id)));        \
    } while (0)

#define AIKET_MARK_PAYLOAD(id, payload_u32)                                           \
    do {                                                                              \
        unsigned int _aiket_payload_val = (unsigned int)(payload_u32);                \
        asm volatile(                                                                 \
            "{\n\t"                                                                   \
            ".reg .pred %%aiket_p;\n\t"                                               \
            "setp.eq.u32 %%aiket_p, %0, %1;\n\t"                                      \
            "@%%aiket_p pmevent.mask %2;\n\t"                                         \
            "}\n\t"                                                                   \
            :                                                                         \
            : "r"(_aiket_payload_val),                                                \
              "n"(0x5a1e7000u | (unsigned int)(id)),                                  \
              "n"(0x100u | (unsigned int)(id)));                                      \
    } while (0)

#endif

#else

#define AIKET_DECLARE_SITE(id, phase_str, name_str) static_assert(true, "")
#define AIKET_DECLARE_RANGE(start_id, end_id, name_str) static_assert(true, "")
#define AIKET_DECLARE_PUSH_POP(push_id, pop_id, name_str) static_assert(true, "")
#define AIKET_DECLARE_POINT(id, name_str) static_assert(true, "")
#define AIKET_DECLARE_SYNC(id, name_str) static_assert(true, "")
#define AIKET_MARK(id) ((void)0)
#define AIKET_MARK_PAYLOAD(id, payload_u32) ((void)(payload_u32))

#endif

/* Range and event aliases for explicit site IDs. */
#define AIKET_RANGE_START(start_id) AIKET_MARK(start_id)
#define AIKET_RANGE_END(end_id) AIKET_MARK(end_id)
#define AIKET_RANGE_START_PAYLOAD(start_id, val) AIKET_MARK_PAYLOAD(start_id, val)
#define AIKET_RANGE_END_PAYLOAD(end_id, val) AIKET_MARK_PAYLOAD(end_id, val)
#define AIKET_EVENT_POINT(id) AIKET_MARK(id)
#define AIKET_EVENT_POINT_PAYLOAD(id, val) AIKET_MARK_PAYLOAD(id, val)
#ifndef AIKET_SOURCE_CAPACITY
#define AIKET_DECLARE_PAYLOAD(id) static_assert(true, "")
#define AIKET_TRACE_SCOPE(buffer) ((void)0)
#define AIKET_SYNC_ANCHOR(id) AIKET_MARK(id)

/*
 * Zero-compiler-intrusion named macros (always stripped before nvcc).
 * Use directly in .cu source without AIKET_DECLARE_* or dual compilation;
 * `aiket trace --cubin U.cubin [--source file.cu]` scans these markers from
 * source and splices SM-clock probes into clean U.cubin via -lineinfo.
 * Declare a direct enum class in the same file for scoped events:
 *   enum class Event { Compute, Done };
 *   AIKET_BEGIN(Event::Compute, tile);
 *   AIKET_END(Event::Compute);
 *   AIKET_INSTANT(Event::Done);
 * The profiler resolves member names. The clean build never evaluates payloads.
 */
#define AIKET_BEGIN(...) do {} while (0)
#define AIKET_INSTANT(...) do {} while (0)
#define AIKET_START(...) do {} while (0)
#define AIKET_END(...) do {} while (0)
#define AIKET_POINT(...) do {} while (0)
#define AIKET_SYNC(...) do {} while (0)
#endif
