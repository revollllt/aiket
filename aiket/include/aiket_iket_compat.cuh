/*
 * Drop-in iket-cuda source-macro compatibility shim for AIKET standalone tracing.
 *
 * Lets existing kernels annotated with IKET_DECLARE_START_END / IKET_DECLARE_RANGE /
 * IKET_DECLARE_MARK / IKET_RANGE_START / IKET_RANGE_END / IKET_RANGE_PUSH /
 * IKET_RANGE_POP / IKET_MARK compile directly to lightweight AIKET pmevent.mask
 * sentinels (zero shared memory, zero runtime collector overhead) when
 * -DAIKET_ENABLE=1 is set, and to no-ops when -DAIKET_ENABLE=0.
 */
#pragma once

#include <stdint.h>
#include "aiket_markers.cuh"

namespace aiket {
namespace detail {

template <unsigned int SiteId>
__device__ __forceinline__ void emit_site() {
#if AIKET_ENABLE
    asm volatile("pmevent.mask %0;" : : "n"(0x100u | SiteId));
#endif
}

template <unsigned int SiteId, typename T>
__device__ __forceinline__ void emit_site(T payload) {
#if AIKET_ENABLE
    unsigned int val = static_cast<unsigned int>(payload);
    asm volatile(
        "{\n\t"
        ".reg .pred %%aiket_p;\n\t"
        "setp.eq.u32 %%aiket_p, %0, %1;\n\t"
        "@%%aiket_p pmevent.mask %2;\n\t"
        "}\n\t"
        :
        : "r"(val), "n"(0x5a1e7000u | SiteId), "n"(0x100u | SiteId));
#else
    (void)payload;
#endif
}

}  // namespace detail
}  // namespace aiket

#if AIKET_ENABLE

#define IKET_DECLARE_START_END(ident, id, name_str, ...)                              \
    namespace aiket_iket_events {                                                     \
    struct ident {                                                                    \
        static constexpr unsigned int start_id = static_cast<unsigned int>(id);       \
        static constexpr unsigned int end_id = static_cast<unsigned int>(id) + 1u;    \
    };                                                                                \
    }                                                                                 \
    AIKET_DECLARE_SITE(id, "start", name_str);                                        \
    __device__ __constant__ __attribute__((used)) const char                          \
        AIKET_CAT_(__aiket_site_meta_end_, ident)[] =                                 \
            "AIKET_SITE:" #id "_END:end:" name_str

#define IKET_DECLARE_RANGE(ident, id, name_str, ...)                                  \
    namespace aiket_iket_events {                                                     \
    struct ident {                                                                    \
        static constexpr unsigned int push_id = static_cast<unsigned int>(id);        \
    };                                                                                \
    }                                                                                 \
    AIKET_DECLARE_SITE(id, "push", name_str)

#define IKET_DECLARE_MARK(ident, id, name_str, ...)                                   \
    namespace aiket_iket_events {                                                     \
    struct ident {                                                                    \
        static constexpr unsigned int mark_id = static_cast<unsigned int>(id);        \
    };                                                                                \
    }                                                                                 \
    AIKET_DECLARE_SITE(id, "point", name_str)

#define IKET_DECLARE_SYNC(ident, id, name_str)                                        \
    namespace aiket_iket_events {                                                     \
    struct ident {                                                                    \
        static constexpr unsigned int sync_id = static_cast<unsigned int>(id);        \
    };                                                                                \
    }                                                                                 \
    AIKET_DECLARE_SITE(id, "sync", name_str)

/* Note: POP uses reserved site ID 63 so any IKET_RANGE_POP() pairs via LIFO stack. */
#ifndef AIKET_IKET_POP_SITE_ID
#define AIKET_IKET_POP_SITE_ID 63u
#endif

#define IKET_RANGE_START(ident, ...)                                                  \
    ::aiket::detail::emit_site<::aiket_iket_events::ident::start_id>(__VA_ARGS__)
#define IKET_RANGE_END(ident, ...)                                                    \
    ::aiket::detail::emit_site<::aiket_iket_events::ident::end_id>(__VA_ARGS__)
#define IKET_RANGE_PUSH(ident, ...)                                                   \
    ::aiket::detail::emit_site<::aiket_iket_events::ident::push_id>(__VA_ARGS__)
#define IKET_RANGE_POP()                                                              \
    ::aiket::detail::emit_site<AIKET_IKET_POP_SITE_ID>()
#define IKET_MARK(ident, ...)                                                         \
    ::aiket::detail::emit_site<::aiket_iket_events::ident::mark_id>(__VA_ARGS__)
#define IKET_SYNC(ident)                                                              \
    ::aiket::detail::emit_site<::aiket_iket_events::ident::sync_id>()

#else

#define IKET_DECLARE_START_END(ident, id, name_str, ...) static_assert(true, "")
#define IKET_DECLARE_RANGE(ident, id, name_str, ...) static_assert(true, "")
#define IKET_DECLARE_MARK(ident, id, name_str, ...) static_assert(true, "")
#define IKET_DECLARE_SYNC(ident, id, name_str) static_assert(true, "")
#define IKET_RANGE_START(ident, ...) do {} while (false)
#define IKET_RANGE_END(ident, ...) do {} while (false)
#define IKET_RANGE_PUSH(ident, ...) do {} while (false)
#define IKET_RANGE_POP() do {} while (false)
#define IKET_MARK(ident, ...) do {} while (false)
#define IKET_SYNC(ident) do {} while (false)

#endif
