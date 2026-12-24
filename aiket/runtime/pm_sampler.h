/*
 * Optional in-process CUPTI PM Sampling collector for AIKET.
 *
 * Uses CUDA 12.6+/13.x cuptiPmSampling + cuptiProfilerHost APIs (linked via
 * libcupti.so with zero external profiler or nsys dependency) to record
 * hardware utilization curves (e.g. 1 MHz / 1000 ns) around instrumented
 * kernel launches, bracketed by inline PTX %globaltimer <-> cuptiGetTimestamp
 * anchors for deterministic timeline alignment.
 *
 * Supports two collection modes:
 *   1. Strict single-pass mode (explicit --pm-metrics): fails closed if any
 *      metric is unsupported or requires > 1 pass.
 *   2. Chip-adaptive preset mode (--pm-preset default|minimal|full): probes
 *      candidate metrics (with '|' fallback alternatives) against the live GPU
 *      and greedily packs them into 1..max_passes single-pass configs, rotating
 *      across consecutive synced launches when max_passes > 1 (zero NCU replay).
 */
#pragma once

#include <cuda.h>
#include <cupti.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__has_include)
#if __has_include(<cupti_pmsampling.h>) && __has_include(<cupti_profiler_host.h>) && __has_include(<cupti_profiler_target.h>)
#define AIKET_HAS_CUPTI_PM_SAMPLING 1
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>
#endif
#endif

#ifndef AIKET_HAS_CUPTI_PM_SAMPLING
#define AIKET_HAS_CUPTI_PM_SAMPLING 0
#endif

namespace aiket {

struct PmConfig {
    bool enabled = false;
    bool adaptive = false;
    uint64_t interval_ns = 1000;
    uint32_t max_samples = 65536;
    size_t max_passes = 1;
    size_t hardware_buffer_bytes = 0;  // 0 = auto (64 MiB <= 8 metrics, 128 MiB > 8 metrics)
    std::string preset = "default";
    std::string anchor_metric =
        "TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed|"
        "sm__cycles_active.avg.pct_of_peak_sustained_elapsed";
    std::vector<std::string> metrics;
};

struct PmClockAnchor {
    uint64_t globaltimer_ns = 0;
    uint64_t cupti_before_ns = 0;
    uint64_t cupti_after_ns = 0;
    bool valid = false;
};

inline std::vector<std::string> split_pm_delim(const char* text, char delim) {
    std::vector<std::string> out;
    if (!text) return out;
    std::string s(text);
    size_t start = 0;
    while (start <= s.size()) {
        size_t pos = s.find(delim, start);
        std::string item = (pos == std::string::npos) ? s.substr(start) : s.substr(start, pos - start);
        size_t lo = item.find_first_not_of(" \t\r\n");
        size_t hi = item.find_last_not_of(" \t\r\n");
        if (lo != std::string::npos) out.push_back(item.substr(lo, hi - lo + 1));
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return out;
}

inline std::vector<std::string> split_pm_metrics(const char* text) {
    return split_pm_delim(text, ',');
}

inline std::string pm_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        else if (c == '\n') { out += "\\n"; continue; }
        else if (c == '\r') { out += "\\r"; continue; }
        else if (c == '\t') { out += "\\t"; continue; }
        out.push_back(c);
    }
    return out;
}

#if AIKET_HAS_CUPTI_PM_SAMPLING

class PmSampler {
    struct MetricMeta {
        std::string name;
        std::string hw_unit;
        std::string dim_unit;
        std::string description;
        std::string collection_scope;
    };

    struct PassPlan {
        std::vector<std::string> metrics;
        std::vector<MetricMeta> metric_meta;
        std::vector<uint8_t> config_image;
        std::vector<uint8_t> counter_data;
        CUpti_Profiler_Host_Object* host_obj = nullptr;
    };

    struct SampleRow {
        uint64_t start_ns = 0;
        uint64_t end_ns = 0;
        std::vector<double> values;
    };

    struct CapturedPass {
        size_t pass_index = 0;
        uint64_t launch_generation = 0;
        bool truncated = false;
        bool valid = false;
        PmClockAnchor start_anchor{};
        PmClockAnchor end_anchor{};
        std::vector<SampleRow> samples;
    };

    bool initialized_ = false;
    bool running_ = false;
    bool needs_reset_ = false;
    bool failed_ = false;
    uint32_t cupti_api_version_ = 0;
    int device_ordinal_ = -1;
    std::string chip_name_;
    std::string device_uuid_;
    PmConfig cfg_;
    std::vector<uint8_t> availability_;
    std::vector<PassPlan> passes_;
    std::vector<CapturedPass> captured_;
    std::vector<std::string> skipped_metrics_;
    size_t active_pass_ = 0;
    size_t pending_pass_ = 0;
    CUpti_PmSampling_Object* pm_obj_ = nullptr;
    CUmodule timer_mod_ = nullptr;
    CUfunction timer_fn_ = nullptr;
    CUdeviceptr timer_buf_ = 0;
    PmClockAnchor init_anchor_{};

    static bool log_cupti(CUptiResult st, const char* op) {
        if (st == CUPTI_SUCCESS) return true;
        const char* msg = nullptr;
        cuptiGetResultString(st, &msg);
        std::fprintf(stderr, "[aiket_pm] %s failed (%d): %s\n", op, int(st), msg ? msg : "unknown");
        return false;
    }

    static bool log_cuda(CUresult st, const char* op) {
        if (st == CUDA_SUCCESS) return true;
        const char* msg = nullptr;
        cuGetErrorString(st, &msg);
        std::fprintf(stderr, "[aiket_pm] %s failed (%d): %s\n", op, int(st), msg ? msg : "unknown");
        return false;
    }

    static std::vector<const char*> metric_ptrs(const std::vector<std::string>& names) {
        std::vector<const char*> ptrs;
        ptrs.reserve(names.size());
        for (const auto& name : names) ptrs.push_back(name.c_str());
        return ptrs;
    }

    bool build_pass_image(const std::vector<std::string>& metrics,
                          CUpti_Profiler_Host_Object** out_host,
                          std::vector<uint8_t>* out_config,
                          size_t* out_passes,
                          bool verbose) const {
        CUpti_Profiler_Host_Initialize_Params host_init{CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
        host_init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
        host_init.pChipName = chip_name_.c_str();
        host_init.pCounterAvailabilityImage = availability_.data();
        CUptiResult st = cuptiProfilerHostInitialize(&host_init);
        if (st != CUPTI_SUCCESS) {
            if (verbose) log_cupti(st, "cuptiProfilerHostInitialize");
            return false;
        }
        CUpti_Profiler_Host_Object* host = host_init.pHostObject;
        auto cleanup = [&]() {
            CUpti_Profiler_Host_Deinitialize_Params de{CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
            de.pHostObject = host;
            (void)cuptiProfilerHostDeinitialize(&de);
        };

        auto ptrs = metric_ptrs(metrics);
        CUpti_Profiler_Host_ConfigAddMetrics_Params add{CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
        add.pHostObject = host;
        add.ppMetricNames = ptrs.data();
        add.numMetrics = ptrs.size();
        st = cuptiProfilerHostConfigAddMetrics(&add);
        if (st != CUPTI_SUCCESS) {
            if (verbose) log_cupti(st, "cuptiProfilerHostConfigAddMetrics");
            cleanup();
            return false;
        }

        CUpti_Profiler_Host_GetConfigImageSize_Params sz{CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
        sz.pHostObject = host;
        st = cuptiProfilerHostGetConfigImageSize(&sz);
        if (st != CUPTI_SUCCESS) {
            if (verbose) log_cupti(st, "cuptiProfilerHostGetConfigImageSize");
            cleanup();
            return false;
        }

        std::vector<uint8_t> image(sz.configImageSize);
        CUpti_Profiler_Host_GetConfigImage_Params img{CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
        img.pHostObject = host;
        img.pConfigImage = image.data();
        img.configImageSize = image.size();
        st = cuptiProfilerHostGetConfigImage(&img);
        if (st != CUPTI_SUCCESS) {
            if (verbose) log_cupti(st, "cuptiProfilerHostGetConfigImage");
            cleanup();
            return false;
        }

        CUpti_Profiler_Host_GetNumOfPasses_Params passes{CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
        passes.pConfigImage = image.data();
        passes.configImageSize = image.size();
        st = cuptiProfilerHostGetNumOfPasses(&passes);
        if (st != CUPTI_SUCCESS) {
            if (verbose) log_cupti(st, "cuptiProfilerHostGetNumOfPasses");
            cleanup();
            return false;
        }
        if (out_passes) *out_passes = passes.numOfPasses;
        if (passes.numOfPasses != 1) {
            if (verbose) {
                std::fprintf(stderr, "[aiket_pm] PM sampling requires a single-pass metric set (got %zu passes)\n",
                             passes.numOfPasses);
            }
            cleanup();
            return false;
        }

        if (out_config) *out_config = std::move(image);
        if (out_host) *out_host = host;
        else cleanup();
        return true;
    }

    std::string resolve_candidate(const std::string& spec) const {
        auto alts = split_pm_delim(spec.c_str(), '|');
        for (const auto& alt : alts) {
            size_t passes = 0;
            if (build_pass_image({alt}, nullptr, nullptr, &passes, false) && passes == 1) {
                return alt;
            }
        }
        return "";
    }

    static std::vector<MetricMeta> query_metric_meta(CUpti_Profiler_Host_Object* host,
                                                     const std::vector<std::string>& metrics) {
        std::vector<MetricMeta> out;
        out.reserve(metrics.size());
        for (const auto& name : metrics) {
            CUpti_Profiler_Host_GetMetricProperties_Params prop{
                CUpti_Profiler_Host_GetMetricProperties_Params_STRUCT_SIZE};
            prop.pHostObject = host;
            prop.pMetricName = name.c_str();
            MetricMeta meta{name, "", "", "", "unknown"};
            if (cuptiProfilerHostGetMetricProperties(&prop) == CUPTI_SUCCESS) {
                if (prop.pHwUnit) meta.hw_unit = prop.pHwUnit;
                if (prop.pDimUnit) meta.dim_unit = prop.pDimUnit;
                if (prop.pDescription) meta.description = prop.pDescription;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13010
                meta.collection_scope =
                    prop.metricCollectionScope == CUPTI_METRIC_COLLECTION_SCOPE_DEVICE ? "device"
                    : prop.metricCollectionScope == CUPTI_METRIC_COLLECTION_SCOPE_CONTEXT ? "context"
                    : "unknown";
#endif
            }
            out.push_back(std::move(meta));
        }
        return out;
    }

    PmClockAnchor measure_anchor() const {
        PmClockAnchor best{};
        if (!timer_fn_ || !timer_buf_) return best;
        uint64_t best_width = UINT64_MAX;
        for (unsigned trial = 0; trial < 8; ++trial) {
            uint64_t before = 0, after = 0, tick = 0;
            void* args[] = {const_cast<CUdeviceptr*>(&timer_buf_)};
            if (cuptiGetTimestamp(&before) != CUPTI_SUCCESS) return best;
            if (cuLaunchKernel(timer_fn_, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr) != CUDA_SUCCESS) return best;
            if (cuCtxSynchronize() != CUDA_SUCCESS) return best;
            if (cuptiGetTimestamp(&after) != CUPTI_SUCCESS) return best;
            if (cuMemcpyDtoH(&tick, timer_buf_, sizeof(tick)) != CUDA_SUCCESS) return best;
            if (after < before) continue;
            if (after - before < best_width) {
                best_width = after - before;
                best.globaltimer_ns = tick;
                best.cupti_before_ns = before;
                best.cupti_after_ns = after;
                best.valid = true;
            }
        }
        return best;
    }

    bool reset_counter_image(size_t pass_idx) {
        auto& plan = passes_[pass_idx];
        CUpti_PmSampling_CounterDataImage_Initialize_Params init_img{
            CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
        init_img.pPmSamplingObject = pm_obj_;
        init_img.pCounterData = plan.counter_data.data();
        init_img.counterDataSize = plan.counter_data.size();
        return log_cupti(cuptiPmSamplingCounterDataImageInitialize(&init_img),
                         "cuptiPmSamplingCounterDataImageInitialize");
    }

    bool configure_pass(size_t pass_idx, bool reenable = false) {
        auto& plan = passes_[pass_idx];
        if (reenable && pm_obj_) {
            CUpti_PmSampling_Disable_Params dis{CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
            dis.pPmSamplingObject = pm_obj_;
            CUptiResult dis_st = cuptiPmSamplingDisable(&dis);
            pm_obj_ = nullptr;
            if (!log_cupti(dis_st, "cuptiPmSamplingDisable(reconfig)")) {
                shutdown();
                failed_ = true;
                return false;
            }
            CUpti_PmSampling_Enable_Params en{CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
            en.deviceIndex = static_cast<size_t>(device_ordinal_);
            if (!log_cupti(cuptiPmSamplingEnable(&en), "cuptiPmSamplingEnable(reconfig)")) {
                shutdown();
                failed_ = true;
                return false;
            }
            pm_obj_ = en.pPmSamplingObject;
        }
        if (!pm_obj_) {
            shutdown();
            failed_ = true;
            return false;
        }
        const size_t hw_bytes = cfg_.hardware_buffer_bytes > 0
            ? cfg_.hardware_buffer_bytes
            : (plan.metrics.size() > 8 ? (128ULL << 20) : (64ULL << 20));
        CUpti_PmSampling_SetConfig_Params sc{CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
        sc.pPmSamplingObject = pm_obj_;
        sc.pConfig = plan.config_image.data();
        sc.configSize = plan.config_image.size();
        sc.hardwareBufferSize = hw_bytes;
        sc.samplingInterval = cfg_.interval_ns;
        sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
        if (!log_cupti(cuptiPmSamplingSetConfig(&sc), "cuptiPmSamplingSetConfig")) {
            shutdown();
            failed_ = true;
            return false;
        }
        if (plan.counter_data.empty()) {
            auto ptrs = metric_ptrs(plan.metrics);
            CUpti_PmSampling_GetCounterDataSize_Params cds{CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
            cds.pPmSamplingObject = pm_obj_;
            cds.pMetricNames = ptrs.data();
            cds.numMetrics = ptrs.size();
            cds.maxSamples = cfg_.max_samples;
            if (!log_cupti(cuptiPmSamplingGetCounterDataSize(&cds), "cuptiPmSamplingGetCounterDataSize")) {
                shutdown();
                failed_ = true;
                return false;
            }
            plan.counter_data.resize(cds.counterDataSize);
        }
        active_pass_ = pass_idx;
        if (!reset_counter_image(pass_idx)) {
            shutdown();
            failed_ = true;
            return false;
        }
        return true;
    }

    static void write_metrics_json(std::ostringstream& ss, const std::vector<MetricMeta>& meta,
                                   const char* indent) {
        ss << "{\n";
        for (size_t i = 0; i < meta.size(); ++i) {
            const auto& m = meta[i];
            ss << indent << "  \"" << pm_json_escape(m.name) << "\": {"
               << "\"hw_unit\": \"" << pm_json_escape(m.hw_unit) << "\", "
               << "\"dim_unit\": \"" << pm_json_escape(m.dim_unit) << "\", "
               << "\"collection_scope\": \"" << pm_json_escape(m.collection_scope) << "\"}"
               << (i + 1 < meta.size() ? ",\n" : "\n");
        }
        ss << indent << "}";
    }

    static void write_anchors_json(std::ostringstream& ss, const PmClockAnchor& a0, const PmClockAnchor& a1) {
        ss << "[";
        bool first = true;
        for (const auto& a : {a0, a1}) {
            if (!a.valid) continue;
            if (!first) ss << ", ";
            first = false;
            ss << "{\"globaltimer_ns\": " << a.globaltimer_ns
               << ", \"cupti_before_ns\": " << a.cupti_before_ns
               << ", \"cupti_after_ns\": " << a.cupti_after_ns << "}";
        }
        ss << "]";
    }

    static void write_samples_json(std::ostringstream& ss, const std::vector<std::string>& metric_names,
                                   const std::vector<SampleRow>& samples, const char* indent) {
        ss << "[\n";
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& row = samples[i];
            ss << indent << "  {\"start_ns\": " << row.start_ns
               << ", \"end_ns\": " << row.end_ns << ", \"values\": {";
            for (size_t j = 0; j < metric_names.size() && j < row.values.size(); ++j) {
                if (j) ss << ", ";
                ss << "\"" << pm_json_escape(metric_names[j]) << "\": ";
                if (std::isfinite(row.values[j])) ss << row.values[j];
                else ss << "null";
            }
            ss << "}}" << (i + 1 < samples.size() ? ",\n" : "\n");
        }
        ss << indent << "]";
    }

public:
    PmSampler() = default;
    ~PmSampler() = default;
    PmSampler(const PmSampler&) = delete;
    PmSampler& operator=(const PmSampler&) = delete;

    bool init(int device_ordinal, const std::string& device_uuid, const PmConfig& cfg) {
        if (initialized_) return true;
        if (failed_ || !cfg.enabled || cfg.metrics.empty()) return false;
        cfg_ = cfg;
        device_ordinal_ = device_ordinal;
        device_uuid_ = device_uuid;

        if (!log_cupti(cuptiGetVersion(&cupti_api_version_), "cuptiGetVersion")) {
            failed_ = true;
            return false;
        }
        if (cupti_api_version_ < CUPTI_API_VERSION) {
            std::fprintf(stderr,
                         "[aiket_pm] loaded CUPTI API %u is older than build API %u; "
                         "preload toolkit libcupti.so before CUDA\n",
                         cupti_api_version_, unsigned(CUPTI_API_VERSION));
            failed_ = true;
            return false;
        }

        CUpti_Profiler_Initialize_Params prof_init{CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
        if (!log_cupti(cuptiProfilerInitialize(&prof_init), "cuptiProfilerInitialize")) {
            failed_ = true;
            return false;
        }

        CUpti_Device_GetChipName_Params chip{CUpti_Device_GetChipName_Params_STRUCT_SIZE};
        chip.deviceIndex = static_cast<size_t>(device_ordinal);
        if (!log_cupti(cuptiDeviceGetChipName(&chip), "cuptiDeviceGetChipName")) {
            failed_ = true;
            return false;
        }
        chip_name_ = chip.pChipName ? chip.pChipName : "unknown";

        CUpti_PmSampling_GetCounterAvailability_Params av{CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
        av.deviceIndex = static_cast<size_t>(device_ordinal);
        if (!log_cupti(cuptiPmSamplingGetCounterAvailability(&av), "cuptiPmSamplingGetCounterAvailability(size)")) {
            failed_ = true;
            return false;
        }
        availability_.resize(av.counterAvailabilityImageSize);
        av.pCounterAvailabilityImage = availability_.data();
        if (!log_cupti(cuptiPmSamplingGetCounterAvailability(&av), "cuptiPmSamplingGetCounterAvailability")) {
            failed_ = true;
            return false;
        }

        std::vector<std::vector<std::string>> bins;
        skipped_metrics_.clear();
        if (!cfg_.adaptive) {
            bins.push_back(cfg_.metrics);
        } else {
            const size_t max_passes = std::max<size_t>(1, cfg_.max_passes);
            std::unordered_set<std::string> seen;
            std::vector<std::string> resolved;
            for (const auto& spec : cfg_.metrics) {
                std::string picked = resolve_candidate(spec);
                if (picked.empty()) {
                    auto alts = split_pm_delim(spec.c_str(), '|');
                    if (!alts.empty()) skipped_metrics_.push_back(alts[0]);
                    continue;
                }
                if (seen.insert(picked).second) resolved.push_back(std::move(picked));
            }
            const std::string anchor = max_passes > 1 ? resolve_candidate(cfg_.anchor_metric) : "";
            for (const auto& metric : resolved) {
                bool placed = false;
                for (auto& bin : bins) {
                    auto trial = bin;
                    trial.push_back(metric);
                    if (build_pass_image(trial, nullptr, nullptr, nullptr, false)) {
                        bin.push_back(metric);
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    if (bins.size() < max_passes) {
                        std::vector<std::string> next_bin;
                        if (!bins.empty() && !anchor.empty() && anchor != metric &&
                            build_pass_image({anchor, metric}, nullptr, nullptr, nullptr, false)) {
                            next_bin.push_back(anchor);
                        }
                        next_bin.push_back(metric);
                        bins.push_back(std::move(next_bin));
                    } else {
                        skipped_metrics_.push_back(metric);
                    }
                }
            }
            if (bins.empty()) {
                std::fprintf(stderr, "[aiket_pm] no supported single-pass PM metrics found on chip %s\n",
                             chip_name_.c_str());
                failed_ = true;
                return false;
            }
        }

        passes_.clear();
        passes_.reserve(bins.size());
        for (auto& bin : bins) {
            PassPlan plan;
            plan.metrics = std::move(bin);
            if (!build_pass_image(plan.metrics, &plan.host_obj, &plan.config_image, nullptr, !cfg_.adaptive)) {
                shutdown();
                failed_ = true;
                return false;
            }
            plan.metric_meta = query_metric_meta(plan.host_obj, plan.metrics);
            passes_.push_back(std::move(plan));
        }
        captured_.assign(passes_.size(), CapturedPass{});
        for (size_t i = 0; i < captured_.size(); ++i) captured_[i].pass_index = i;

        // Load the tiny %globaltimer anchor kernel and capture the initial clock
        // anchor BEFORE enabling CUPTI PM Sampling so no CUDA module load, kernel
        // launch, or context sync occurs between PmSamplingSetConfig and Start.
        static constexpr char kClockPtx[] = R"(.version 6.0
.target sm_50
.address_size 64
.visible .entry aiket_read_globaltimer(.param .u64 output) {
    .reg .u64 address, timestamp;
    ld.param.u64 address, [output];
    mov.u64 timestamp, %globaltimer;
    st.global.u64 [address], timestamp;
    ret;
})";
        if (!log_cuda(cuModuleLoadData(&timer_mod_, kClockPtx), "cuModuleLoadData(timer)") ||
            !log_cuda(cuModuleGetFunction(&timer_fn_, timer_mod_, "aiket_read_globaltimer"),
                      "cuModuleGetFunction(timer)") ||
            !log_cuda(cuMemAlloc(&timer_buf_, sizeof(uint64_t)), "cuMemAlloc(timer)")) {
            shutdown();
            failed_ = true;
            return false;
        }
        init_anchor_ = measure_anchor();

        CUpti_PmSampling_Enable_Params en{CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
        en.deviceIndex = static_cast<size_t>(device_ordinal);
        if (!log_cupti(cuptiPmSamplingEnable(&en), "cuptiPmSamplingEnable")) {
            shutdown();
            failed_ = true;
            return false;
        }
        pm_obj_ = en.pPmSamplingObject;

        if (!configure_pass(0, false)) {
            shutdown();
            failed_ = true;
            return false;
        }
        pending_pass_ = 0;
        needs_reset_ = false;
        initialized_ = true;
        return true;
    }

    bool start() {
        if (!initialized_) return false;
        // Keep one continuous sampling session across back-to-back async launches until
        // flush_context_locked() stops and drains on a synchronized GPU. Stopping/restarting
        // mid-flight while an earlier kernel is still running can leave CUPTI returning 999.
        if (running_) return true;
        if (pending_pass_ != active_pass_) {
            if (!configure_pass(pending_pass_, true)) return false;
            needs_reset_ = false;
        } else if (needs_reset_) {
            if (!reset_counter_image(active_pass_)) return false;
            needs_reset_ = false;
        }
        CUpti_PmSampling_Start_Params st{CUpti_PmSampling_Start_Params_STRUCT_SIZE};
        st.pPmSamplingObject = pm_obj_;
        if (!log_cupti(cuptiPmSamplingStart(&st), "cuptiPmSamplingStart")) return false;
        running_ = true;
        needs_reset_ = true;
        return true;
    }

    bool stop_and_serialize(std::string& out_json, uint64_t launch_generation = 0) {
        if (!initialized_ || !running_) return false;
        CUpti_PmSampling_Stop_Params stop_p{CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
        stop_p.pPmSamplingObject = pm_obj_;
        const bool stopped = log_cupti(cuptiPmSamplingStop(&stop_p), "cuptiPmSamplingStop");
        running_ = false;
        needs_reset_ = true;
        if (!stopped) return false;

        auto& plan = passes_[active_pass_];
        bool truncated = false;
        for (int chunk = 0; chunk < 16; ++chunk) {
            CUpti_PmSampling_DecodeData_Params dec{CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
            dec.pPmSamplingObject = pm_obj_;
            dec.pCounterDataImage = plan.counter_data.data();
            dec.counterDataImageSize = plan.counter_data.size();
            CUptiResult dec_st = cuptiPmSamplingDecodeData(&dec);
            if (dec_st == CUPTI_ERROR_OUT_OF_MEMORY) {
                std::fprintf(stderr, "[aiket_pm] hardware PM buffer overflow; increase --pm-interval-ns or AIKET_PM_HW_MB\n");
                // Re-enable and re-apply config to clear CUPTI's overflow latch; on failure, configure_pass shuts down cleanly.
                if (configure_pass(active_pass_, true)) {
                    needs_reset_ = false;
                }
                return false;
            }
            if (!log_cupti(dec_st, "cuptiPmSamplingDecodeData")) return false;
            if (dec.overflow) truncated = true;
            if (dec.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL) break;
            truncated = true;
            if (chunk + 1 < 16 && !reset_counter_image(active_pass_)) return false;
        }

        const PmClockAnchor end_anchor = measure_anchor();

        CUpti_PmSampling_GetCounterDataInfo_Params info{CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
        info.pCounterDataImage = plan.counter_data.data();
        info.counterDataImageSize = plan.counter_data.size();
        if (!log_cupti(cuptiPmSamplingGetCounterDataInfo(&info), "cuptiPmSamplingGetCounterDataInfo")) return false;

        auto ptrs = metric_ptrs(plan.metrics);
        CapturedPass cap;
        cap.pass_index = active_pass_;
        cap.launch_generation = launch_generation;
        cap.truncated = truncated;
        cap.valid = true;
        cap.start_anchor = init_anchor_;
        cap.end_anchor = end_anchor;
        cap.samples.reserve(info.numCompletedSamples);

        std::vector<double> values(ptrs.size(), 0.0);
        for (size_t i = 0; i < info.numCompletedSamples; ++i) {
            CUpti_PmSampling_CounterData_GetSampleInfo_Params win{
                CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
            win.pPmSamplingObject = pm_obj_;
            win.pCounterDataImage = plan.counter_data.data();
            win.counterDataImageSize = plan.counter_data.size();
            win.sampleIndex = i;
            if (!log_cupti(cuptiPmSamplingCounterDataGetSampleInfo(&win),
                           "cuptiPmSamplingCounterDataGetSampleInfo")) {
                return false;
            }
            CUpti_Profiler_Host_EvaluateToGpuValues_Params ev{
                CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
            ev.pHostObject = plan.host_obj;
            ev.pCounterDataImage = plan.counter_data.data();
            ev.counterDataImageSize = plan.counter_data.size();
            ev.ppMetricNames = ptrs.data();
            ev.numMetrics = ptrs.size();
            ev.rangeIndex = i;
            ev.pMetricValues = values.data();
            if (!log_cupti(cuptiProfilerHostEvaluateToGpuValues(&ev),
                           "cuptiProfilerHostEvaluateToGpuValues")) {
                return false;
            }
            cap.samples.push_back(SampleRow{win.startTimestamp, win.endTimestamp, values});
        }
        // Always publish the current launch's capture for active_pass_ rather than retaining a stale launch.
        captured_[active_pass_] = std::move(cap);
        if (end_anchor.valid) init_anchor_ = end_anchor;

        size_t passes_collected = 0;
        for (const auto& c : captured_) {
            if (c.valid && !c.samples.empty()) ++passes_collected;
        }
        const auto& current = captured_[active_pass_];

        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4);
        ss << "{\n"
           << "  \"version\": 1,\n"
           << "  \"cupti_api_version\": " << cupti_api_version_ << ",\n"
           << "  \"preset\": \"" << pm_json_escape(cfg_.preset) << "\",\n"
           << "  \"passes\": 1,\n"
           << "  \"passes_requested\": " << passes_.size() << ",\n"
           << "  \"passes_collected\": " << passes_collected << ",\n"
           << "  \"active_pass_index\": " << active_pass_ << ",\n"
           << "  \"replay\": \"" << (passes_collected > 1 ? "multi_launch" : "none") << "\",\n"
           << "  \"chip\": \"" << pm_json_escape(chip_name_) << "\",\n"
           << "  \"device\": " << device_ordinal_ << ",\n"
           << "  \"device_uuid\": \"" << pm_json_escape(device_uuid_) << "\",\n"
           << "  \"requested_interval_ns\": " << cfg_.interval_ns << ",\n"
           << "  \"truncated\": " << (current.truncated ? "true" : "false") << ",\n";
        if (!skipped_metrics_.empty()) {
            ss << "  \"skipped_metrics\": [";
            for (size_t i = 0; i < skipped_metrics_.size(); ++i) {
                if (i) ss << ", ";
                ss << "\"" << pm_json_escape(skipped_metrics_[i]) << "\"";
            }
            ss << "],\n";
        }
        ss << "  \"metrics\": ";
        write_metrics_json(ss, plan.metric_meta, "  ");
        ss << ",\n  \"clock_anchors\": ";
        write_anchors_json(ss, current.start_anchor, current.end_anchor);
        ss << ",\n  \"samples\": ";
        write_samples_json(ss, plan.metrics, current.samples, "  ");
        if (passes_.size() > 1) {
            ss << ",\n  \"pass_captures\": [\n";
            bool first_pass = true;
            for (size_t idx = 0; idx < captured_.size(); ++idx) {
                const auto& c = captured_[idx];
                if (!c.valid) continue;
                if (!first_pass) ss << ",\n";
                first_pass = false;
                ss << "    {\n"
                   << "      \"pass_index\": " << c.pass_index << ",\n"
                   << "      \"launch_generation\": " << c.launch_generation << ",\n"
                   << "      \"truncated\": " << (c.truncated ? "true" : "false") << ",\n"
                   << "      \"metrics\": ";
                write_metrics_json(ss, passes_[idx].metric_meta, "      ");
                ss << ",\n      \"clock_anchors\": ";
                write_anchors_json(ss, c.start_anchor, c.end_anchor);
                ss << ",\n      \"samples\": ";
                write_samples_json(ss, passes_[idx].metrics, c.samples, "      ");
                ss << "\n    }";
            }
            ss << "\n  ]";
        }
        ss << "\n}\n";
        out_json = ss.str();

        if (passes_.size() > 1) {
            pending_pass_ = (active_pass_ + 1) % passes_.size();
        }
        return true;
    }

    void shutdown() {
        if (running_ && pm_obj_) {
            CUpti_PmSampling_Stop_Params stop_p{CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
            stop_p.pPmSamplingObject = pm_obj_;
            (void)cuptiPmSamplingStop(&stop_p);
            running_ = false;
        }
        if (pm_obj_) {
            CUpti_PmSampling_Disable_Params dis{CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
            dis.pPmSamplingObject = pm_obj_;
            (void)cuptiPmSamplingDisable(&dis);
            pm_obj_ = nullptr;
        }
        for (auto& plan : passes_) {
            if (plan.host_obj) {
                CUpti_Profiler_Host_Deinitialize_Params de{CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
                de.pHostObject = plan.host_obj;
                (void)cuptiProfilerHostDeinitialize(&de);
                plan.host_obj = nullptr;
            }
        }
        passes_.clear();
        captured_.clear();
        if (timer_buf_) {
            (void)cuMemFree(timer_buf_);
            timer_buf_ = 0;
        }
        if (timer_mod_) {
            (void)cuModuleUnload(timer_mod_);
            timer_mod_ = nullptr;
            timer_fn_ = nullptr;
        }
        initialized_ = false;
    }
};

#else  // !AIKET_HAS_CUPTI_PM_SAMPLING

class PmSampler {
    bool warned_ = false;

public:
    bool init(int, const std::string&, const PmConfig& cfg) {
        if (cfg.enabled && !warned_) {
            warned_ = true;
            std::fprintf(stderr,
                         "[aiket_pm] CUPTI PM Sampling headers (cupti_pmsampling.h) unavailable in this CUDA toolkit\n");
        }
        return false;
    }
    bool start() { return false; }
    bool stop_and_serialize(std::string&, uint64_t = 0) { return false; }
    void shutdown() {}
};

#endif  // AIKET_HAS_CUPTI_PM_SAMPLING

}  // namespace aiket
