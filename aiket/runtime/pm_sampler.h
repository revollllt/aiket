/*
 * Optional in-process CUPTI PM Sampling collector for AIKET.
 *
 * Uses CUDA 12.6+/13.x cuptiPmSampling + cuptiProfilerHost APIs (linked via
 * libcupti.so with zero external profiler or nsys dependency) to record
 * single-pass hardware utilization curves (e.g. 1 MHz / 1000 ns) around the
 * exact instrumented kernel launch, bracketed by inline PTX %globaltimer <->
 * cuptiGetTimestamp anchors for deterministic timeline alignment.
 */
#pragma once

#include <cuda.h>
#include <cupti.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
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
    uint64_t interval_ns = 1000;
    uint32_t max_samples = 65536;
    size_t hardware_buffer_bytes = 64ULL << 20;
    std::vector<std::string> metrics;
};

struct PmClockAnchor {
    uint64_t globaltimer_ns = 0;
    uint64_t cupti_before_ns = 0;
    uint64_t cupti_after_ns = 0;
    bool valid = false;
};

inline std::vector<std::string> split_pm_metrics(const char* text) {
    std::vector<std::string> out;
    if (!text) return out;
    std::string s(text);
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string item = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        size_t lo = item.find_first_not_of(" \t\r\n");
        size_t hi = item.find_last_not_of(" \t\r\n");
        if (lo != std::string::npos) out.push_back(item.substr(lo, hi - lo + 1));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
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

    bool initialized_ = false;
    bool running_ = false;
    bool needs_reset_ = false;
    bool failed_ = false;
    uint32_t cupti_api_version_ = 0;
    int device_ordinal_ = -1;
    std::string chip_name_;
    std::string device_uuid_;
    PmConfig cfg_;
    std::vector<MetricMeta> metric_meta_;
    std::vector<const char*> metric_ptrs_;
    std::vector<uint8_t> availability_;
    std::vector<uint8_t> config_image_;
    std::vector<uint8_t> counter_data_;
    CUpti_Profiler_Host_Object* host_obj_ = nullptr;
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

    bool reset_counter_image() {
        CUpti_PmSampling_CounterDataImage_Initialize_Params init_img{
            CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
        init_img.pPmSamplingObject = pm_obj_;
        init_img.pCounterData = counter_data_.data();
        init_img.counterDataSize = counter_data_.size();
        return log_cupti(cuptiPmSamplingCounterDataImageInitialize(&init_img),
                         "cuptiPmSamplingCounterDataImageInitialize");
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

        CUpti_Profiler_Host_Initialize_Params host_init{CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
        host_init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
        host_init.pChipName = chip_name_.c_str();
        host_init.pCounterAvailabilityImage = availability_.data();
        if (!log_cupti(cuptiProfilerHostInitialize(&host_init), "cuptiProfilerHostInitialize")) {
            failed_ = true;
            return false;
        }
        host_obj_ = host_init.pHostObject;

        metric_ptrs_.clear();
        for (const auto& m : cfg_.metrics) metric_ptrs_.push_back(m.c_str());

        CUpti_Profiler_Host_ConfigAddMetrics_Params add{CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
        add.pHostObject = host_obj_;
        add.ppMetricNames = metric_ptrs_.data();
        add.numMetrics = metric_ptrs_.size();
        if (!log_cupti(cuptiProfilerHostConfigAddMetrics(&add), "cuptiProfilerHostConfigAddMetrics")) {
            shutdown();
            failed_ = true;
            return false;
        }

        CUpti_Profiler_Host_GetConfigImageSize_Params sz{CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
        sz.pHostObject = host_obj_;
        if (!log_cupti(cuptiProfilerHostGetConfigImageSize(&sz), "cuptiProfilerHostGetConfigImageSize")) {
            shutdown();
            failed_ = true;
            return false;
        }
        config_image_.resize(sz.configImageSize);
        CUpti_Profiler_Host_GetConfigImage_Params img{CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
        img.pHostObject = host_obj_;
        img.pConfigImage = config_image_.data();
        img.configImageSize = config_image_.size();
        if (!log_cupti(cuptiProfilerHostGetConfigImage(&img), "cuptiProfilerHostGetConfigImage")) {
            shutdown();
            failed_ = true;
            return false;
        }

        CUpti_Profiler_Host_GetNumOfPasses_Params passes{CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
        passes.pConfigImage = config_image_.data();
        passes.configImageSize = config_image_.size();
        if (!log_cupti(cuptiProfilerHostGetNumOfPasses(&passes), "cuptiProfilerHostGetNumOfPasses") ||
            passes.numOfPasses != 1) {
            std::fprintf(stderr, "[aiket_pm] PM sampling requires a single-pass metric set (got %zu passes)\n",
                         passes.numOfPasses);
            shutdown();
            failed_ = true;
            return false;
        }

        metric_meta_.clear();
        for (const char* name : metric_ptrs_) {
            CUpti_Profiler_Host_GetMetricProperties_Params prop{
                CUpti_Profiler_Host_GetMetricProperties_Params_STRUCT_SIZE};
            prop.pHostObject = host_obj_;
            prop.pMetricName = name;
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
            metric_meta_.push_back(std::move(meta));
        }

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

        CUpti_PmSampling_SetConfig_Params sc{CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
        sc.pPmSamplingObject = pm_obj_;
        sc.pConfig = config_image_.data();
        sc.configSize = config_image_.size();
        sc.hardwareBufferSize = cfg_.hardware_buffer_bytes;
        sc.samplingInterval = cfg_.interval_ns;
        sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
        if (!log_cupti(cuptiPmSamplingSetConfig(&sc), "cuptiPmSamplingSetConfig")) {
            shutdown();
            failed_ = true;
            return false;
        }

        CUpti_PmSampling_GetCounterDataSize_Params cds{CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
        cds.pPmSamplingObject = pm_obj_;
        cds.pMetricNames = metric_ptrs_.data();
        cds.numMetrics = metric_ptrs_.size();
        cds.maxSamples = cfg_.max_samples;
        if (!log_cupti(cuptiPmSamplingGetCounterDataSize(&cds), "cuptiPmSamplingGetCounterDataSize")) {
            shutdown();
            failed_ = true;
            return false;
        }
        counter_data_.resize(cds.counterDataSize);
        if (!reset_counter_image()) {
            shutdown();
            failed_ = true;
            return false;
        }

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
        if (needs_reset_) {
            if (!reset_counter_image()) return false;
            needs_reset_ = false;
        }
        CUpti_PmSampling_Start_Params st{CUpti_PmSampling_Start_Params_STRUCT_SIZE};
        st.pPmSamplingObject = pm_obj_;
        if (!log_cupti(cuptiPmSamplingStart(&st), "cuptiPmSamplingStart")) return false;
        running_ = true;
        needs_reset_ = true;
        return true;
    }

    bool stop_and_serialize(std::string& out_json) {
        if (!initialized_ || !running_) return false;
        CUpti_PmSampling_Stop_Params stop_p{CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
        stop_p.pPmSamplingObject = pm_obj_;
        const bool stopped = log_cupti(cuptiPmSamplingStop(&stop_p), "cuptiPmSamplingStop");
        running_ = false;
        needs_reset_ = true;
        if (!stopped) return false;

        // Fully drain the hardware PM buffer so subsequent Start() calls never see stale
        // unread records. If multiple chunks are needed, retain the latest chunk (matching
        // the most recent flushed launch).
        bool truncated = false;
        for (int chunk = 0; chunk < 16; ++chunk) {
            CUpti_PmSampling_DecodeData_Params dec{CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
            dec.pPmSamplingObject = pm_obj_;
            dec.pCounterDataImage = counter_data_.data();
            dec.counterDataImageSize = counter_data_.size();
            CUptiResult dec_st = cuptiPmSamplingDecodeData(&dec);
            if (dec_st == CUPTI_ERROR_OUT_OF_MEMORY) {
                std::fprintf(stderr, "[aiket_pm] hardware PM buffer overflow; increase --pm-interval-ns\n");
                return false;
            }
            if (!log_cupti(dec_st, "cuptiPmSamplingDecodeData")) return false;
            if (dec.overflow) truncated = true;
            if (dec.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL) break;
            truncated = true;
            if (chunk + 1 < 16 && !reset_counter_image()) return false;
        }

        const PmClockAnchor end_anchor = measure_anchor();

        CUpti_PmSampling_GetCounterDataInfo_Params info{CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
        info.pCounterDataImage = counter_data_.data();
        info.counterDataImageSize = counter_data_.size();
        if (!log_cupti(cuptiPmSamplingGetCounterDataInfo(&info), "cuptiPmSamplingGetCounterDataInfo")) return false;

        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4);
        ss << "{\n"
           << "  \"version\": 1,\n"
           << "  \"cupti_api_version\": " << cupti_api_version_ << ",\n"
           << "  \"passes\": 1,\n"
           << "  \"replay\": \"none\",\n"
           << "  \"chip\": \"" << pm_json_escape(chip_name_) << "\",\n"
           << "  \"device\": " << device_ordinal_ << ",\n"
           << "  \"device_uuid\": \"" << pm_json_escape(device_uuid_) << "\",\n"
           << "  \"requested_interval_ns\": " << cfg_.interval_ns << ",\n"
           << "  \"truncated\": " << (truncated ? "true" : "false") << ",\n"
           << "  \"metrics\": {\n";
        for (size_t i = 0; i < metric_meta_.size(); ++i) {
            const auto& m = metric_meta_[i];
            ss << "    \"" << pm_json_escape(m.name) << "\": {"
               << "\"hw_unit\": \"" << pm_json_escape(m.hw_unit) << "\", "
               << "\"dim_unit\": \"" << pm_json_escape(m.dim_unit) << "\", "
               << "\"collection_scope\": \"" << pm_json_escape(m.collection_scope) << "\"}"
               << (i + 1 < metric_meta_.size() ? ",\n" : "\n");
        }
        ss << "  },\n  \"clock_anchors\": [";
        bool first_anchor = true;
        for (const auto& a : {init_anchor_, end_anchor}) {
            if (!a.valid) continue;
            if (!first_anchor) ss << ", ";
            first_anchor = false;
            ss << "{\"globaltimer_ns\": " << a.globaltimer_ns
               << ", \"cupti_before_ns\": " << a.cupti_before_ns
               << ", \"cupti_after_ns\": " << a.cupti_after_ns << "}";
        }
        ss << "],\n  \"samples\": [\n";

        std::vector<double> values(metric_ptrs_.size(), 0.0);
        for (size_t i = 0; i < info.numCompletedSamples; ++i) {
            CUpti_PmSampling_CounterData_GetSampleInfo_Params win{
                CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
            win.pPmSamplingObject = pm_obj_;
            win.pCounterDataImage = counter_data_.data();
            win.counterDataImageSize = counter_data_.size();
            win.sampleIndex = i;
            if (!log_cupti(cuptiPmSamplingCounterDataGetSampleInfo(&win),
                           "cuptiPmSamplingCounterDataGetSampleInfo")) {
                return false;
            }
            CUpti_Profiler_Host_EvaluateToGpuValues_Params ev{
                CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
            ev.pHostObject = host_obj_;
            ev.pCounterDataImage = counter_data_.data();
            ev.counterDataImageSize = counter_data_.size();
            ev.ppMetricNames = metric_ptrs_.data();
            ev.numMetrics = metric_ptrs_.size();
            ev.rangeIndex = i;
            ev.pMetricValues = values.data();
            if (!log_cupti(cuptiProfilerHostEvaluateToGpuValues(&ev),
                           "cuptiProfilerHostEvaluateToGpuValues")) {
                return false;
            }
            ss << "    {\"start_ns\": " << win.startTimestamp
               << ", \"end_ns\": " << win.endTimestamp << ", \"values\": {";
            for (size_t j = 0; j < metric_ptrs_.size(); ++j) {
                if (j) ss << ", ";
                ss << "\"" << pm_json_escape(cfg_.metrics[j]) << "\": ";
                if (std::isfinite(values[j])) ss << values[j];
                else ss << "null";
            }
            ss << "}}" << (i + 1 < info.numCompletedSamples ? ",\n" : "\n");
        }
        ss << "  ]\n}\n";
        out_json = ss.str();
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
        if (host_obj_) {
            CUpti_Profiler_Host_Deinitialize_Params de{CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
            de.pHostObject = host_obj_;
            (void)cuptiProfilerHostDeinitialize(&de);
            host_obj_ = nullptr;
        }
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
    bool stop_and_serialize(std::string&) { return false; }
    void shutdown() {}
};

#endif  // AIKET_HAS_CUPTI_PM_SAMPLING

}  // namespace aiket
