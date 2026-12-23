/*
 * Optional in-process CUPTI PC Sampling collector for AIKET.
 *
 * Runs a single uninstrumented pass over the target kernel using CUPTI's
 * native cuptiPCSampling* start/stop API (no SASS modification, no multi-pass
 * NCU replay) to record per-PC stall histograms (`pcsamp.json`) that guide
 * AIKET's automatic probe placement and enrich `show --agent` with hardware
 * stall reasons.
 */
#pragma once

#include <cuda.h>
#include <cupti.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__has_include)
#if __has_include(<cupti_pcsampling.h>) && __has_include(<cupti_profiler_target.h>)
#define AIKET_HAS_CUPTI_PC_SAMPLING 1
#include <cupti_pcsampling.h>
#include <cupti_profiler_target.h>
#endif
#endif

#ifndef AIKET_HAS_CUPTI_PC_SAMPLING
#define AIKET_HAS_CUPTI_PC_SAMPLING 0
#endif

namespace aiket {

struct PcSampConfig {
    bool enabled = false;
    uint32_t period_log2 = 7;  // 2^7 = 128 cycles (avoids HW buffer drops on 132-SM H100)
    uint32_t max_launches = 4;
    size_t scratch_buffer_bytes = 32ULL << 20;
    size_t hardware_buffer_bytes = 64ULL << 20;
    bool continuous_mode = false;
};

inline std::string pcsamp_json_escape(const std::string& s) {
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

inline bool is_issued_non_stall_reason(const std::string& reason) {
    if (reason == "selected" || reason == "not_stalled") return true;
    const std::string suffix = "_selected";
    if (reason.size() >= suffix.size() &&
        reason.compare(reason.size() - suffix.size(), suffix.size(), suffix) == 0) {
        const std::string not_sel = "not_selected";
        if (reason.size() >= not_sel.size() &&
            reason.compare(reason.size() - not_sel.size(), not_sel.size(), not_sel) == 0) {
            return false;
        }
        return true;
    }
    return false;
}

#if AIKET_HAS_CUPTI_PC_SAMPLING

class PcSampler {
    static constexpr size_t kCollectBatchPcs = 4096;

    mutable std::mutex mu_;
    bool enabled_ = false;
    bool initialized_ = false;
    bool running_ = false;
    bool failed_ = false;
    CUcontext ctx_ = nullptr;
    int device_ordinal_ = -1;
    int rank_val_ = -1;
    bool has_rank_ = false;
    PcSampConfig cfg_{};
    std::string target_kernel_;
    bool has_cubin_crc_ = false;
    uint64_t cubin_crc_ = 0;

    size_t num_reasons_ = 0;
    std::vector<uint32_t> reason_indices_;
    std::vector<std::string> reason_names_;
    std::unordered_map<uint32_t, size_t> reason_id_to_slot_;

    CUpti_PCSamplingData config_buf_{};
    CUpti_PCSamplingData drain_buf_{};
    // CUPTI may share functionName pointers across batches/launches; free only on shutdown after Disable.
    std::unordered_set<char*> owned_fn_ptrs_;

    uint32_t launches_sampled_ = 0;
    uint64_t total_samples_ = 0;
    uint64_t dropped_samples_ = 0;
    // pcOffset -> (reason_slot -> sample count)
    std::map<uint64_t, std::vector<uint64_t>> pc_hist_;

    static bool log_cupti(CUptiResult st, const char* op) {
        if (st == CUPTI_SUCCESS) return true;
        const char* msg = nullptr;
        cuptiGetResultString(st, &msg);
        std::fprintf(stderr, "[aiket_pcsamp] %s failed (%d): %s\n", op, int(st), msg ? msg : "unknown");
        return false;
    }

    static bool alloc_pc_buffer(CUpti_PCSamplingData& buf, size_t max_pcs, size_t num_reasons) {
        std::memset(&buf, 0, sizeof(buf));
        buf.size = sizeof(CUpti_PCSamplingData);
        buf.collectNumPcs = max_pcs;
        buf.pPcData = static_cast<CUpti_PCSamplingPCData*>(std::calloc(max_pcs, sizeof(CUpti_PCSamplingPCData)));
        if (!buf.pPcData) return false;
        for (size_t i = 0; i < max_pcs; ++i) {
            buf.pPcData[i].size = sizeof(CUpti_PCSamplingPCData);
            buf.pPcData[i].stallReason = static_cast<CUpti_PCSamplingStallReason*>(
                std::calloc(num_reasons, sizeof(CUpti_PCSamplingStallReason)));
            if (!buf.pPcData[i].stallReason) return false;
        }
        return true;
    }

    static void free_pc_buffer(CUpti_PCSamplingData& buf) {
        if (buf.pPcData) {
            for (size_t i = 0; i < buf.collectNumPcs; ++i) {
                std::free(buf.pPcData[i].stallReason);
            }
            std::free(buf.pPcData);
        }
        std::memset(&buf, 0, sizeof(buf));
    }

    void shutdown_locked() {
        bool disabled_ok = true;
        if (enabled_ && ctx_) {
            if (running_) {
                CUpti_PCSamplingStopParams stop_p{};
                stop_p.size = CUpti_PCSamplingStopParamsSize;
                stop_p.ctx = ctx_;
                (void)log_cupti(cuptiPCSamplingStop(&stop_p), "cuptiPCSamplingStop(shutdown)");
                running_ = false;
            }
            CUpti_PCSamplingDisableParams dis_p{};
            dis_p.size = CUpti_PCSamplingDisableParamsSize;
            dis_p.ctx = ctx_;
            disabled_ok = log_cupti(cuptiPCSamplingDisable(&dis_p), "cuptiPCSamplingDisable");
            enabled_ = false;
        }
        // Only release externally registered buffers and shared CUPTI strings if CUPTI is no longer active.
        if (disabled_ok) {
            for (char* ptr : owned_fn_ptrs_) std::free(ptr);
            owned_fn_ptrs_.clear();
            free_pc_buffer(config_buf_);
            free_pc_buffer(drain_buf_);
        }
        initialized_ = false;
        ctx_ = nullptr;
    }

public:
    PcSampler() = default;
    ~PcSampler() { shutdown(); }
    PcSampler(const PcSampler&) = delete;
    PcSampler& operator=(const PcSampler&) = delete;

    bool init(CUcontext ctx, int device_ordinal, const PcSampConfig& cfg, bool has_rank = false, int rank_val = -1) {
        std::lock_guard<std::mutex> lock(mu_);
        if (initialized_) return true;
        if (failed_ || !cfg.enabled || !ctx || device_ordinal < 0) return false;
        ctx_ = ctx;
        device_ordinal_ = device_ordinal;
        has_rank_ = has_rank;
        rank_val_ = rank_val;
        cfg_ = cfg;

        uint32_t api_ver = 0;
        if (!log_cupti(cuptiGetVersion(&api_ver), "cuptiGetVersion")) {
            failed_ = true;
            return false;
        }
        if (api_ver < CUPTI_API_VERSION) {
            std::fprintf(stderr,
                         "[aiket_pcsamp] loaded CUPTI API %u is older than build API %u; "
                         "preload toolkit libcupti.so before CUDA\n",
                         api_ver, unsigned(CUPTI_API_VERSION));
            failed_ = true;
            return false;
        }

        CUpti_Profiler_Initialize_Params prof_init{CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
        if (!log_cupti(cuptiProfilerInitialize(&prof_init), "cuptiProfilerInitialize")) {
            failed_ = true;
            return false;
        }
        CUpti_Profiler_DeviceSupported_Params sup{CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE};
        sup.cuDevice = device_ordinal_;
        sup.api = CUPTI_PROFILER_PC_SAMPLING;
        if (!log_cupti(cuptiProfilerDeviceSupported(&sup), "cuptiProfilerDeviceSupported") ||
            sup.isSupported != CUPTI_PROFILER_CONFIGURATION_SUPPORTED) {
            std::fprintf(stderr, "[aiket_pcsamp] PC sampling is not supported on device %d\n", device_ordinal_);
            failed_ = true;
            return false;
        }

        CUpti_PCSamplingEnableParams en{};
        en.size = CUpti_PCSamplingEnableParamsSize;
        en.ctx = ctx_;
        if (!log_cupti(cuptiPCSamplingEnable(&en), "cuptiPCSamplingEnable")) {
            failed_ = true;
            return false;
        }
        enabled_ = true;

        CUpti_PCSamplingGetNumStallReasonsParams num_p{};
        num_p.size = CUpti_PCSamplingGetNumStallReasonsParamsSize;
        num_p.ctx = ctx_;
        num_p.numStallReasons = &num_reasons_;
        if (!log_cupti(cuptiPCSamplingGetNumStallReasons(&num_p), "cuptiPCSamplingGetNumStallReasons") ||
            num_reasons_ == 0) {
            shutdown_locked();
            failed_ = true;
            return false;
        }

        reason_indices_.assign(num_reasons_, 0);
        std::vector<char*> raw_names(num_reasons_, nullptr);
        for (size_t i = 0; i < num_reasons_; ++i) {
            raw_names[i] = static_cast<char*>(std::calloc(CUPTI_STALL_REASON_STRING_SIZE, 1));
        }
        CUpti_PCSamplingGetStallReasonsParams sr_p{};
        sr_p.size = CUpti_PCSamplingGetStallReasonsParamsSize;
        sr_p.ctx = ctx_;
        sr_p.numStallReasons = num_reasons_;
        sr_p.stallReasonIndex = reason_indices_.data();
        sr_p.stallReasons = raw_names.data();
        const bool got_sr = log_cupti(cuptiPCSamplingGetStallReasons(&sr_p), "cuptiPCSamplingGetStallReasons");
        reason_names_.clear();
        reason_id_to_slot_.clear();
        std::vector<uint32_t> selected_indices;
        selected_indices.reserve(num_reasons_);
        for (size_t i = 0; i < num_reasons_; ++i) {
            std::string name = (got_sr && raw_names[i]) ? std::string(raw_names[i]) : ("reason_" + std::to_string(i));
            std::free(raw_names[i]);
            // Skip *_not_issued subset metrics so stall counts are never double-counted
            // and hardware PC-sampling buffer bandwidth is halved.
            const std::string dup_suffix = "_not_issued";
            if (name.size() > dup_suffix.size() &&
                name.compare(name.size() - dup_suffix.size(), dup_suffix.size(), dup_suffix) == 0) {
                continue;
            }
            const size_t slot = reason_names_.size();
            reason_names_.push_back(name);
            reason_id_to_slot_[reason_indices_[i]] = slot;
            selected_indices.push_back(reason_indices_[i]);
        }
        if (!got_sr || selected_indices.empty()) {
            shutdown_locked();
            failed_ = true;
            return false;
        }
        reason_indices_ = std::move(selected_indices);
        num_reasons_ = reason_indices_.size();

        if (!alloc_pc_buffer(config_buf_, kCollectBatchPcs, num_reasons_) ||
            !alloc_pc_buffer(drain_buf_, kCollectBatchPcs, num_reasons_)) {
            shutdown_locked();
            failed_ = true;
            return false;
        }

        std::vector<CUpti_PCSamplingConfigurationInfo> attrs;
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
            a.attributeData.enableStartStopControlData.enableStartStopControl = 1;
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
            a.attributeData.collectionModeData.collectionMode = cfg_.continuous_mode
                ? CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS
                : CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED;
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
            a.attributeData.samplingPeriodData.samplingPeriod = cfg_.period_log2;
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON;
            a.attributeData.stallReasonData.stallReasonCount = num_reasons_;
            a.attributeData.stallReasonData.pStallReasonIndex = reason_indices_.data();
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
            a.attributeData.scratchBufferSizeData.scratchBufferSize = cfg_.scratch_buffer_bytes;
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
            a.attributeData.hardwareBufferSizeData.hardwareBufferSize = cfg_.hardware_buffer_bytes;
            attrs.push_back(a);
        }
        {
            CUpti_PCSamplingConfigurationInfo a{};
            a.attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
            a.attributeData.samplingDataBufferData.samplingDataBuffer = static_cast<void*>(&config_buf_);
            attrs.push_back(a);
        }

        CUpti_PCSamplingConfigurationInfoParams cfg_p{};
        cfg_p.size = CUpti_PCSamplingConfigurationInfoParamsSize;
        cfg_p.ctx = ctx_;
        cfg_p.numAttributes = attrs.size();
        cfg_p.pPCSamplingConfigurationInfo = attrs.data();
        if (!log_cupti(cuptiPCSamplingSetConfigurationAttribute(&cfg_p),
                       "cuptiPCSamplingSetConfigurationAttribute")) {
            shutdown_locked();
            failed_ = true;
            return false;
        }

        initialized_ = true;
        return true;
    }

    bool begin_launch(const std::string& kernel_name) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || running_ || launches_sampled_ >= cfg_.max_launches) return false;
        if (target_kernel_.empty()) target_kernel_ = kernel_name;
        else if (target_kernel_ != kernel_name) return false;
        CUpti_PCSamplingStartParams start_p{};
        start_p.size = CUpti_PCSamplingStartParamsSize;
        start_p.ctx = ctx_;
        if (!log_cupti(cuptiPCSamplingStart(&start_p), "cuptiPCSamplingStart")) {
            return false;
        }
        running_ = true;
        return true;
    }

    bool end_launch_and_drain(bool launch_ok, const std::string& expected_kernel, std::string& json_out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || !running_) return false;
        running_ = false;
        CUpti_PCSamplingStopParams stop_p{};
        stop_p.size = CUpti_PCSamplingStopParamsSize;
        stop_p.ctx = ctx_;
        if (!log_cupti(cuptiPCSamplingStop(&stop_p), "cuptiPCSamplingStop")) {
            return false;
        }
        if (!launch_ok) return false;

        bool first_batch = true;
        while (true) {
            drain_buf_.totalNumPcs = 0;
            drain_buf_.remainingNumPcs = 0;
            drain_buf_.totalSamples = 0;
            drain_buf_.droppedSamples = 0;
            for (size_t i = 0; i < drain_buf_.collectNumPcs; ++i) {
                drain_buf_.pPcData[i].functionName = nullptr;
                drain_buf_.pPcData[i].stallReasonCount = 0;
            }
            CUpti_PCSamplingGetDataParams get_p{};
            get_p.size = CUpti_PCSamplingGetDataParamsSize;
            get_p.ctx = ctx_;
            get_p.pcSamplingData = static_cast<void*>(&drain_buf_);
            const CUptiResult get_st = cuptiPCSamplingGetData(&get_p);
            if (!log_cupti(get_st, "cuptiPCSamplingGetData")) {
                if (get_st == CUPTI_ERROR_OUT_OF_MEMORY) {
                    std::fprintf(stderr,
                                 "[aiket_pcsamp] hint: increase --pcsamp-period (e.g. 9-11), pass --skip-launches 1, "
                                 "or set AIKET_PCSAMP_HW_MB / AIKET_PCSAMP_SCRATCH_MB\n");
                }
                return false;
            }
            if (first_batch) {
                total_samples_ += drain_buf_.totalSamples;
                dropped_samples_ += drain_buf_.droppedSamples;
                first_batch = false;
            }
            for (size_t i = 0; i < drain_buf_.totalNumPcs; ++i) {
                const auto& rec = drain_buf_.pPcData[i];
                if (rec.functionName) owned_fn_ptrs_.insert(rec.functionName);
                // Require an explicit functionName match (never accept unresolved/null symbols).
                if (!rec.functionName || expected_kernel.empty() || expected_kernel != rec.functionName) {
                    continue;
                }
                // Bind to one cubin CRC so identical symbol names from distinct JIT cubins never mix PC offsets.
                if (!has_cubin_crc_) {
                    cubin_crc_ = rec.cubinCrc;
                    has_cubin_crc_ = true;
                } else if (rec.cubinCrc != cubin_crc_) {
                    continue;
                }
                auto& counts = pc_hist_[rec.pcOffset];
                if (counts.empty()) counts.assign(num_reasons_, 0);
                for (size_t j = 0; j < rec.stallReasonCount; ++j) {
                    const auto it = reason_id_to_slot_.find(rec.stallReason[j].pcSamplingStallReasonIndex);
                    if (it != reason_id_to_slot_.end()) {
                        counts[it->second] += rec.stallReason[j].samples;
                    }
                }
            }
            if (drain_buf_.remainingNumPcs == 0 || drain_buf_.totalNumPcs == 0) break;
        }
        ++launches_sampled_;
        json_out = serialize_json_locked();
        return true;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mu_);
        shutdown_locked();
    }

private:
    std::string serialize_json_locked() const {
        struct PcRow {
            uint64_t pc;
            uint64_t total;
            uint64_t stalled;
            size_t dominant_slot;
            const std::vector<uint64_t>* counts;
        };
        std::vector<PcRow> rows;
        rows.reserve(pc_hist_.size());
        uint64_t sum_stalled = 0;
        for (const auto& [pc, counts] : pc_hist_) {
            uint64_t tot = 0;
            uint64_t st = 0;
            size_t best_slot = 0;
            uint64_t best_val = 0;
            for (size_t i = 0; i < counts.size(); ++i) {
                if (counts[i] == 0) continue;
                tot += counts[i];
                if (!is_issued_non_stall_reason(reason_names_[i])) {
                    st += counts[i];
                    if (counts[i] > best_val) {
                        best_val = counts[i];
                        best_slot = i;
                    }
                }
            }
            if (tot == 0) continue;
            if (best_val == 0) {
                for (size_t i = 0; i < counts.size(); ++i) {
                    if (counts[i] > best_val) {
                        best_val = counts[i];
                        best_slot = i;
                    }
                }
            }
            sum_stalled += st;
            rows.push_back(PcRow{pc, tot, st, best_slot, &counts});
        }
        std::sort(rows.begin(), rows.end(), [](const PcRow& a, const PcRow& b) {
            if (a.stalled != b.stalled) return a.stalled > b.stalled;
            if (a.total != b.total) return a.total > b.total;
            return a.pc < b.pc;
        });

        std::ostringstream ss;
        ss << "{\n"
           << "  \"version\": 1,\n"
           << "  \"kernel\": \"" << pcsamp_json_escape(target_kernel_) << "\",\n"
           << "  \"cubin_crc\": " << cubin_crc_ << ",\n"
           << "  \"device\": " << device_ordinal_ << ",\n"
           << "  \"rank\": ";
        if (has_rank_) ss << rank_val_;
        else ss << "null";
        ss << ",\n"
           << "  \"sampling_period_log2\": " << cfg_.period_log2 << ",\n"
           << "  \"sampling_period_cycles\": " << (1ULL << cfg_.period_log2) << ",\n"
           << "  \"collection_mode\": \"" << (cfg_.continuous_mode ? "continuous" : "kernel_serialized") << "\",\n"
           << "  \"launches_sampled\": " << launches_sampled_ << ",\n"
           << "  \"total_samples\": " << total_samples_ << ",\n"
           << "  \"dropped_samples\": " << dropped_samples_ << ",\n"
           << "  \"stalled_samples\": " << sum_stalled << ",\n"
           << "  \"stall_reasons\": [";
        for (size_t i = 0; i < reason_names_.size(); ++i) {
            if (i) ss << ", ";
            ss << "\"" << pcsamp_json_escape(reason_names_[i]) << "\"";
        }
        ss << "],\n  \"pcs\": [\n";
        for (size_t idx = 0; idx < rows.size(); ++idx) {
            const auto& r = rows[idx];
            char hexbuf[32];
            std::snprintf(hexbuf, sizeof(hexbuf), "0x%llx", static_cast<unsigned long long>(r.pc));
            ss << "    {\"pc\": " << r.pc << ", \"pc_hex\": \"" << hexbuf
               << "\", \"total_samples\": " << r.total
               << ", \"stalled_samples\": " << r.stalled
               << ", \"dominant_reason\": \"" << pcsamp_json_escape(reason_names_[r.dominant_slot])
               << "\", \"reasons\": {";
            bool first_r = true;
            for (size_t i = 0; i < r.counts->size(); ++i) {
                uint64_t v = (*r.counts)[i];
                if (v == 0) continue;
                if (!first_r) ss << ", ";
                first_r = false;
                ss << "\"" << pcsamp_json_escape(reason_names_[i]) << "\": " << v;
            }
            ss << "}}" << (idx + 1 < rows.size() ? "," : "") << "\n";
        }
        ss << "  ]\n}\n";
        return ss.str();
    }
};

#else

class PcSampler {
public:
    bool init(CUcontext, int, const PcSampConfig& cfg, bool = false, int = -1) {
        if (cfg.enabled) {
            std::fprintf(stderr, "[aiket_pcsamp] CUPTI PC Sampling headers were unavailable at build time\n");
        }
        return false;
    }
    bool begin_launch(const std::string&) { return false; }
    bool end_launch_and_drain(bool, const std::string&, std::string&) { return false; }
    void shutdown() {}
};

#endif

}  // namespace aiket
