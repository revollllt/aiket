/*
 * Zero-patching CUPTI Activity API multi-kernel overview collector for AIKET.
 *
 * Activated via AIKET_OVERVIEW_ONLY=1 and AIKET_OVERVIEW_OUT=/path/overview.json.
 * Captures CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL (falling back to KERNEL if
 * unavailable) in a single pass with no cubin splicing and no kernel replay,
 * emits per-kernel aggregate durations, launch counts, grid/block, registers,
 * shared memory, and inter-kernel gap totals, and flushes on both context
 * destroy and process exit.
 */
#pragma once

#include <cuda.h>
#include <cupti.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130300
using AiketActivityKernel = CUpti_ActivityKernel12;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130200
using AiketActivityKernel = CUpti_ActivityKernel11;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130000
using AiketActivityKernel = CUpti_ActivityKernel10;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 20
using AiketActivityKernel = CUpti_ActivityKernel9;
#else
using AiketActivityKernel = CUpti_ActivityKernel8;
#endif

namespace aiket {

struct OverviewKernelAgg {
    uint64_t launches = 0;
    uint64_t total_ns = 0;
    uint64_t min_ns = 0;
    uint64_t max_ns = 0;
    std::array<uint32_t, 3> grid{0, 0, 0};
    std::array<uint32_t, 3> block{0, 0, 0};
    uint32_t registers_per_thread = 0;
    uint32_t static_smem_bytes = 0;
    uint32_t dynamic_smem_bytes = 0;
};

class ActivityOverview {
    static constexpr size_t kBufferSize = 4ULL << 20;
    static constexpr size_t kBufferAlign = 8;

    std::mutex mu_;
    bool enabled_ = false;
    bool flushed_ = false;
    bool has_rank_ = false;
    int rank_val_ = -1;
    uint32_t last_device_id_ = 0;
    bool has_device_id_ = false;
    std::string out_path_;
    std::string trace_dir_;
    std::string activity_kind_ = "concurrent_kernel";
    uint64_t dropped_records_ = 0;
    std::map<std::string, OverviewKernelAgg> kernels_;
    std::vector<std::pair<uint64_t, uint64_t>> intervals_;

    static std::string escape_json(const std::string& s) {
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

    static bool publish_file(const std::string& dest, const std::string& payload) {
        std::string tmpl = dest + ".tmp.XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        int fd = mkstemp(buf.data());
        if (fd < 0) return false;
        size_t written = 0;
        while (written < payload.size()) {
            ssize_t n = write(fd, payload.data() + written, payload.size() - written);
            if (n <= 0) {
                close(fd);
                std::remove(buf.data());
                return false;
            }
            written += static_cast<size_t>(n);
        }
        if (close(fd) != 0 || std::rename(buf.data(), dest.c_str()) != 0) {
            std::remove(buf.data());
            return false;
        }
        return true;
    }

    static void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* max_num_records) {
        uint8_t* ptr = nullptr;
        if (posix_memalign(reinterpret_cast<void**>(&ptr), kBufferAlign, kBufferSize) != 0) {
            *buffer = nullptr;
            *size = 0;
            *max_num_records = 0;
            return;
        }
        *buffer = ptr;
        *size = kBufferSize;
        *max_num_records = 0;
    }

    static void CUPTIAPI buffer_completed(CUcontext /*ctx*/, uint32_t /*stream_id*/,
                                          uint8_t* buffer, size_t /*size*/, size_t valid_size) {
        if (buffer == nullptr) return;
        ActivityOverview& self = instance();
        if (valid_size > 0) {
            CUpti_Activity* record = nullptr;
            std::lock_guard<std::mutex> lock(self.mu_);
            while (cuptiActivityGetNextRecord(buffer, valid_size, &record) == CUPTI_SUCCESS && record != nullptr) {
                if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
                    record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
                    const auto* k = reinterpret_cast<const AiketActivityKernel*>(record);
                    if (k->end > k->start && k->name != nullptr && k->name[0] != '\0') {
                        const uint64_t dur_ns = k->end - k->start;
                        self.last_device_id_ = k->deviceId;
                        self.has_device_id_ = true;
                        self.intervals_.emplace_back(k->start, k->end);
                        auto& agg = self.kernels_[k->name];
                        if (agg.launches == 0) {
                            agg.min_ns = dur_ns;
                            agg.max_ns = dur_ns;
                            agg.grid = {
                                static_cast<uint32_t>(k->gridX),
                                static_cast<uint32_t>(k->gridY),
                                static_cast<uint32_t>(k->gridZ),
                            };
                            agg.block = {
                                static_cast<uint32_t>(k->blockX),
                                static_cast<uint32_t>(k->blockY),
                                static_cast<uint32_t>(k->blockZ),
                            };
                            agg.registers_per_thread = k->registersPerThread;
                            agg.static_smem_bytes = static_cast<uint32_t>(k->staticSharedMemory);
                            agg.dynamic_smem_bytes = static_cast<uint32_t>(k->dynamicSharedMemory);
                        } else {
                            agg.min_ns = std::min(agg.min_ns, dur_ns);
                            agg.max_ns = std::max(agg.max_ns, dur_ns);
                            agg.dynamic_smem_bytes = std::max(agg.dynamic_smem_bytes,
                                                              static_cast<uint32_t>(k->dynamicSharedMemory));
                        }
                        agg.launches += 1;
                        agg.total_ns += dur_ns;
                    }
                }
            }
        }
        size_t dropped = 0;
        if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS && dropped > 0) {
            std::lock_guard<std::mutex> lock(self.mu_);
            self.dropped_records_ += static_cast<uint64_t>(dropped);
        }
        std::free(buffer);
    }

    static void atexit_flush() {
        instance().flush();
    }

    std::string build_json_locked() {
        uint64_t total_launches = 0;
        for (const auto& [_, agg] : kernels_) {
            total_launches += agg.launches;
        }
        uint64_t window_span_ns = 0;
        uint64_t busy_ns = 0;
        uint64_t gap_ns = 0;
        if (!intervals_.empty()) {
            std::sort(intervals_.begin(), intervals_.end());
            uint64_t min_start = intervals_.front().first;
            uint64_t max_end = intervals_.front().second;
            uint64_t cur_lo = intervals_.front().first;
            uint64_t cur_hi = intervals_.front().second;
            for (size_t i = 1; i < intervals_.size(); ++i) {
                const auto [lo, hi] = intervals_[i];
                if (lo <= cur_hi) {
                    if (hi > cur_hi) cur_hi = hi;
                } else {
                    busy_ns += (cur_hi - cur_lo);
                    gap_ns += (lo - cur_hi);
                    cur_lo = lo;
                    cur_hi = hi;
                }
                if (hi > max_end) max_end = hi;
            }
            busy_ns += (cur_hi - cur_lo);
            window_span_ns = (max_end > min_start) ? (max_end - min_start) : 0;
        }

        std::vector<std::pair<std::string, OverviewKernelAgg>> sorted(kernels_.begin(), kernels_.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            if (a.second.total_ns != b.second.total_ns) return a.second.total_ns > b.second.total_ns;
            return a.first < b.first;
        });

        std::ostringstream ss;
        ss << "{\n"
           << "  \"version\": 1,\n"
           << "  \"activity_kind\": \"" << escape_json(activity_kind_) << "\",\n"
           << "  \"device\": " << (has_device_id_ ? std::to_string(last_device_id_) : "null") << ",\n"
           << "  \"rank\": " << (has_rank_ ? std::to_string(rank_val_) : "null") << ",\n"
           << "  \"total_launches\": " << total_launches << ",\n"
           << "  \"window_span_ns\": " << window_span_ns << ",\n"
           << "  \"busy_ns\": " << busy_ns << ",\n"
           << "  \"inter_kernel_gap_ns\": " << gap_ns << ",\n"
           << "  \"dropped_records\": " << dropped_records_ << ",\n"
           << "  \"kernels\": [\n";
        for (size_t i = 0; i < sorted.size(); ++i) {
            const auto& [name, a] = sorted[i];
            ss << "    {\"name\": \"" << escape_json(name) << "\""
               << ", \"launches\": " << a.launches
               << ", \"total_ns\": " << a.total_ns
               << ", \"min_ns\": " << a.min_ns
               << ", \"max_ns\": " << a.max_ns
               << ", \"grid\": [" << a.grid[0] << ", " << a.grid[1] << ", " << a.grid[2] << "]"
               << ", \"block\": [" << a.block[0] << ", " << a.block[1] << ", " << a.block[2] << "]"
               << ", \"registers_per_thread\": " << a.registers_per_thread
               << ", \"static_smem_bytes\": " << a.static_smem_bytes
               << ", \"dynamic_smem_bytes\": " << a.dynamic_smem_bytes
               << "}" << (i + 1 < sorted.size() ? "," : "") << "\n";
        }
        ss << "  ]\n}\n";
        return ss.str();
    }

public:
    static ActivityOverview& instance() {
        static ActivityOverview inst;
        return inst;
    }

    bool init(const std::string& out_path, const std::string& trace_dir, bool has_rank, int rank_val) {
        std::lock_guard<std::mutex> lock(mu_);
        if (enabled_) return true;
        out_path_ = out_path;
        trace_dir_ = trace_dir;
        has_rank_ = has_rank;
        rank_val_ = rank_val;
        CUptiResult st = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
        if (st != CUPTI_SUCCESS) {
            std::fprintf(stderr, "[aiket_overview] cuptiActivityRegisterCallbacks failed (%d)\n", int(st));
            return false;
        }
        st = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        if (st == CUPTI_SUCCESS) {
            activity_kind_ = "concurrent_kernel";
        } else {
            st = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
            if (st != CUPTI_SUCCESS) {
                std::fprintf(stderr, "[aiket_overview] cuptiActivityEnable failed (%d)\n", int(st));
                return false;
            }
            activity_kind_ = "kernel";
        }
        enabled_ = true;
        std::atexit(atexit_flush);
        return true;
    }

    void flush() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!enabled_) return;
        }
        cuptiActivityFlushAll(1);
        std::string payload;
        std::string out_path;
        std::string rank_path;
        bool write_root = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (kernels_.empty() && flushed_) return;
            payload = build_json_locked();
            out_path = out_path_;
            write_root = !out_path_.empty() && (!has_rank_ || rank_val_ == 0);
            if (!trace_dir_.empty()) {
                std::ostringstream tag;
                tag << "r" << (has_rank_ ? std::to_string(rank_val_) : "u")
                    << "_d" << (has_device_id_ ? std::to_string(last_device_id_) : "u")
                    << "_p" << static_cast<long>(getpid());
                rank_path = trace_dir_ + "/overview_" + tag.str() + ".json";
            }
            flushed_ = true;
        }
        if (!rank_path.empty()) {
            if (!publish_file(rank_path, payload)) {
                std::fprintf(stderr, "[aiket_overview] cannot publish %s\n", rank_path.c_str());
            }
        }
        if (write_root) {
            if (!publish_file(out_path, payload)) {
                std::fprintf(stderr, "[aiket_overview] cannot publish %s\n", out_path.c_str());
            }
        }
    }
};

}  // namespace aiket
