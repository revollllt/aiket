/*
 * Standalone zero-trampoline CUPTI Driver API injector for AIKET.
 *
 * Loaded via CUDA_INJECTION64_PATH=libaiket_inject.so. Handles direct launches
 * and instantiated graph nodes across both kernelParams (void**) and packed extra
 * (CU_LAUNCH_PARAM_BUFFER_POINTER) argument conventions.
 *
 * Supports two operating modes:
 *   1. Pre-spliced mode (AIKET_PATCHED_CUBIN): loads the pre-spliced cubin.
 *   2. Runtime auto-splice mode (AIKET_AUTO_SPLICE=1): captures loaded cubins
 *      via CUPTI_CBID_RESOURCE_MODULE_LOADED, hashes them into AIKET_CACHE_DIR,
 *      splices on cache miss via `python -m aiket _runtime_splice`, and swaps
 *      launches transparently for JIT frameworks (Triton, CuTe DSL, DeepGEMM).
 */
#include "sha256.h"
#include <cuda.h>
#include "activity_overview.h"
#include "kernel_identity.h"
#include "pc_sampler.h"
#include "pm_sampler.h"
#include <cupti.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct CapturedCubin {
    std::string sha256;
    std::unordered_map<std::string, std::string> kernel_digests;
    std::vector<uint8_t> bytes;
};

// Module IDs belong to a context. Driver handles can be reused after unload.
struct ModuleIdentities {
    std::unordered_map<uint32_t, CapturedCubin> cubins;
    std::unordered_map<CUmodule, uint32_t> modules;
    std::unordered_map<CUfunction, std::optional<std::string>> matches;  // source digest, or a proven mismatch
    std::unordered_map<CUfunction, CUmodule> function_modules;
#if CUDA_VERSION >= 12000
    std::unordered_map<CUlibrary, uint32_t> libraries;
    std::unordered_map<CUfunction, CUlibrary> function_libraries;
#endif
};

struct LoadEvent {
    CUcontext context;
    uint32_t id;
};
// Keep unload evidence only for driver calls in flight. All accesses use g_mutex.
struct OwnerUnload {
    CUcontext context;
    std::optional<uint32_t> id;
    CUmodule module;
#if CUDA_VERSION >= 12000
    CUlibrary library = nullptr;
#endif
    bool invalidates(CUcontext ctx, std::optional<uint32_t> image, CUmodule mod) const {
#if CUDA_VERSION >= 12000
        if (library) return false;  // Library handles are context independent.
#endif
        return context == ctx && ((!module && !id) || (id && id == image) || (module && module == mod));
    }
};

struct PendingLoad;
std::unordered_set<PendingLoad*> active_lookups;
struct PendingLoad {
    std::vector<OwnerUnload> unloads;
    std::vector<LoadEvent> events;
    PendingLoad() { active_lookups.insert(this); }
    ~PendingLoad() { active_lookups.erase(this); }
    PendingLoad(const PendingLoad&) = delete;
    PendingLoad& operator=(const PendingLoad&) = delete;
    bool invalidated(CUcontext ctx, std::optional<uint32_t> id, CUmodule module) const {
        return std::any_of(unloads.begin(), unloads.end(), [&](const OwnerUnload& unload) {
            return unload.invalidates(ctx, id, module);
        });
    }
#if CUDA_VERSION >= 12000
    bool library_unloaded(CUlibrary lib) const {
        return lib && std::any_of(unloads.begin(), unloads.end(), [&](const OwnerUnload& unload) {
            return unload.library == lib;
        });
    }
#endif
};
thread_local std::list<PendingLoad> pending_loads;
std::unordered_map<CUcontext, ModuleIdentities> g_identities;
uint64_t g_owner_unloads = 0;  // A name lookup alone has no proven owner yet.
void record_unload(OwnerUnload unload) {
    ++g_owner_unloads;
    for (auto* lookup : active_lookups) lookup->unloads.push_back(unload);
}
#if CUDA_VERSION >= 12000
std::unordered_map<CUkernel, CUlibrary> g_kernel_libraries;
#endif
std::string g_target_cubin_sha256;
std::string g_target_kernel_sha256;
std::string g_locked_kernel_sha256;
std::string g_locked_module_sha256;

struct PatchedImage {
    std::vector<uint8_t> bytes;
    size_t slab_bytes = 0;
    std::optional<size_t> param_count, param_offset;
    std::string cache_base;
    std::string verified_kernel_digest;
    std::unordered_set<std::string> validated_kernels;
};
std::unordered_map<std::string, PatchedImage> g_patched_images;

struct LoadedFunction {
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CUfunction layout_owner = nullptr;
    std::optional<size_t> orig_param_count;
    std::optional<size_t> appended_param_offset;
};

struct TraceBuffer {
    CUdeviceptr raw_address = 0;  // Base allocation returned by cuMemAlloc (for cuMemFree).
    CUdeviceptr address = 0;      // Aligned trace base passed to kernel, memset, and DtoH.
    size_t capacity = 0;          // Usable bytes from `address`.
    size_t alignment = 1;         // Guaranteed power-of-2 alignment of `address`.
};

using StreamKey = std::pair<CUstream, std::thread::id>;

StreamKey stream_key(CUstream stream, bool ptsz) {
    if (stream == CU_STREAM_PER_THREAD || (!stream && ptsz))
        return {CU_STREAM_PER_THREAD, std::this_thread::get_id()};
    return {stream ? stream : CU_STREAM_LEGACY, {}};
}

struct Launch {
    const PatchedImage* active_image = nullptr;
    CUfunction patched_func = nullptr;
    CUdeviceptr trace_buf = 0;
    StreamKey stream{};
    size_t last_trace_bytes = 0;
    std::array<unsigned, 3> grid{}, block{}, cluster{};
    uint64_t host_launch_mono_ns = 0;
    uint64_t host_launch_real_ns = 0;
};

struct GraphCapture {
    CUgraphNode node;
    CUDA_KERNEL_NODE_PARAMS original;
    Launch launch;
    CUdeviceptr trace_buf_alloc = 0;
    CUevent completion = nullptr;
    std::vector<uint8_t> arguments;
    std::vector<size_t> argument_offsets;
    bool enabled = true;
    bool defer_free = false;
};

struct ContextState {
    std::unordered_map<std::string, LoadedFunction> functions;
    // Never clear a still-unpublished capture to prepare a potentially failing launch.
    std::map<StreamKey, std::array<TraceBuffer, 2>> stream_buffers;
    std::unordered_map<CUgraphExec, GraphCapture> graphs;
    std::unordered_set<CUdeviceptr> submitting;
    Launch last;
    uint64_t launch_generation = 0;     // Successful captured launches, in publication order.
    uint64_t target_launches_seen = 0;  // Target launches seen before --skip-launches gating.
    int device_ordinal = -1;
    std::string device_uuid;
    std::string device_name;
    int sm_count = 0;
    double hw_peak_bw_gbs = 0.0;
    bool dirty = false;
    std::unique_ptr<aiket::PmSampler> pm_sampler;
    std::shared_ptr<aiket::PcSampler> pc_sampler;
};

struct PendingLaunch {
    CUcontext context;
    uint32_t correlation;
    Launch launch;
    CUgraphExec exec;
    bool skipped = false;
};
struct PendingPcSamp {
    CUcontext context;
    uint32_t correlation;
    CUstream stream;
    std::string kernel;
};
thread_local std::optional<PendingLaunch> pending_launch;
thread_local std::optional<PendingPcSamp> pending_pcsamp;
std::unordered_map<CUdevice, CUcontext> primary_contexts;

std::mutex g_mutex;
std::string g_target_kernel;
bool g_match_substr = false;
bool g_auto_splice = false;
bool g_pcsamp_only = false;
bool g_overview_only = false;
bool g_source_recorder = false;
std::string g_locked_kernel;
std::string g_splice_python;
std::string g_splice_config_path;
std::string g_splice_config_text;
std::string g_cache_dir;
std::string g_patched_meta_out;
std::string g_patched_cubin_out;
std::string g_published_cache_base;
std::string g_trace_out;
std::string g_meta_out;
std::string g_trace_dir;
std::string g_pm_out;
aiket::PmConfig g_pm_config;
std::string g_pcsamp_out;
aiket::PcSampConfig g_pcsamp_config;
uint64_t g_skip_launches = 0;
std::unordered_map<CUcontext, ContextState> g_contexts;
CUpti_SubscriberHandle g_subscriber = nullptr;
bool g_debug = false;

thread_local bool g_in_internal_call = false;
thread_local bool g_materializing_owner = false;
thread_local std::vector<void*> g_tl_params;
thread_local CUdeviceptr g_tl_buf_ptr = 0;
thread_local std::vector<uint8_t> g_tl_extra_buf;
thread_local size_t g_tl_extra_size = 0;
thread_local std::vector<void*> g_tl_extra_kv;

// Suppress recursive callbacks only for the duration of injector driver calls.
struct InternalCall {
    bool previous = g_in_internal_call;
    InternalCall() { g_in_internal_call = true; }
    ~InternalCall() { g_in_internal_call = previous; }
};

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return false;
    }
    std::streamsize sz = in.tellg();
    if (sz <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool write_file_bytes(const std::string& path, const uint8_t* data, size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    out.flush();
    out.close();
    return static_cast<bool>(out);
}

bool copy_file_exact(const std::string& src, const std::string& dst) {
    std::vector<uint8_t> data;
    if (!read_file_bytes(src, data)) {
        return false;
    }
    std::string tmp = dst + ".tmp." + std::to_string(static_cast<long>(getpid()));
    if (!write_file_bytes(tmp, data.data(), data.size())) {
        return false;
    }
    if (std::rename(tmp.c_str(), dst.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

uint64_t read_clock_ns(clockid_t clock_id) {
    struct timespec ts {};
    if (clock_gettime(clock_id, &ts) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t monotonic_now_ns() {
#ifdef CLOCK_MONOTONIC_RAW
    uint64_t v = read_clock_ns(CLOCK_MONOTONIC_RAW);
    if (v != 0) {
        return v;
    }
#endif
    return read_clock_ns(CLOCK_MONOTONIC);
}

uint64_t realtime_now_ns() {
    return read_clock_ns(CLOCK_REALTIME);
}

bool detect_rank_from_env(int& out_rank) {
    static const char* kRankVars[] = {
        "RANK",
        "SLURM_PROCID",
        "OMPI_COMM_WORLD_RANK",
        "PMI_RANK",
        "LOCAL_RANK",
    };
    for (const char* var : kRankVars) {
        const char* val = std::getenv(var);
        if (val != nullptr && std::strlen(val) > 0) {
            char* end = nullptr;
            long parsed = std::strtol(val, &end, 10);
            if (end != val && *end == '\0' && parsed >= 0) {
                out_rank = static_cast<int>(parsed);
                return true;
            }
        }
    }
    return false;
}

std::string current_hostname() {
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) == 0) {
        buf[sizeof(buf) - 1] = '\0';
        return std::string(buf);
    }
    return "unknown";
}

std::string format_device_uuid(CUdevice dev) {
    CUuuid uuid {};
    if (cuDeviceGetUuid(&uuid, dev) != CUDA_SUCCESS) {
        return "";
    }
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        ss << std::setw(2) << static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[i]));
    }
    return ss.str();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

uint64_t fnv1a_64(const uint8_t* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string make_cache_key(const std::string& digest, const std::string& kernel_name) {
    // Python includes SHA-256 digests of explicit file inputs in the serialized config.
    // Separate lifetimes for the two clocks can change both the stores and their PCs.
    std::string cfg = "sm90-stop-clamp-v13\n" + kernel_name + "\n" + g_splice_config_text;
    uint64_t h2 = fnv1a_64(reinterpret_cast<const uint8_t*>(cfg.data()), cfg.size(),
                           0x9e3779b97f4a7c15ULL);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << digest << "-" << std::setw(16) << h2;
    return oss.str();
}

size_t report_field(const std::string& text, const char* key) {
    const std::string field = std::string("\"") + key + "\"";
    int depth = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '{' || text[i] == '[') ++depth;
        else if (text[i] == '}' || text[i] == ']') --depth;
        else if (text[i] == '"') {
            size_t start = i++;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\') ++i;
                ++i;
            }
            if (depth != 1 || text.compare(start, i - start + 1, field) != 0) continue;
            size_t colon = text.find_first_not_of(" \t\r\n", i + 1);
            if (colon != std::string::npos && text[colon] == ':')
                return text.find_first_not_of(" \t\r\n", colon + 1);
        }
    }
    return std::string::npos;
}

bool validate_patched_stride(const aiket::CubinView& elf, const std::string& kernel, size_t configured_slab) {
    if (g_source_recorder) {
        if (elf.source_stride_matches(configured_slab)) return true;
        std::fprintf(stderr, "[aiket_inject] source capacity mismatch for %s\n", kernel.c_str());
        return false;
    }
    const auto encoded_slab = elf.init_slab_bytes(kernel);
    if (!encoded_slab) {
        std::fprintf(stderr, "[aiket_inject] missing or invalid INIT slab stride for %s\n", kernel.c_str());
        return false;
    }
    if (*encoded_slab != configured_slab) {
        std::fprintf(stderr, "[aiket_inject] INIT slab stride mismatch for %s: cubin encodes %zu bytes, configured %zu\n",
                     kernel.c_str(), *encoded_slab, configured_slab);
        return false;
    }
    return true;
}

bool image_stride_matches(const PatchedImage& image, const std::string& kernel) {
    try {
        const aiket::CubinView elf({reinterpret_cast<const char*>(image.bytes.data()), image.bytes.size()});
        return validate_patched_stride(elf, kernel, image.slab_bytes);
    } catch (const std::out_of_range&) {
        std::fprintf(stderr, "[aiket_inject] malformed patched cubin for %s\n", kernel.c_str());
        return false;
    }
}

bool parse_strict_size_t(const char* text, size_t& out) {
    if (text == nullptr) return false;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, out);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

bool extract_json_uint64(const std::string& text, const char* key, size_t& out) {
    size_t pos = report_field(text, key);
    if (pos >= text.size()) return false;
    const auto parsed = std::from_chars(text.data() + pos, text.data() + text.size(), out);
    if (parsed.ec != std::errc{}) return false;
    const size_t delimiter = text.find_first_not_of(" \t\r\n", parsed.ptr - text.data());
    return delimiter < text.size() && (text[delimiter] == ',' || text[delimiter] == '}');
}

bool run_runtime_splice_helper(const std::string& orig_cubin_path,
                               const std::string& kernel_name,
                               const std::string& out_cubin_tmp,
                               const std::string& out_meta_tmp) {
    if (g_splice_python.empty() || g_splice_config_path.empty()) {
        std::fprintf(stderr, "[aiket_inject] AIKET_SPLICE_PYTHON and AIKET_SPLICE_CONFIG are required for auto-splice\n");
        return false;
    }
    std::vector<std::string> args = {
        g_splice_python,
        "-m", "aiket",
        "_runtime_splice",
        "--cubin", orig_cubin_path,
        "--kernel", kernel_name,
        "--config", g_splice_config_path,
        "--out-cubin", out_cubin_tmp,
        "--out-meta", out_meta_tmp,
    };
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    pid_t pid = fork();
    if (pid < 0) {
        std::fprintf(stderr, "[aiket_inject] fork() failed for runtime splice\n");
        return false;
    }
    if (pid == 0) {
        unsetenv("CUDA_INJECTION64_PATH");
        execvp(argv[0], argv.data());
        std::fprintf(stderr, "[aiket_inject] execvp(%s) failed\n", argv[0]);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return false;
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "[aiket_inject] runtime splice helper exited with status %d\n",
                     WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return false;
    }
    return true;
}

bool load_spliced_metadata_locked(const std::string& meta_path, const std::string& exact_kernel_name, PatchedImage& image) {
    std::string text;
    if (!read_file_text(meta_path, text)) {
        return false;
    }
    size_t symbol = report_field(text, "kernel");
    const std::string expected = "\"" + json_escape(exact_kernel_name) + "\"";
    if (symbol == std::string::npos || text.compare(symbol, expected.size(), expected) != 0) {
        std::fprintf(stderr, "[aiket_inject] splice report %s does not name launch symbol %s\n",
                     meta_path.c_str(), exact_kernel_name.c_str());
        return false;
    }
    size_t slab = 0;
    size_t ordinal = 0;
    if (!extract_json_uint64(text, "warp_slab_bytes", slab) || !aiket::valid_slab_bytes(slab) ||
        !extract_json_uint64(text, "appended_param_ordinal", ordinal)) {
        std::fprintf(stderr, "[aiket_inject] invalid spliced metadata JSON: %s\n", meta_path.c_str());
        return false;
    }
    // Python publishes a null digest when the disassembly uses an external bank.
    size_t value = report_field(text, "original_kernel_sha256");
    if (value == std::string::npos) return false;
    if (text[value] == '"') {
        size_t end = text.find('"', value + 1);
        if (end == std::string::npos || end - value != 65) return false;
        image.verified_kernel_digest = text.substr(value + 1, 64);
    } else if (text.compare(value, 4, "null") == 0) {
        image.verified_kernel_digest.clear();
    } else {
        return false;
    }
    image.slab_bytes = slab;
    image.param_count = ordinal;
    size_t param_off = 0;
    if (extract_json_uint64(text, "appended_param_offset", param_off)) {
        image.param_offset = param_off;
    }
    return true;
}

bool ensure_auto_spliced_cubin_locked(const std::string& exact_kernel_name, const CapturedCubin& original) {
    std::string key = make_cache_key(original.sha256, exact_kernel_name);
    std::string cached_cubin = g_cache_dir + "/" + key + ".cubin";
    std::string cached_meta = g_cache_dir + "/" + key + ".json";
    PatchedImage image;
    bool cache_hit = read_file_bytes(cached_cubin, image.bytes) &&
                     load_spliced_metadata_locked(cached_meta, exact_kernel_name, image) &&
                     image_stride_matches(image, exact_kernel_name);
    if (!cache_hit) {
        image.bytes.clear();
        std::string pid_tag = std::to_string(static_cast<long>(getpid()));
        std::string orig_tmp = g_cache_dir + "/" + key + ".orig." + pid_tag + ".cubin";
        std::string cubin_tmp = g_cache_dir + "/" + key + ".cubin.tmp." + pid_tag;
        std::string meta_tmp = g_cache_dir + "/" + key + ".json.tmp." + pid_tag;
        if (!write_file_bytes(orig_tmp, original.bytes.data(), original.bytes.size())) {
            std::fprintf(stderr, "[aiket_inject] failed to stage captured cubin at %s\n", orig_tmp.c_str());
            return false;
        }
        bool ok = run_runtime_splice_helper(orig_tmp, exact_kernel_name, cubin_tmp, meta_tmp);
        std::remove(orig_tmp.c_str());
        if (!ok) {
            std::remove(cubin_tmp.c_str());
            std::remove(meta_tmp.c_str());
            return false;
        }
        if (std::rename(cubin_tmp.c_str(), cached_cubin.c_str()) != 0 ||
            std::rename(meta_tmp.c_str(), cached_meta.c_str()) != 0) {
            std::fprintf(stderr, "[aiket_inject] failed to commit cached spliced cubin\n");
            return false;
        }
        if (!read_file_bytes(cached_cubin, image.bytes) ||
            !load_spliced_metadata_locked(cached_meta, exact_kernel_name, image) ||
            !image_stride_matches(image, exact_kernel_name)) {
            std::fprintf(stderr, "[aiket_inject] failed to load newly spliced cubin/meta\n");
            return false;
        }
        if (g_debug) {
            std::fprintf(stderr, "[aiket_inject] runtime splice MISS -> cached %s\n", cached_cubin.c_str());
        }
    } else if (g_debug) {
        std::fprintf(stderr, "[aiket_inject] runtime splice HIT %s\n", cached_cubin.c_str());
    }
    image.cache_base = g_cache_dir + "/" + key;
    g_patched_images.emplace(original.sha256, std::move(image));
    return true;
}

// The caller holds g_mutex. Only an observed owner can authorize a digest match.
std::optional<uint32_t> resolve_owning_cubin(CUcontext ctx, CUfunction func, std::unique_lock<std::mutex>& lock) {
    PendingLoad lookup;
    CUmodule queried_module = nullptr;
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        const auto& state = g_identities.at(ctx);
        auto owner = state.function_modules.find(func);
        CUmodule module = owner == state.function_modules.end() ? queried_module : owner->second;
        auto image = state.modules.find(module);
        if (image != state.modules.end()) {
            if (lookup.invalidated(ctx, image->second, module)) return std::nullopt;
            return image->second;
        }
#if CUDA_VERSION >= 12000
        // The runtime may launch a context-independent CUkernel cast to CUfunction.
        auto kernel = g_kernel_libraries.find(reinterpret_cast<CUkernel>(func));
        const bool direct_kernel = kernel != g_kernel_libraries.end();
        auto function = state.function_libraries.find(func);
        CUlibrary library = direct_kernel ? kernel->second :
                            function != state.function_libraries.end() ? function->second : nullptr;
        auto materialized = state.libraries.find(library);
        if (materialized != state.libraries.end()) {
            if (lookup.invalidated(ctx, materialized->second, module) || lookup.library_unloaded(library))
                return std::nullopt;
            return materialized->second;
        }
#endif
        if (attempt != 0) return std::nullopt;
        CUresult status;
#if CUDA_VERSION >= 12000
        if (library) {
            // Allow lookup/resource callbacks to acquire g_mutex and establish ownership on EXIT.
            lock.unlock();
            g_materializing_owner = true;
            CUfunction resolved = nullptr;
            CUmodule library_module = nullptr;
            status = direct_kernel ? cuKernelGetFunction(&resolved, reinterpret_cast<CUkernel>(func)) :
                                     cuLibraryGetModule(&library_module, library);
            g_materializing_owner = false;
            lock.lock();
        } else
#endif
        {
            if (module) return std::nullopt;
            lock.unlock();
            InternalCall internal;
            status = cuFuncGetModule(&queried_module, func);
            lock.lock();
        }
        if (status != CUDA_SUCCESS || lookup.invalidated(ctx, std::nullopt, queried_module)) return std::nullopt;
#if CUDA_VERSION >= 12000
        if (lookup.library_unloaded(library)) return std::nullopt;
#endif
    }
    return std::nullopt;
}

bool is_known_kernel_locked(CUfunction func) {
#if CUDA_VERSION >= 12000
    return g_kernel_libraries.count(reinterpret_cast<CUkernel>(func)) != 0;
#else
    (void)func;
    return false;
#endif
}

bool is_target_function_locked(std::unique_lock<std::mutex>& lock, CUcontext ctx, CUfunction func,
                               const char* symbol_name, std::string& exact_name, std::string& source_digest,
                               bool* lookup_failed = nullptr) {
    if (!func || g_materializing_owner) return false;
    const bool track_identity = g_auto_splice || !g_target_cubin_sha256.empty() || !g_target_kernel_sha256.empty();
    auto& identity = g_identities[ctx];
    auto known = identity.matches.find(func);
    // A bare CUfunction can be recycled without an unload event. Only reuse
    // matches backed by the module lifetime tracked by the resource callbacks.
    if (track_identity && known != identity.matches.end()) {
        if (!known->second) return false;
        exact_name = g_locked_kernel;
        source_digest = *known->second;
        return true;
    }
    const char* name = symbol_name;
    if (!name) {
        const bool known_kernel = is_known_kernel_locked(func);
        const auto unloads = g_owner_unloads;
        lock.unlock();
        InternalCall internal;
        CUresult status;
        if (known_kernel) {
#if CUDA_VERSION >= 12030
            status = cuKernelGetName(&name, reinterpret_cast<CUkernel>(func));
#else
            status = CUDA_ERROR_NOT_SUPPORTED;
#endif
        } else {
            status = cuFuncGetName(&name, func);
        }
        lock.lock();
        if (status != CUDA_SUCCESS || !name || unloads != g_owner_unloads) {
            if (lookup_failed) *lookup_failed = true;
            if (g_debug) std::fprintf(stderr, "[aiket_inject] unresolved function name (%d); skipping launch\n", int(status));
            return false;
        }
    }
    exact_name = name;
    if (exact_name != g_target_kernel && !(g_match_substr && exact_name.find(g_target_kernel) != std::string::npos)) {
        return false;
    }
    if (!g_locked_kernel.empty() && exact_name != g_locked_kernel) {
        return false;
    }
    if (!g_auto_splice) {
        const auto direct = g_patched_images.find("");
        if (direct != g_patched_images.end() && !direct->second.validated_kernels.empty() &&
            !direct->second.validated_kernels.count(exact_name)) {
            return false;
        }
    }
    if (!track_identity) {
        g_locked_kernel = exact_name;
        source_digest.clear();
        return true;
    }
    auto id = resolve_owning_cubin(ctx, func, lock);
    if (!g_locked_kernel.empty() && exact_name != g_locked_kernel) return false;
    auto context = g_identities.find(ctx);
    if (!id || context == g_identities.end() || !context->second.cubins.count(*id) ||
        !context->second.cubins.at(*id).kernel_digests.count(exact_name)) {
        std::fprintf(stderr, "[aiket_inject] unresolved owning cubin for %s in context %p; skipping launch\n",
                     exact_name.c_str(), static_cast<void*>(ctx));
        return false;
    }
    auto& resolved_identity = context->second;
    const auto& image = resolved_identity.cubins.at(*id);
    const auto& kernel_digest = image.kernel_digests.at(exact_name);
    if ((!g_target_cubin_sha256.empty() && g_target_cubin_sha256 != image.sha256) ||
        (!g_target_kernel_sha256.empty() && g_target_kernel_sha256 != kernel_digest) ||
        (!g_locked_module_sha256.empty() && g_locked_module_sha256 != image.sha256) ||
        (!g_locked_kernel_sha256.empty() && g_locked_kernel_sha256 != kernel_digest)) {
        resolved_identity.matches[func] = std::nullopt;
        if (g_debug) std::fprintf(stderr, "[aiket_inject] skipping %s cubin %s kernel %s (identity mismatch)\n",
                                  exact_name.c_str(), image.sha256.c_str(), kernel_digest.c_str());
        return false;
    }
    if (g_auto_splice) {
        source_digest = image.sha256;
        if (!g_patched_images.count(source_digest) && !ensure_auto_spliced_cubin_locked(exact_name, image))
            return false;
        const auto& verified = g_patched_images.at(source_digest).verified_kernel_digest;
        if ((!verified.empty() && verified != kernel_digest) ||
            (verified.empty() && (!g_target_kernel_sha256.empty() || !g_locked_kernel_sha256.empty()))) {
            std::fprintf(stderr, "[aiket_inject] splice report cannot verify kernel identity for %s\n", exact_name.c_str());
            resolved_identity.matches[func] = std::nullopt;
            return false;
        }
        if (verified.empty()) g_locked_module_sha256 = source_digest;
        else g_locked_kernel_sha256 = verified;
    }
    g_locked_kernel = exact_name;
    resolved_identity.matches[func] = source_digest;
    return true;
}

// cudart may launch a cast CUkernel, but cuFunc* queries need its context-bound function.
std::optional<CUfunction> resolve_context_function(CUfunction func, bool known_kernel) {
    if (!known_kernel) return func;
#if CUDA_VERSION >= 12000
    CUfunction resolved = nullptr;
    const CUresult status = cuKernelGetFunction(&resolved, reinterpret_cast<CUkernel>(func));
    if (status != CUDA_SUCCESS || !resolved) {
        std::fprintf(stderr, "[aiket_inject] cannot resolve context function for CUkernel (%d); skipping swap\n",
                     int(status));
        return std::nullopt;
    }
    return resolved;
#else
    return std::nullopt;
#endif
}

size_t count_func_params(CUfunction func, LoadedFunction& loaded, const PatchedImage& image) {
    if (loaded.orig_param_count) {
        return *loaded.orig_param_count;
    }
    if (image.param_count) {
        loaded.orig_param_count = *image.param_count;
        return *image.param_count;
    }
    size_t idx = 0;
    while (idx < 256) {
        size_t offset = 0;
        size_t size = 0;
        if (cuFuncGetParamInfo(func, idx, &offset, &size) != CUDA_SUCCESS) {
            break;
        }
        ++idx;
    }
    loaded.orig_param_count = idx;
    return idx;
}

bool copy_func_attributes(CUfunction src, CUfunction dst, std::array<unsigned, 3>& cluster) {
    constexpr CUfunction_attribute attributes[] = {
        CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
        CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
        CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH,
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
        CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
        CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
    };
    for (size_t i = 0; i < std::size(attributes); ++i) {
        const auto attr = attributes[i];
        int original, patched;
        if (cuFuncGetAttribute(&original, attr, src) != CUDA_SUCCESS ||
            cuFuncGetAttribute(&patched, attr, dst) != CUDA_SUCCESS ||
            (original != patched &&
             (cuFuncSetAttribute(dst, attr, original) != CUDA_SUCCESS ||
              cuFuncGetAttribute(&patched, attr, dst) != CUDA_SUCCESS || original != patched))) {
            std::fprintf(stderr, "[aiket_inject] cannot reproduce function attribute %d; skipping swap\n", int(attr));
            return false;
        }
        if (i < cluster.size()) cluster[i] = static_cast<unsigned>(original);
    }
    return true;
}

bool rewrite_launch_arguments(CUfunction orig_func, LoadedFunction& loaded, CUdeviceptr trace_buf,
                              const PatchedImage& image, void** orig_kernel_params,
                              void** orig_extra, void*** out_kernel_params, void*** out_extra);

bool prepare_launch(ContextState& state, Launch& launch, TraceBuffer& buffer, CUfunction orig_func, bool known_kernel,
                    const std::string& exact_kernel_name, const std::string& source_digest,
                    void**& kernel_params, void**& extra, const CUlaunchConfig* config,
                    CUfunction* out_src_func = nullptr) {
    const auto src_func = resolve_context_function(orig_func, known_kernel);
    if (!src_func) return false;
    if (out_src_func) *out_src_func = *src_func;
    if (state.device_ordinal < 0) {
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cannot resolve launch device\n");
            return false;
        }
        state.device_ordinal = static_cast<int>(dev);
        state.device_uuid = format_device_uuid(dev);
        char name_buf[256] = {};
        if (cuDeviceGetName(name_buf, sizeof(name_buf), dev) == CUDA_SUCCESS) {
            state.device_name = name_buf;
        }
        int sms = 0;
        if (cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS && sms > 0) {
            state.sm_count = sms;
        }
        int mem_khz = 0;
        int bus_bits = 0;
        if (cuDeviceGetAttribute(&mem_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&bus_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev) == CUDA_SUCCESS &&
            mem_khz > 0 && bus_bits > 0) {
            // DDR effective bytes/sec = mem_clock_hz * (bus_bits / 8) * 2 -> GB/s = khz * bus_bits * 2 / (8 * 1e6).
            state.hw_peak_bw_gbs = static_cast<double>(mem_khz) * static_cast<double>(bus_bits) * 2.0 / 8.0e6;
        }
    }
    const auto& image = g_patched_images.at(source_digest);
    auto& loaded = state.functions[source_digest];
    if (!loaded.function) {
        if (!image_stride_matches(image, exact_kernel_name)) return false;
        if (cuModuleLoadData(&loaded.module, image.bytes.data()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleLoadData failed for %s\n", exact_kernel_name.c_str());
            return false;
        }
        if (cuModuleGetFunction(&loaded.function, loaded.module, exact_kernel_name.c_str()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleGetFunction failed for %s\n", exact_kernel_name.c_str());
            cuModuleUnload(loaded.module);
            loaded = {};
            return false;
        }
    }
    launch.patched_func = loaded.function;
    if (loaded.layout_owner != *src_func) {
        loaded.orig_param_count.reset();
        loaded.appended_param_offset.reset();
        loaded.layout_owner = *src_func;
    }
    auto& cluster = launch.cluster;
    if (!copy_func_attributes(*src_func, loaded.function, cluster)) return false;
    for (unsigned int i = 0; config && i < config->numAttrs; ++i) {
        const auto& attr = config->attrs[i];
        if (attr.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
            const auto& dim = attr.value.clusterDim;
            std::array<unsigned int, 3> configured{dim.x, dim.y, dim.z};
            if (configured == std::array<unsigned int, 3>{}) {
                continue;
            } else if (cluster[0] && cluster != configured) {
                std::fprintf(stderr, "[aiket_inject] launch and required function cluster dimensions disagree\n");
                return false;
            } else {
                cluster = configured;
                break;
            }
        } else {
            continue;
        }
    }
    const auto& grid = launch.grid;
    const auto& block = launch.block;
    uint64_t threads = uint64_t(block[0]) * block[1] * block[2];
    size_t needed = uint64_t(grid[0]) * grid[1] * grid[2] * ((threads + 31) / 32) * image.slab_bytes;
    if (!needed) return false;
    const size_t align = (image.slab_bytes > 0 && (image.slab_bytes & (image.slab_bytes - 1)) == 0)
                             ? image.slab_bytes : 1;
    if (needed > buffer.capacity || buffer.alignment < align) {
        if (buffer.raw_address && cuMemFree(buffer.raw_address) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] failed to release old trace buffer\n");
            return false;
        }
        buffer = {};
        const size_t alloc_bytes = needed + (align > 1 ? align - 1 : 0);
        if (cuMemAlloc(&buffer.raw_address, alloc_bytes) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuMemAlloc(%zu) failed\n", alloc_bytes);
            return false;
        }
        buffer.address = (align > 1)
                             ? ((buffer.raw_address + align - 1) & ~static_cast<CUdeviceptr>(align - 1))
                             : buffer.raw_address;
        buffer.capacity = needed;
        buffer.alignment = align;
    }
    launch.trace_buf = buffer.address;
    launch.active_image = &image;
    launch.last_trace_bytes = needed;
    if (g_pm_config.enabled && !state.pm_sampler) {
        state.pm_sampler = std::make_unique<aiket::PmSampler>();
        state.pm_sampler->init(state.device_ordinal, state.device_uuid, g_pm_config);
    }
    return rewrite_launch_arguments(*src_func, loaded, buffer.address, image, kernel_params, extra,
                                    &kernel_params, &extra);
}

bool rewrite_launch_arguments(CUfunction orig_func, LoadedFunction& loaded, CUdeviceptr trace_buf,
                              const PatchedImage& image, void** orig_kernel_params, void** orig_extra,
                              void*** out_kernel_params, void*** out_extra) {
    size_t orig_n = count_func_params(orig_func, loaded, image);
    if (orig_kernel_params != nullptr) {
        g_tl_buf_ptr = trace_buf;
        g_tl_params.resize(orig_n + 1);
        for (size_t i = 0; i < orig_n; ++i) {
            g_tl_params[i] = orig_kernel_params[i];
        }
        g_tl_params[orig_n] = &g_tl_buf_ptr;
        *out_kernel_params = g_tl_params.data();
        *out_extra = orig_extra;
        return true;
    }
    if (orig_extra != nullptr) {
        const void* orig_buf_ptr = nullptr;
        const size_t* orig_size_ptr = nullptr;
        size_t ptr_slot = 0;
        size_t size_slot = 0;
        bool has_ptr = false;
        bool has_size = false;
        size_t idx = 0;
        constexpr size_t kMaxExtraPairs = 64;
        while (idx < kMaxExtraPairs * 2 && orig_extra[idx] != CU_LAUNCH_PARAM_END) {
            void* key = orig_extra[idx];
            void* val = orig_extra[idx + 1];
            if (key == CU_LAUNCH_PARAM_BUFFER_POINTER) {
                orig_buf_ptr = val;
                ptr_slot = idx + 1;
                has_ptr = true;
            } else if (key == CU_LAUNCH_PARAM_BUFFER_SIZE) {
                orig_size_ptr = static_cast<const size_t*>(val);
                size_slot = idx + 1;
                has_size = true;
            }
            idx += 2;
        }
        if (orig_extra[idx] != CU_LAUNCH_PARAM_END || !has_ptr || !has_size || orig_size_ptr == nullptr) {
            std::fprintf(stderr, "[aiket_inject] unsupported extra launch array (missing buffer pointer/size)\n");
            return false;
        }
        size_t orig_size = *orig_size_ptr;
        if (orig_size > 0 && orig_buf_ptr == nullptr) {
            std::fprintf(stderr, "[aiket_inject] extra launch has non-zero size with null buffer pointer\n");
            return false;
        }
        if (!loaded.appended_param_offset) {
            size_t param_off = 0;
            size_t param_sz = 0;
            if (cuFuncGetParamInfo(loaded.function, orig_n, &param_off, &param_sz) == CUDA_SUCCESS &&
                param_sz == sizeof(CUdeviceptr)) {
                loaded.appended_param_offset = param_off;
            } else if (image.param_offset) {
                loaded.appended_param_offset = *image.param_offset;
            } else {
                loaded.appended_param_offset = (orig_size + 7ULL) & ~7ULL;
            }
        }
        size_t appended_offset = *loaded.appended_param_offset;
        size_t new_size = std::max(orig_size, appended_offset + sizeof(CUdeviceptr));
        g_tl_extra_buf.assign(new_size, 0);
        if (orig_size > 0) {
            std::memcpy(g_tl_extra_buf.data(), orig_buf_ptr, orig_size);
        }
        std::memcpy(g_tl_extra_buf.data() + appended_offset, &trace_buf, sizeof(CUdeviceptr));
        g_tl_extra_size = new_size;

        g_tl_extra_kv.assign(orig_extra, orig_extra + idx + 1);
        g_tl_extra_kv[ptr_slot] = g_tl_extra_buf.data();
        g_tl_extra_kv[size_slot] = &g_tl_extra_size;
        *out_kernel_params = nullptr;
        *out_extra = g_tl_extra_kv.data();
        return true;
    }
    if (orig_n == 0) {
        g_tl_buf_ptr = trace_buf;
        g_tl_params.assign(1, &g_tl_buf_ptr);
        *out_kernel_params = g_tl_params.data();
        *out_extra = nullptr;
        return true;
    }
    return false;
}

void flush_context_locked(ContextState& state) {
    if (!state.dirty || state.submitting.count(state.last.trace_buf)) return;
    const Launch& launch = state.last;
    uint64_t host_sync_mono_ns = monotonic_now_ns();
    uint64_t host_sync_real_ns = realtime_now_ns();
    std::vector<uint8_t> host(launch.last_trace_bytes);
    InternalCall internal;
    std::string pm_json;
    const bool has_pm = state.pm_sampler && state.pm_sampler->stop_and_serialize(pm_json, state.launch_generation);
    CUresult st = cuMemcpyDtoH(host.data(), launch.trace_buf, launch.last_trace_bytes);
    if (st != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cuMemcpyDtoH failed (%d)\n", static_cast<int>(st));
        return;
    }
    const std::string& resolved = g_locked_kernel.empty() ? g_target_kernel : g_locked_kernel;
    int rank_val = -1;
    bool has_rank = detect_rank_from_env(rank_val);
    long pid_val = static_cast<long>(getpid());
    std::string host_name = current_hostname();

    const auto& image = *launch.active_image;
    std::ostringstream meta_ss;
    meta_ss << "{\n"
            << "  \"kernel\": \"" << json_escape(resolved) << "\",\n"
            << "  \"grid\": [" << launch.grid[0] << ", " << launch.grid[1] << ", " << launch.grid[2] << "],\n"
            << "  \"block\": [" << launch.block[0] << ", " << launch.block[1] << ", " << launch.block[2] << "],\n"
            << "  \"slab_bytes\": " << image.slab_bytes << ",\n"
            << "  \"trace_bytes\": " << launch.last_trace_bytes << ",\n"
            << "  \"launch_count\": " << state.launch_generation << ",\n"
            << "  \"pid\": " << pid_val << ",\n"
            << "  \"device\": " << state.device_ordinal << ",\n"
            << "  \"device_uuid\": \"" << json_escape(state.device_uuid) << "\",\n";
    if (!state.device_name.empty()) {
        meta_ss << "  \"device_name\": \"" << json_escape(state.device_name) << "\",\n";
    }
    if (state.sm_count > 0) {
        meta_ss << "  \"sm_count\": " << state.sm_count << ",\n";
    }
    if (state.hw_peak_bw_gbs > 0.0) {
        char bw_buf[32];
        std::snprintf(bw_buf, sizeof(bw_buf), "%.1f", state.hw_peak_bw_gbs);
        meta_ss << "  \"hw_peak_bw_gbs\": " << bw_buf << ",\n";
    }
    meta_ss << "  \"rank\": ";
    if (has_rank) {
        meta_ss << rank_val;
    } else {
        meta_ss << "null";
    }
    if (launch.cluster[0] && launch.cluster[1] && launch.cluster[2]) {
        meta_ss << ",\n  \"cluster\": [" << launch.cluster[0] << ", " << launch.cluster[1]
                << ", " << launch.cluster[2] << "]";
    } else {
        // No concrete cluster dimensions belong to this capture.
    }
    meta_ss << ",\n"
            << "  \"hostname\": \"" << json_escape(host_name) << "\",\n"
            << "  \"host_launch_monotonic_ns\": " << launch.host_launch_mono_ns << ",\n"
            << "  \"host_sync_monotonic_ns\": " << host_sync_mono_ns << ",\n"
            << "  \"host_launch_realtime_ns\": " << launch.host_launch_real_ns << ",\n"
            << "  \"host_sync_realtime_ns\": " << host_sync_real_ns << "\n"
            << "}\n";
    std::string meta_json = meta_ss.str();

    std::vector<std::pair<std::string, std::string>> outputs;
    std::vector<std::string> pm_outputs;
    std::vector<std::string> stale_pm_outputs;
    if (!g_trace_dir.empty()) {
        std::ostringstream tag;
        tag << "r" << (has_rank ? std::to_string(rank_val) : "u")
            << "_d" << state.device_ordinal << "_p" << pid_val;
        outputs.emplace_back(g_trace_dir + "/trace_" + tag.str() + ".bin",
                             g_trace_dir + "/launch_" + tag.str() + ".json");
        const std::string rank_pm = g_trace_dir + "/pm_" + tag.str() + ".json";
        if (has_pm) pm_outputs.push_back(rank_pm);
        else if (g_pm_config.enabled) stale_pm_outputs.push_back(rank_pm);
    }
    if (!g_trace_out.empty()) outputs.emplace_back(g_trace_out, g_meta_out);
    if (has_pm && !g_pm_out.empty()) pm_outputs.push_back(g_pm_out);
    else if (g_pm_config.enabled && !g_pm_out.empty()) stale_pm_outputs.push_back(g_pm_out);
    for (const auto& stale_pm : stale_pm_outputs) {
        (void)unlink(stale_pm.c_str());
    }
    if (outputs.empty()) {
        std::fprintf(stderr, "[aiket_inject] no trace destination configured\n");
        return;
    }
    // Invalidate both rank and root pairs before the first staging write can fail.
    for (const auto& [trace, metadata] : outputs) {
        if (!metadata.empty() && unlink(metadata.c_str()) != 0 && errno != ENOENT) {
            std::fprintf(stderr, "[aiket_inject] cannot invalidate metadata %s\n", metadata.c_str());
            return;
        }
    }
    const std::string suffix = ".tmp." + std::to_string(pid_val);
    for (const auto& [trace, metadata] : outputs) {
        const std::string temp = trace + suffix;
        if (!write_file_bytes(temp, host.data(), host.size()) || std::rename(temp.c_str(), trace.c_str()) != 0) {
            std::remove(temp.c_str());
            std::fprintf(stderr, "[aiket_inject] cannot publish trace %s\n", trace.c_str());
            return;
        }
    }
    if (g_auto_splice && g_published_cache_base != image.cache_base) {
        if ((!g_patched_cubin_out.empty() && !copy_file_exact(image.cache_base + ".cubin", g_patched_cubin_out)) ||
            (!g_patched_meta_out.empty() && !copy_file_exact(image.cache_base + ".json", g_patched_meta_out))) {
            std::fprintf(stderr, "[aiket_inject] failed to publish cached cubin/metadata for %s\n", resolved.c_str());
            return;
        }
        g_published_cache_base = image.cache_base;
    }
    for (const auto& [trace, metadata] : outputs) {
        if (metadata.empty()) continue;
        const std::string temp = metadata + suffix;
        if (!write_file_bytes(temp, reinterpret_cast<const uint8_t*>(meta_json.data()), meta_json.size()) ||
            std::rename(temp.c_str(), metadata.c_str()) != 0) {
            std::remove(temp.c_str());
            std::fprintf(stderr, "[aiket_inject] cannot publish metadata %s\n", metadata.c_str());
            return;
        }
    }
    if (has_pm) {
        for (const auto& pm_path : pm_outputs) {
            const std::string temp = pm_path + suffix;
            if (!write_file_bytes(temp, reinterpret_cast<const uint8_t*>(pm_json.data()), pm_json.size()) ||
                std::rename(temp.c_str(), pm_path.c_str()) != 0) {
                std::remove(temp.c_str());
                std::fprintf(stderr, "[aiket_inject] cannot publish PM samples %s\n", pm_path.c_str());
            }
        }
    }
    state.dirty = false;
}

void invalidate_context_caches_locked(CUcontext ctx) {
    auto ctx_it = g_contexts.find(ctx);
    if (ctx_it != g_contexts.end()) {
        for (auto& entry : ctx_it->second.functions) {
            entry.second.layout_owner = nullptr;
        }
    }
}

template<typename Map, typename Value>
void erase_value(Map& map, Value value) {
    for (auto it = map.begin(); it != map.end();) {
        if (it->second == value) it = map.erase(it);
        else ++it;
    }
}

void forget_cubin(CUcontext ctx, ModuleIdentities& state, uint32_t id) {
    record_unload({ctx, id, nullptr});
    state.cubins.erase(id);
    for (auto it = state.modules.begin(); it != state.modules.end();) {
        if (it->second == id) {
            record_unload({ctx, id, it->first});
            erase_value(state.function_modules, it->first);
            it = state.modules.erase(it);
        } else {
            ++it;
        }
    }
#if CUDA_VERSION >= 12000
    for (auto it = state.libraries.begin(); it != state.libraries.end();) {
        if (it->second == id) {
            erase_value(state.function_libraries, it->first);
            it = state.libraries.erase(it);
        } else {
            ++it;
        }
    }
#endif
    state.matches.clear();
    invalidate_context_caches_locked(ctx);
}

constexpr CUpti_CallbackId load_callbacks[] = {
    CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData,
    CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary,
    CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,
    CUPTI_DRIVER_TRACE_CBID_cuFuncGetAttribute, CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute,
    CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig, CUPTI_DRIVER_TRACE_CBID_cuFuncSetSharedMemConfig,
    CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessor,
    CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
    CUPTI_DRIVER_TRACE_CBID_cuOccupancyAvailableDynamicSMemPerBlock,
#if CUDA_VERSION >= 11080
    CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxPotentialClusterSize,
    CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveClusters,
#endif
#if CUDA_VERSION >= 12040
    CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunctionCount, CUPTI_DRIVER_TRACE_CBID_cuModuleEnumerateFunctions,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernelCount, CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels,
#endif
#if CUDA_VERSION >= 12000
    CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetManaged,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetUnifiedFunction,
    CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction,
    CUPTI_DRIVER_TRACE_CBID_cuKernelGetAttribute, CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute,
    CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig,
#endif
};

void record_load(CUpti_CallbackId cbid, const CUpti_CallbackData& cb) {
    if (cb.callbackSite == CUPTI_API_ENTER) {
        std::lock_guard<std::mutex> lock(g_mutex);
        pending_loads.emplace_back();
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    // Move the stable list node out of the thread-local stack; unregister it before unlocking.
    std::list<PendingLoad> completed;
    completed.splice(completed.end(), pending_loads, std::prev(pending_loads.end()));
    const auto& frame = completed.front();
    if (*static_cast<const CUresult*>(cb.functionReturnValue) != CUDA_SUCCESS) return;
    const void* params = cb.functionParams;
    const auto& events = frame.events;
    CUfunction const* functions = nullptr;
    unsigned function_count = 0;
    CUmodule module = nullptr;
#if CUDA_VERSION >= 12000
    CUlibrary library = nullptr;
    CUkernel const* kernels = nullptr;
    unsigned kernel_count = 0;
    auto bind_kernel_owner = [&](CUkernel kernel) -> bool {
        auto owner = g_kernel_libraries.find(kernel);
        if (owner == g_kernel_libraries.end()) return false;
        library = owner->second;
        return true;
    };
#endif
    auto bind_func_owner = [&](CUfunction fn) {
        if (!fn) return;
#if CUDA_VERSION >= 12000
        if (bind_kernel_owner(reinterpret_cast<CUkernel>(fn))) return;
#endif
        auto ctx_it = g_identities.find(cb.context);
        if (ctx_it == g_identities.end()) return;
        if (auto mod_it = ctx_it->second.function_modules.find(fn); mod_it != ctx_it->second.function_modules.end()) {
            module = mod_it->second;
        }
#if CUDA_VERSION >= 12000
        else if (auto lib_it = ctx_it->second.function_libraries.find(fn);
                 lib_it != ctx_it->second.function_libraries.end()) {
            library = lib_it->second;
        }
#endif
    };
    switch (cbid) {
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoad: module = *static_cast<const cuModuleLoad_params*>(params)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData: module = *static_cast<const cuModuleLoadData_params*>(params)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx: module = *static_cast<const cuModuleLoadDataEx_params*>(params)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary: module = *static_cast<const cuModuleLoadFatBinary_params*>(params)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction: {
            const auto& p = *static_cast<const cuModuleGetFunction_params*>(params);
            module = p.hmod;
            functions = p.hfunc;
            function_count = 1;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuFuncGetAttribute:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuFuncGetAttribute_params*>(params)->hfunc);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuFuncSetAttribute_params*>(params)->hfunc);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuFuncSetCacheConfig_params*>(params)->hfunc);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuFuncSetSharedMemConfig:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuFuncSetSharedMemConfig_params*>(params)->hfunc);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessor:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuOccupancyMaxActiveBlocksPerMultiprocessor_params*>(params)->func);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_params*>(params)->func);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuOccupancyAvailableDynamicSMemPerBlock:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuOccupancyAvailableDynamicSMemPerBlock_params*>(params)->func);
            break;
#if CUDA_VERSION >= 11080
        case CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxPotentialClusterSize:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuOccupancyMaxPotentialClusterSize_params*>(params)->func);
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveClusters:
            if (events.empty()) return;
            bind_func_owner(static_cast<const cuOccupancyMaxActiveClusters_params*>(params)->func);
            break;
#endif
#if CUDA_VERSION >= 12040
        case CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunctionCount: module = static_cast<const cuModuleGetFunctionCount_params*>(params)->mod; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleEnumerateFunctions: {
            const auto& p = *static_cast<const cuModuleEnumerateFunctions_params*>(params);
            module = p.mod;
            functions = p.functions;
            function_count = p.numFunctions;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernelCount: library = static_cast<const cuLibraryGetKernelCount_params*>(params)->lib; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels: {
            const auto& p = *static_cast<const cuLibraryEnumerateKernels_params*>(params);
            library = p.lib;
            kernels = p.kernels;
            InternalCall internal;
            unsigned actual = 0;
            kernel_count = cuLibraryGetKernelCount(&actual, library) == CUDA_SUCCESS ?
                           std::min(p.numKernels, actual) : 0;
            break;
        }
#endif
#if CUDA_VERSION >= 12000
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData: library = *static_cast<const cuLibraryLoadData_params*>(params)->library; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile: library = *static_cast<const cuLibraryLoadFromFile_params*>(params)->library; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule: {
            const auto& p = *static_cast<const cuLibraryGetModule_params*>(params);
            library = p.library;
            module = *p.pMod;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel: {
            const auto& p = *static_cast<const cuLibraryGetKernel_params*>(params);
            library = p.library;
            kernels = p.pKernel;
            kernel_count = 1;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal:
            if (events.empty()) return;
            library = static_cast<const cuLibraryGetGlobal_params*>(params)->library;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetManaged:
            if (events.empty()) return;
            library = static_cast<const cuLibraryGetManaged_params*>(params)->library;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetUnifiedFunction:
            if (events.empty()) return;
            library = static_cast<const cuLibraryGetUnifiedFunction_params*>(params)->library;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction: {
            const auto& p = *static_cast<const cuKernelGetFunction_params*>(params);
            if (!bind_kernel_owner(p.kernel)) return;
            functions = p.pFunc;
            function_count = 1;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuKernelGetAttribute:
            if (events.empty() || !bind_kernel_owner(static_cast<const cuKernelGetAttribute_params*>(params)->kernel)) return;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute:
            if (events.empty() || !bind_kernel_owner(static_cast<const cuKernelSetAttribute_params*>(params)->kernel)) return;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig:
            if (events.empty() || !bind_kernel_owner(static_cast<const cuKernelSetCacheConfig_params*>(params)->kernel)) return;
            break;
#endif
        default: return;
    }
    if (frame.invalidated(cb.context, std::nullopt, module)) return;
#if CUDA_VERSION >= 12000
    if (frame.library_unloaded(library)) return;
#endif
    for (const auto& event : events) {
        if (event.context == cb.context && frame.invalidated(event.context, event.id, module)) return;
    }
    for (unsigned i = 0; i < function_count; ++i) {
        if (!functions[i]) continue;
        if (module) g_identities[cb.context].function_modules[functions[i]] = module;
#if CUDA_VERSION >= 12000
        else g_identities[cb.context].function_libraries[functions[i]] = library;
#endif
    }
#if CUDA_VERSION >= 12000
    for (unsigned i = 0; i < kernel_count; ++i) {
        if (kernels[i]) g_kernel_libraries[kernels[i]] = library;
    }
#endif
    std::unordered_map<CUcontext, unsigned> counts;
    for (const auto& event : events) ++counts[event.context];
    for (const auto& event : events) {
        if (counts[event.context] != 1 || frame.invalidated(event.context, event.id, module)) continue;
        auto& state = g_identities[event.context];
#if CUDA_VERSION >= 12000
        if (library) state.libraries[library] = event.id;
#endif
        if (module && (event.context == cb.context || (!cb.context && events.size() == 1))) {
            state.modules[module] = event.id;
        }
    }
#if CUDA_VERSION >= 12000
    if (library && module && counts[cb.context] <= 1) {
        auto& state = g_identities[cb.context];
        auto image = state.libraries.find(library);
        if (image != state.libraries.end()) state.modules[module] = image->second;
    }
#endif
}

void record_resource(CUpti_CallbackId cbid, const CUpti_ResourceData& res) {
    if (cbid == CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING) {
        if (g_overview_only) {
            aiket::ActivityOverview::instance().flush();
            return;
        }
        // Covers explicit destroy and actual primary-context release/reset, even from another current context.
        std::unique_ptr<aiket::PmSampler> pm;
        std::shared_ptr<aiket::PcSampler> pc;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            record_unload({res.context, std::nullopt, nullptr});
            g_identities.erase(res.context);
            erase_value(primary_contexts, res.context);
            auto ctx_it = g_contexts.find(res.context);
            if (ctx_it != g_contexts.end()) {
                pm = std::move(ctx_it->second.pm_sampler);
                pc = std::move(ctx_it->second.pc_sampler);
                g_contexts.erase(ctx_it);
            }
        }
        if (pm || pc) {
            InternalCall internal;
            if (pm) pm->shutdown();
            if (pc) pc->shutdown();
        }
        return;
    }
    const auto& mod = *static_cast<const CUpti_ModuleResourceData*>(res.resourceDescriptor);
    if (cbid == CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING) {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto ctx = g_identities.find(res.context);
        if (ctx != g_identities.end()) {
            forget_cubin(res.context, ctx->second, mod.moduleId);
        } else {
            record_unload({res.context, mod.moduleId, nullptr});
        }
        return;
    }
    if (!pending_loads.empty()) pending_loads.back().events.push_back({res.context, mod.moduleId});
    const auto* bytes = reinterpret_cast<const uint8_t*>(mod.pCubin);
    if (!bytes) return;
    CapturedCubin image;
    try {
        aiket::CubinView elf({reinterpret_cast<const char*>(bytes), mod.cubinSize});
        for (const auto& name : elf.target_symbols(g_target_kernel, g_match_substr)) {
            std::string digest;
            if (g_auto_splice || !g_target_kernel_sha256.empty()) {
                auto stream = elf.kernel_identity_stream(name);
                if (stream) digest = aiket::sha256(reinterpret_cast<const uint8_t*>(stream->data()), stream->size());
            }
            image.kernel_digests.emplace(name, std::move(digest));
        }
    } catch (const std::out_of_range&) {
        std::fprintf(stderr, "[aiket_inject] malformed module ELF (id %u); skipping identity\n", mod.moduleId);
        return;
    }
    if (image.kernel_digests.empty()) return;
    image.sha256 = aiket::sha256(bytes, mod.cubinSize);
    if (g_auto_splice) image.bytes.assign(bytes, bytes + mod.cubinSize);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!pending_loads.empty() && pending_loads.back().invalidated(res.context, mod.moduleId, nullptr)) return;
    g_identities[res.context].cubins[mod.moduleId] = std::move(image);
}

bool can_record_stream(CUstream stream) {
    CUstreamCaptureStatus status;
    if (cuStreamIsCapturing(stream, &status) != CUDA_SUCCESS || status != CU_STREAM_CAPTURE_STATUS_NONE) {
        std::fprintf(stderr, "[aiket_inject] cannot instrument a capturing or unqueryable stream\n");
        return false;
    }
    return true;
}

bool begin_capture(const CUpti_CallbackData& cb, ContextState& state, Launch launch,
                   CUgraphExec exec = nullptr, bool record_capture = true) {
    if (pending_launch || state.submitting.count(launch.trace_buf)) {
        std::fprintf(stderr, "[aiket_inject] overlapping launch submission; skipping capture\n");
        return false;
    }
    if (!record_capture) {
        state.submitting.insert(launch.trace_buf);
        pending_launch = PendingLaunch{cb.context, cb.correlationId, launch, exec, true};
        return true;
    }
    if (state.last.trace_buf == launch.trace_buf) state.dirty = false;
    if (state.pm_sampler) (void)state.pm_sampler->start();
    CUresult status = cuMemsetD8Async(launch.trace_buf, 0, launch.last_trace_bytes, launch.stream.first);
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] trace buffer zeroing failed (%d)\n", int(status));
        return false;
    }
    launch.host_launch_mono_ns = monotonic_now_ns();
    launch.host_launch_real_ns = realtime_now_ns();
    state.submitting.insert(launch.trace_buf);
    pending_launch = PendingLaunch{cb.context, cb.correlationId, launch, exec, false};
    return true;
}

void finish_capture(bool success) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto pending = *pending_launch;
    pending_launch.reset();
    auto ctx = g_contexts.find(pending.context);
    if (ctx == g_contexts.end()) return;
    auto& state = ctx->second;
    state.submitting.erase(pending.launch.trace_buf);
    if (pending.exec) {
        auto graph = state.graphs.find(pending.exec);
        if (graph == state.graphs.end()) return;
        InternalCall internal;
        // Even a failed replay can leave its preceding clear queued on this stream.
        if (cuEventRecord(graph->second.completion, pending.launch.stream.first) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cannot track graph completion; retaining buffer until teardown\n");
            graph->second.defer_free = true;
            return;
        }
        if (!graph->second.enabled) return;
    }
    if (!success || pending.skipped) return;
    state.last = pending.launch;
    ++state.launch_generation;
    state.dirty = true;
}

bool publish_json_exclusive(const std::string& dest, const std::string& payload) {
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

void finish_pcsamp_launch(bool success) {
    const auto pending = *pending_pcsamp;
    pending_pcsamp.reset();
    std::shared_ptr<aiket::PcSampler> sampler;
    int device_ordinal = -1;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto ctx = g_contexts.find(pending.context);
        if (ctx == g_contexts.end() || !ctx->second.pc_sampler) return;
        sampler = ctx->second.pc_sampler;
        device_ordinal = ctx->second.device_ordinal;
    }
    // Synchronize and drain OUTSIDE g_mutex to avoid deadlocks with concurrent CUDA threads.
    InternalCall internal;
    bool launch_ok = success;
    if (launch_ok) {
        const CUresult sync_st = cuStreamSynchronize(pending.stream);
        if (sync_st != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_pcsamp] cuStreamSynchronize failed (%d); discarding sample\n", int(sync_st));
            launch_ok = false;
        }
    }
    std::string json;
    if (!sampler->end_launch_and_drain(launch_ok, pending.kernel, json) || json.empty()) return;
    int rank_val = -1;
    const bool has_rank = detect_rank_from_env(rank_val);
    if (!g_trace_dir.empty()) {
        std::ostringstream tag;
        tag << "r" << (has_rank ? std::to_string(rank_val) : "u")
            << "_d" << device_ordinal << "_p" << static_cast<long>(getpid());
        const std::string rank_path = g_trace_dir + "/pcsamp_" + tag.str() + ".json";
        if (!publish_json_exclusive(rank_path, json)) {
            std::fprintf(stderr, "[aiket_pcsamp] cannot publish %s\n", rank_path.c_str());
        }
    }
    // In multi-rank runs, only rank 0 (or non-ranked single-process runs) writes the shared root pcsamp.json.
    if (!g_pcsamp_out.empty() && (!has_rank || rank_val == 0)) {
        if (!publish_json_exclusive(g_pcsamp_out, json)) {
            std::fprintf(stderr, "[aiket_pcsamp] cannot publish %s\n", g_pcsamp_out.c_str());
        }
    }
}

void intercept_launch_entry(const CUpti_CallbackData& cb, CUfunction& function,
                            std::array<unsigned, 3> grid, std::array<unsigned, 3> block,
                            void**& params, void**& extra, StreamKey stream, const CUlaunchConfig* config = nullptr) {
    std::unique_lock<std::mutex> lock(g_mutex);
    const bool known_kernel = is_known_kernel_locked(function);
    if (known_kernel && stream.first != CU_STREAM_LEGACY && stream.first != CU_STREAM_PER_THREAD) {
        InternalCall internal;
        CUcontext stream_ctx = nullptr;
        if (cuStreamGetCtx(stream.first, &stream_ctx) != CUDA_SUCCESS || stream_ctx != cb.context) {
            std::fprintf(stderr, "[aiket_inject] stream context disagrees with current context; skipping swap\n");
            return;
        }
    }
    std::string kernel, digest;
    if (!is_target_function_locked(lock, cb.context, function, cb.symbolName, kernel, digest)) return;
    InternalCall internal;
    if (!can_record_stream(stream.first)) return;
    if (g_pcsamp_only) {
        auto& state = g_contexts[cb.context];
        if (state.device_ordinal < 0) {
            CUdevice dev = 0;
            if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
                state.device_ordinal = static_cast<int>(dev);
            }
        }
        int rank_val = -1;
        const bool has_rank = detect_rank_from_env(rank_val);
        if (!state.pc_sampler) {
            state.pc_sampler = std::make_shared<aiket::PcSampler>();
            state.pc_sampler->init(cb.context, state.device_ordinal, g_pcsamp_config, has_rank, rank_val);
        }
        const uint64_t launch_idx = state.target_launches_seen++;
        if (launch_idx < g_skip_launches) return;
        auto sampler = state.pc_sampler;
        lock.unlock();
        if (sampler->begin_launch(kernel)) {
            pending_pcsamp = PendingPcSamp{cb.context, cb.correlationId, stream.first, kernel};
        }
        return;
    }
    if (g_source_recorder && (block[0] * block[1] * block[2]) % 32) {
        std::fprintf(stderr, "[aiket_inject] source recording requires whole warps\n");
        return;
    }
    auto& state = g_contexts[cb.context];
    auto& buffers = state.stream_buffers[stream];
    auto available = std::find_if(buffers.begin(), buffers.end(), [&](const TraceBuffer& buffer) {
        return !state.submitting.count(buffer.address) && (!state.dirty || state.last.trace_buf != buffer.address);
    });
    if (available == buffers.end()) {
        std::fprintf(stderr, "[aiket_inject] concurrent submissions to one stream; skipping swap\n");
        return;
    }
    Launch launch;
    launch.grid = grid;
    launch.block = block;
    launch.stream = stream;
    void** rewritten = params;
    void** packed = extra;
    if (!prepare_launch(state, launch, *available, function, known_kernel, kernel, digest, rewritten, packed, config))
        return;
    // Let skipped warmup launches finish one-time splicing, module load, buffer alloc, and PM init
    // before running the original uninstrumented kernel.
    if (state.target_launches_seen++ < g_skip_launches) return;
    if (launch.cluster == std::array<unsigned, 3>{}) launch.cluster = {1, 1, 1};
    if (!begin_capture(cb, state, launch)) return;
    function = launch.patched_func;
    params = rewritten;
    extra = packed;
}

// Patch only the executable. Templates, clones and other instantiations never
// inherit the appended pointer, and direct-launch buffers cannot alias it.
void instrument_graph(CUcontext ctx, CUgraph graph, CUgraphExec exec, unsigned long long flags) {
    if (g_source_recorder || g_pcsamp_only) return;
    size_t count = 0;
    if (cuGraphGetNodes(graph, nullptr, &count) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cannot enumerate graph nodes\n");
        return;
    }
    std::vector<CUgraphNode> nodes(count);
    if (cuGraphGetNodes(graph, nodes.data(), &count) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cannot read graph nodes\n");
        return;
    }
    std::unique_lock<std::mutex> lock(g_mutex);
    CUgraphNode target = nullptr;
    CUDA_KERNEL_NODE_PARAMS params{};
    std::string kernel, digest;
    for (CUgraphNode node : nodes) {
        CUgraphNodeType type;
        if (cuGraphNodeGetType(node, &type) != CUDA_SUCCESS || type == CU_GRAPH_NODE_TYPE_GRAPH) {
            std::fprintf(stderr, "[aiket_inject] cannot track nested or unresolved graph nodes\n");
            return;
        }
        if (type != CU_GRAPH_NODE_TYPE_KERNEL) continue;
        CUDA_KERNEL_NODE_PARAMS candidate{};
        if (cuGraphKernelNodeGetParams(node, &candidate) != CUDA_SUCCESS || !candidate.func) {
            std::fprintf(stderr, "[aiket_inject] graph kernel requires a resolved CUfunction\n");
            return;
        }
        std::string name, source;
        bool lookup_failed = false;
        const bool matches = is_target_function_locked(lock, ctx, candidate.func, nullptr, name, source, &lookup_failed);
        if (lookup_failed) {
            std::fprintf(stderr, "[aiket_inject] cannot resolve graph kernel name; skipping graph\n");
            return;
        }
        if (!matches) continue;
        if (target || !ctx || (flags & CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH)) {
            std::fprintf(stderr, "[aiket_inject] graph capture requires one target and a host launch context\n");
            return;
        }
        target = node;
        params = candidate;
        kernel = name;
        digest = source;
    }
    if (!target) return;
    InternalCall internal;
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
    CUkernelNodeAttrValue value{};
    if (cuGraphKernelNodeGetAttribute(target, CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE,
                                      &value) != CUDA_SUCCESS || value.deviceUpdatableKernelNode.deviceUpdatable) {
        std::fprintf(stderr, "[aiket_inject] graph capture requires a verified fixed grid\n");
        return;
    }
#endif
    auto& state = g_contexts[ctx];
    GraphCapture capture{};
    capture.node = target;
    capture.original = params;
    auto& launch = capture.launch;
    launch.grid = {params.gridDimX, params.gridDimY, params.gridDimZ};
    launch.block = {params.blockDimX, params.blockDimY, params.blockDimZ};
    TraceBuffer buffer;
    CUfunction src_func = nullptr;
    bool prepared = prepare_launch(state, launch, buffer, params.func, is_known_kernel_locked(params.func),
                                   kernel, digest, params.kernelParams, params.extra, nullptr, &src_func);
    capture.trace_buf_alloc = buffer.raw_address;
    // The source graph owns the pointers returned by GetParams. Save the actual
    // argument bytes now so a template edit cannot change the rollback launch.
    if (prepared && capture.original.kernelParams) {
        const size_t count = *state.functions.at(digest).orig_param_count;
        for (size_t i = 0; i < count; ++i) {
            size_t offset, size;
            if (cuFuncGetParamInfo(src_func, i, &offset, &size) != CUDA_SUCCESS) {
                prepared = false;
                break;
            }
            capture.argument_offsets.push_back(offset);
            capture.arguments.resize(offset + size);
            std::memcpy(capture.arguments.data() + offset, capture.original.kernelParams[i], size);
        }
    } else if (prepared && capture.original.extra) {
        // rewrite_launch_arguments already validated and copied the packed buffer.
        void** extra = capture.original.extra;
        while (*extra != CU_LAUNCH_PARAM_BUFFER_SIZE) extra += 2;
        size_t size = *static_cast<const size_t*>(extra[1]);
        capture.arguments.assign(g_tl_extra_buf.begin(), g_tl_extra_buf.begin() + size);
    }
    capture.original.kernelParams = nullptr;
    capture.original.extra = nullptr;
    params.func = launch.patched_func;
    if (!prepared || cuEventCreate(&capture.completion, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        cuGraphExecKernelNodeSetParams(exec, target, &params) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cannot instrument graph executable\n");
        if (capture.completion && cuEventDestroy(capture.completion) != CUDA_SUCCESS)
            std::fprintf(stderr, "[aiket_inject] cannot release graph event\n");
        if (buffer.raw_address && cuMemFree(buffer.raw_address) != CUDA_SUCCESS)
            std::fprintf(stderr, "[aiket_inject] cannot release unused graph buffer\n");
        return;
    }
    state.graphs.emplace(exec, std::move(capture));
}

void launch_graph(const CUpti_CallbackData& cb, CUgraphExec& exec, StreamKey stream) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto context = g_contexts.find(cb.context);
    if (context == g_contexts.end()) return;
    auto& state = context->second;
    auto graph = state.graphs.find(exec);
    if (graph == state.graphs.end() || !graph->second.enabled) return;
    InternalCall internal;
    auto& capture = graph->second;
    auto& launch = capture.launch;
    if (!can_record_stream(stream.first)) {
        // A captured replay can copy the pointer into another graph.
        capture.defer_free = true;
    }
    // The external clear is not part of the executable's implicit replay order.
    const auto src_func = capture.defer_free ? std::nullopt :
        resolve_context_function(capture.original.func, is_known_kernel_locked(capture.original.func));
    if (src_func && copy_func_attributes(*src_func, launch.patched_func, launch.cluster) &&
        (!launch.stream.first || launch.stream == stream ||
         cuStreamWaitEvent(stream.first, capture.completion, 0) == CUDA_SUCCESS)) {
        launch.stream = stream;
        const bool record = (state.target_launches_seen++ >= g_skip_launches);
        if (begin_capture(cb, state, launch, exec, record)) return;
    }

    auto original = capture.original;
    size_t size = capture.arguments.size();
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, capture.arguments.data(),
                     CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    std::vector<void*> params;
    for (size_t offset : capture.argument_offsets) params.push_back(capture.arguments.data() + offset);
    if (!params.empty()) original.kernelParams = params.data();
    else if (size) original.extra = extra;
    if (cuGraphExecKernelNodeSetParams(exec, capture.node, &original) == CUDA_SUCCESS) {
        capture.enabled = false;
        std::fprintf(stderr, "[aiket_inject] graph instrumentation disabled; original node reinstated\n");
    } else {
        // The application may already have removed the source node.
        std::fprintf(stderr, "[aiket_inject] cannot reinstate original graph node; refusing replay\n");
        exec = nullptr;
    }
}

void retire_graph(CUgraphExec exec, bool destroyed, CUgraphNode changed = nullptr) {
    std::unique_lock<std::mutex> lock(g_mutex);
    for (auto& [ctx, state] : g_contexts) {
        auto graph = state.graphs.find(exec);
        if (graph == state.graphs.end()) continue;
        if (changed && changed != graph->second.node) return;
        if (!destroyed) {
            // An update may leave the instrumented node in place without further events.
            if (state.last.trace_buf == graph->second.launch.trace_buf) state.dirty = false;
            graph->second.enabled = false;
            graph->second.defer_free = true;
            std::fprintf(stderr, "[aiket_inject] graph updated; capture disabled until re-instantiation\n");
            return;
        }
        const CUcontext owner = ctx;
        const auto buffer = graph->second.launch.trace_buf;
        const auto alloc_ptr = graph->second.trace_buf_alloc;
        const auto event = graph->second.completion;
        bool retain = graph->second.defer_free || state.submitting.count(buffer);
        state.graphs.erase(graph);
        lock.unlock();

        InternalCall internal;
        if (cuCtxPushCurrent(owner) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] graph resources retained until context teardown\n");
            return;
        }
        // Leave busy buffers and their events to CUDA context teardown.
        const auto ready = retain ? CUDA_ERROR_NOT_READY : cuEventQuery(event);
        if (ready == CUDA_SUCCESS) {
            if (cuEventDestroy(event) != CUDA_SUCCESS)
                std::fprintf(stderr, "[aiket_inject] failed to release graph event\n");
            lock.lock();
            auto context = g_contexts.find(owner);
            if (context != g_contexts.end()) {
                auto& current = context->second;
                if (current.last.trace_buf == buffer) flush_context_locked(current);
                retain = current.dirty && current.last.trace_buf == buffer;
            } else {
                retain = true;
            }
            lock.unlock();
            if (!retain && alloc_ptr && cuMemFree(alloc_ptr) != CUDA_SUCCESS)
                std::fprintf(stderr, "[aiket_inject] failed to free graph buffer\n");
        } else if (ready != CUDA_ERROR_NOT_READY) {
            std::fprintf(stderr, "[aiket_inject] graph event query failed (%d); retaining until teardown\n", int(ready));
        }
        CUcontext popped;
        if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS)
            std::fprintf(stderr, "[aiket_inject] failed to pop graph context\n");
        return;
    }
}

void flush_before_destroy(CUcontext ctx, std::unique_lock<std::mutex>& lock) {
    auto found = g_contexts.find(ctx);
    if (found == g_contexts.end() || !found->second.dirty) return;
    const auto generation = found->second.launch_generation;
    lock.unlock();
    InternalCall internal;
    if (cuCtxPushCurrent(ctx) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cannot enter context for final flush\n");
        return;
    }
    if (cuCtxSynchronize() == CUDA_SUCCESS) {
        lock.lock();
        found = g_contexts.find(ctx);
        if (found != g_contexts.end() && found->second.launch_generation == generation)
            flush_context_locked(found->second);
        lock.unlock();
    } else {
        std::fprintf(stderr, "[aiket_inject] final context synchronization failed\n");
    }
    CUcontext popped;
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS)
        std::fprintf(stderr, "[aiket_inject] failed to pop capture context\n");
}

void CUPTIAPI cupti_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                             CUpti_CallbackId cbid, const void* cbdata_raw) {
    if (g_in_internal_call) {
        return;
    }

    if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
        record_resource(cbid, *static_cast<const CUpti_ResourceData*>(cbdata_raw));
        return;
    }

    if (domain != CUPTI_CB_DOMAIN_DRIVER_API) {
        return;
    }
    const auto* cb = static_cast<const CUpti_CallbackData*>(cbdata_raw);
    if (cb == nullptr) {
        return;
    }
    if (g_debug) {
        std::fprintf(stderr, "[aiket_inject] cbid=%u site=%d\n",
                     static_cast<unsigned>(cbid), static_cast<int>(cb->callbackSite));
    }

    if (std::find(std::begin(load_callbacks), std::end(load_callbacks), cbid) != std::end(load_callbacks)) {
        record_load(cbid, *cb);
        return;
    }
    const bool exiting = cb->callbackSite == CUPTI_API_EXIT;
    const bool success = exiting && cb->functionReturnValue &&
                         *static_cast<const CUresult*>(cb->functionReturnValue) == CUDA_SUCCESS;
    if (exiting && pending_launch && pending_launch->correlation == cb->correlationId) {
        finish_capture(success);
        return;
    }
    if (exiting && pending_pcsamp && pending_pcsamp->correlation == cb->correlationId) {
        finish_pcsamp_launch(success);
        return;
    }
    const void* args = cb->functionParams;
    if (success) {
        switch (cbid) {
            case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain: {
                const auto& p = *static_cast<const cuDevicePrimaryCtxRetain_params*>(args);
                std::lock_guard<std::mutex> lock(g_mutex);
                primary_contexts[p.dev] = *p.pctx;
                return;
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate: {
                const auto& p = *static_cast<const cuGraphInstantiate_params*>(args);
                return instrument_graph(cb->context, p.hGraph, *p.phGraphExec, 0);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2: {
                const auto& p = *static_cast<const cuGraphInstantiate_v2_params*>(args);
                return instrument_graph(cb->context, p.hGraph, *p.phGraphExec, 0);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags: {
                const auto& p = *static_cast<const cuGraphInstantiateWithFlags_params*>(args);
                return instrument_graph(cb->context, p.hGraph, *p.phGraphExec, p.flags);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams: {
                const auto& p = *static_cast<const cuGraphInstantiateWithParams_params*>(args);
                return instrument_graph(cb->context, p.hGraph, *p.phGraphExec, p.instantiateParams->flags);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz: {
                const auto& p = *static_cast<const cuGraphInstantiateWithParams_ptsz_params*>(args);
                return instrument_graph(cb->context, p.hGraph, *p.phGraphExec, p.instantiateParams->flags);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy:
                return retire_graph(static_cast<const cuGraphExecDestroy_params*>(args)->hGraphExec, true);
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate:
                return retire_graph(static_cast<const cuGraphExecUpdate_params*>(args)->hGraphExec, false);
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2:
                return retire_graph(static_cast<const cuGraphExecUpdate_v2_params*>(args)->hGraphExec, false);
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams: {
                const auto& p = *static_cast<const cuGraphExecKernelNodeSetParams_params*>(args);
                return retire_graph(p.hGraphExec, false, p.hNode);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2: {
                const auto& p = *static_cast<const cuGraphExecKernelNodeSetParams_v2_params*>(args);
                return retire_graph(p.hGraphExec, false, p.hNode);
            }
#if CUDA_VERSION >= 12020
            case CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams: {
                const auto& p = *static_cast<const cuGraphExecNodeSetParams_params*>(args);
                return retire_graph(p.hGraphExec, false, p.hNode);
            }
#endif
            case CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetEnabled: {
                const auto& p = *static_cast<const cuGraphNodeSetEnabled_params*>(args);
                return retire_graph(p.hGraphExec, false, p.hNode);
            }
            case CUPTI_DRIVER_TRACE_CBID_cuModuleUnload: {
                CUmodule mod = static_cast<const cuModuleUnload_params*>(args)->hmod;
                std::lock_guard<std::mutex> lock(g_mutex);
                record_unload({cb->context, std::nullopt, mod});
                auto& state = g_identities[cb->context];
                auto image = state.modules.find(mod);
                if (image != state.modules.end()) forget_cubin(cb->context, state, image->second);
                erase_value(state.function_modules, mod);
                state.matches.clear();
                invalidate_context_caches_locked(cb->context);
                return;
            }
#if CUDA_VERSION >= 12000
            case CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload: {
                CUlibrary lib = static_cast<const cuLibraryUnload_params*>(args)->library;
                std::lock_guard<std::mutex> lock(g_mutex);
                record_unload({nullptr, std::nullopt, nullptr, lib});
                for (auto& [ctx, state] : g_contexts) {
                    for (auto& [exec, capture] : state.graphs) {
                        auto owner = g_kernel_libraries.find(reinterpret_cast<CUkernel>(capture.original.func));
                        if (owner == g_kernel_libraries.end() || owner->second != lib) continue;
                        capture.enabled = false;
                        capture.defer_free = true;
                        if (state.last.trace_buf == capture.launch.trace_buf) state.dirty = false;
                    }
                }
                erase_value(g_kernel_libraries, lib);
                for (auto& entry : g_identities) {
                    auto& state = entry.second;
                    auto image = state.libraries.find(lib);
                    if (image != state.libraries.end()) forget_cubin(entry.first, state, image->second);
                    erase_value(state.function_libraries, lib);
                    state.matches.clear();
                    invalidate_context_caches_locked(entry.first);
                }
                return;
            }
#endif
        }
    }

    if (g_materializing_owner) return;

    const bool context_sync = cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize
#if CUDA_VERSION >= 13000
                              || cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2
#endif
                              ;
    if (context_sync || cbid == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize ||
        cbid == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz ||
        cbid == CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize) {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_contexts.find(cb->context);
        if (!exiting) {
            *cb->correlationData = it == g_contexts.end() ? 0 : it->second.launch_generation;
            return;
        }
        if (!success || it == g_contexts.end() || !it->second.dirty) return;
        if (context_sync) {
            if (it->second.launch_generation > *cb->correlationData) return;
        } else {
            const auto& stream = it->second.last.stream;
            if (stream.first == CU_STREAM_PER_THREAD && stream.second != std::this_thread::get_id()) return;
            InternalCall internal;
            CUresult ready = cuStreamQuery(stream.first);
            if (ready == CUDA_ERROR_NOT_READY) return;
            if (ready != CUDA_SUCCESS) {
                std::fprintf(stderr, "[aiket_inject] trace stream query failed (%d)\n", int(ready));
                return;
            }
        }
        flush_context_locked(it->second);
        return;
    }
    if (exiting || !args) return;
    switch (cbid) {
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: {
            auto& p = *const_cast<cuLaunchKernel_params*>(static_cast<const cuLaunchKernel_params*>(args));
            return intercept_launch_entry(*cb, p.f, {p.gridDimX, p.gridDimY, p.gridDimZ},
                {p.blockDimX, p.blockDimY, p.blockDimZ}, p.kernelParams, p.extra,
                stream_key(p.hStream, cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz));
        }
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz: {
            auto& p = *const_cast<cuLaunchCooperativeKernel_params*>(
                static_cast<const cuLaunchCooperativeKernel_params*>(args));
            void** extra = nullptr;
            return intercept_launch_entry(*cb, p.f, {p.gridDimX, p.gridDimY, p.gridDimZ},
                {p.blockDimX, p.blockDimY, p.blockDimZ}, p.kernelParams, extra,
                stream_key(p.hStream, cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz));
        }
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
            auto& p = *const_cast<cuLaunchKernelEx_params*>(static_cast<const cuLaunchKernelEx_params*>(args));
            if (!p.config) return;
            const auto& cfg = *p.config;
            return intercept_launch_entry(*cb, p.f, {cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ},
                {cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ}, p.kernelParams, p.extra,
                stream_key(cfg.hStream, cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz), p.config);
        }
        case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch: {
            auto& p = *const_cast<cuGraphLaunch_params*>(static_cast<const cuGraphLaunch_params*>(args));
            return launch_graph(*cb, p.hGraph, stream_key(p.hStream, false));
        }
        case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz: {
            auto& p = *const_cast<cuGraphLaunch_ptsz_params*>(static_cast<const cuGraphLaunch_ptsz_params*>(args));
            return launch_graph(*cb, p.hGraphExec, stream_key(p.hStream, true));
        }
    }
    std::unique_lock<std::mutex> lock(g_mutex);
    CUdevice device;
    switch (cbid) {
        case CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy:
            return flush_before_destroy(static_cast<const cuCtxDestroy_params*>(args)->ctx, lock);
        case CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2:
            return flush_before_destroy(static_cast<const cuCtxDestroy_v2_params*>(args)->ctx, lock);
        case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease:
            device = static_cast<const cuDevicePrimaryCtxRelease_params*>(args)->dev;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2:
            device = static_cast<const cuDevicePrimaryCtxRelease_v2_params*>(args)->dev;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset:
            device = static_cast<const cuDevicePrimaryCtxReset_params*>(args)->dev;
            break;
        case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset_v2:
            device = static_cast<const cuDevicePrimaryCtxReset_v2_params*>(args)->dev;
            break;
        default:
            return;
    }
    auto primary = primary_contexts.find(device);
    if (primary != primary_contexts.end()) return flush_before_destroy(primary->second, lock);

    // The primary context may already have existed when CUPTI subscribed.
    if (std::none_of(g_contexts.begin(), g_contexts.end(), [device](const auto& entry) {
            return entry.second.dirty && entry.second.device_ordinal == device;
        })) return;
    InternalCall internal;
    unsigned flags;
    int active;
    CUcontext target;
    if (cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS || !active ||
        cuDevicePrimaryCtxRetain(&target, device) != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cannot resolve primary context for device %d\n", device);
        return;
    }
    flush_before_destroy(target, lock);
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
        std::fprintf(stderr, "[aiket_inject] failed to release temporary primary context reference\n");
}

}  // namespace

extern "C" int InitializeInjection(void) {
    static std::mutex initialization_mutex;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(initialization_mutex);
    if (initialized) return 1;
    const char* auto_splice = std::getenv("AIKET_AUTO_SPLICE");
    const bool auto_splice_enabled = auto_splice != nullptr && std::strcmp(auto_splice, "1") == 0;
    const char* overview_only_env = std::getenv("AIKET_OVERVIEW_ONLY");
    const bool overview_only_enabled = overview_only_env != nullptr && std::strcmp(overview_only_env, "1") == 0;
    const char* pcsamp_only_env = std::getenv("AIKET_PCSAMP_ONLY");
    const bool pcsamp_only_enabled = pcsamp_only_env != nullptr && std::strcmp(pcsamp_only_env, "1") == 0;
    g_overview_only = overview_only_enabled;
    if (g_overview_only) {
        const char* ov_out = std::getenv("AIKET_OVERVIEW_OUT");
        const char* ov_dir = std::getenv("AIKET_TRACE_DIR");
        int rank_val = -1;
        const bool has_rank = detect_rank_from_env(rank_val);
        if (!aiket::ActivityOverview::instance().init(ov_out ? ov_out : "", ov_dir ? ov_dir : "",
                                                      has_rank, rank_val)) {
            return 0;
        }
        CUptiResult st_ov = cuptiSubscribe(&g_subscriber, cupti_callback, nullptr);
        if (st_ov != CUPTI_SUCCESS) {
            std::fprintf(stderr, "[aiket_overview] cuptiSubscribe failed (%d)\n", static_cast<int>(st_ov));
            return 0;
        }
        cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING);
        initialized = true;
        return 1;
    }
    const char* source_recorder = std::getenv("AIKET_SOURCE_RECORDER");
    g_source_recorder = !auto_splice_enabled && !pcsamp_only_enabled && source_recorder && std::strcmp(source_recorder, "1") == 0;
    size_t slab_bytes = 0;
    if (!auto_splice_enabled && !pcsamp_only_enabled &&
        (!parse_strict_size_t(std::getenv("AIKET_SLAB_BYTES"), slab_bytes) || !aiket::valid_slab_bytes(slab_bytes))) {
        std::fprintf(stderr, "[aiket_inject] direct mode requires AIKET_SLAB_BYTES as a decimal multiple of 8 "
                             "from 32 to 2147483640\n");
        return 0;
    }
    const char* kernel = std::getenv("AIKET_TARGET_KERNEL");
    const char* match_substr = std::getenv("AIKET_KERNEL_MATCH_SUBSTR");
    const char* cubin = std::getenv("AIKET_PATCHED_CUBIN");
    const char* orig_n_env = std::getenv("AIKET_ORIG_PARAM_COUNT");
    const char* param_off_env = std::getenv("AIKET_APPENDED_PARAM_OFFSET");
    const char* trace_out = std::getenv("AIKET_TRACE_OUT");
    const char* meta_out = std::getenv("AIKET_LAUNCH_META_OUT");
    const char* trace_dir = std::getenv("AIKET_TRACE_DIR");
    const char* splice_py = std::getenv("AIKET_SPLICE_PYTHON");
    const char* splice_cfg = std::getenv("AIKET_SPLICE_CONFIG");
    const char* cache_dir = std::getenv("AIKET_CACHE_DIR");
    const char* patched_meta_out = std::getenv("AIKET_PATCHED_META_OUT");
    const char* patched_cubin_out = std::getenv("AIKET_PATCHED_CUBIN_OUT");
    const char* dbg = std::getenv("AIKET_INJECT_DEBUG");

    g_debug = (dbg != nullptr && std::strcmp(dbg, "1") == 0);
    g_auto_splice = auto_splice_enabled;

    if (g_debug) {
        std::fprintf(stderr, "[aiket_inject] InitializeInjection kernel=%s auto_splice=%d cubin=%s\n",
                     kernel != nullptr ? kernel : "<null>",
                     g_auto_splice ? 1 : 0,
                     cubin != nullptr ? cubin : "<null>");
    }
    if (kernel == nullptr || std::strlen(kernel) == 0) {
        std::fprintf(stderr, "[aiket_inject] AIKET_TARGET_KERNEL is required\n");
        return 0;
    }
    g_target_kernel = kernel;
    const char* digest = std::getenv("AIKET_TARGET_CUBIN_SHA256");
    g_target_cubin_sha256 = digest ? digest : "";
    const char* kernel_digest = std::getenv("AIKET_TARGET_KERNEL_SHA256");
    g_target_kernel_sha256 = kernel_digest ? kernel_digest : "";
    g_match_substr = !g_source_recorder && (g_auto_splice || (g_target_cubin_sha256.empty() && g_target_kernel_sha256.empty())) &&
                     match_substr && std::strcmp(match_substr, "1") == 0;
    g_trace_out = trace_out != nullptr ? trace_out : "";
    g_meta_out = meta_out != nullptr ? meta_out : "";
    g_trace_dir = trace_dir != nullptr ? trace_dir : "";
    const char* pm_enable = std::getenv("AIKET_PM_ENABLE");
    const char* pm_out = std::getenv("AIKET_PM_OUT");
    const char* pm_interval = std::getenv("AIKET_PM_INTERVAL_NS");
    const char* pm_metrics = std::getenv("AIKET_PM_METRICS");
    const char* pm_preset = std::getenv("AIKET_PM_PRESET");
    const char* pm_adaptive = std::getenv("AIKET_PM_ADAPTIVE");
    const char* pm_max_passes = std::getenv("AIKET_PM_MAX_PASSES");
    g_pm_out = pm_out != nullptr ? pm_out : "";
    g_pm_config = {};
    if (pm_enable != nullptr && std::strcmp(pm_enable, "1") == 0) {
        g_pm_config.enabled = true;
        if (pm_preset != nullptr && std::strlen(pm_preset) > 0) {
            g_pm_config.preset = pm_preset;
        }
        const bool explicit_metrics = (pm_metrics != nullptr && std::strlen(pm_metrics) > 0);
        g_pm_config.adaptive = explicit_metrics
            ? (pm_adaptive != nullptr && std::strcmp(pm_adaptive, "1") == 0)
            : true;
        size_t parsed_max_passes = 1;
        if (pm_max_passes != nullptr && parse_strict_size_t(pm_max_passes, parsed_max_passes) &&
            parsed_max_passes > 0) {
            g_pm_config.max_passes = std::min<size_t>(parsed_max_passes, 8);
        }
        size_t parsed_interval = 1000;
        if (pm_interval != nullptr && parse_strict_size_t(pm_interval, parsed_interval) && parsed_interval > 0) {
            g_pm_config.interval_ns = static_cast<uint64_t>(parsed_interval);
        }
        const char* pm_hw_mb = std::getenv("AIKET_PM_HW_MB");
        size_t parsed_pm_hw_mb = 0;
        if (pm_hw_mb != nullptr && parse_strict_size_t(pm_hw_mb, parsed_pm_hw_mb) && parsed_pm_hw_mb > 0) {
            g_pm_config.hardware_buffer_bytes = parsed_pm_hw_mb << 20;
        }
        g_pm_config.metrics = aiket::split_pm_metrics(
            (pm_metrics != nullptr && std::strlen(pm_metrics) > 0)
                ? pm_metrics
                : "TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed|"
                  "sm__cycles_active.avg.pct_of_peak_sustained_elapsed,"
                  "TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed|"
                  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,"
                  "LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed|"
                  "lts__t_sectors.avg.pct_of_peak_sustained_elapsed,"
                  "FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed|"
                  "dram__throughput.avg.pct_of_peak_sustained_elapsed");
    }

    const char* skip_env = std::getenv("AIKET_SKIP_LAUNCHES");
    g_skip_launches = 0;
    if (skip_env != nullptr && std::strlen(skip_env) > 0) {
        size_t parsed_skip = 0;
        if (parse_strict_size_t(skip_env, parsed_skip)) {
            g_skip_launches = static_cast<uint64_t>(parsed_skip);
        }
    }

    const char* pcsamp_only = std::getenv("AIKET_PCSAMP_ONLY");
    const char* pcsamp_out = std::getenv("AIKET_PCSAMP_OUT");
    const char* pcsamp_period = std::getenv("AIKET_PCSAMP_PERIOD");
    const char* pcsamp_max_launches = std::getenv("AIKET_PCSAMP_MAX_LAUNCHES");
    const char* pcsamp_continuous = std::getenv("AIKET_PCSAMP_CONTINUOUS");
    const char* pcsamp_scratch_mb = std::getenv("AIKET_PCSAMP_SCRATCH_MB");
    const char* pcsamp_hw_mb = std::getenv("AIKET_PCSAMP_HW_MB");
    g_pcsamp_only = (pcsamp_only != nullptr && std::strcmp(pcsamp_only, "1") == 0);
    g_pcsamp_out = pcsamp_out != nullptr ? pcsamp_out : "";
    g_pcsamp_config = {};
    if (g_pcsamp_only) {
        g_pcsamp_config.enabled = true;
        size_t parsed = 0;
        if (pcsamp_period != nullptr && parse_strict_size_t(pcsamp_period, parsed) && parsed >= 5 && parsed <= 31) {
            g_pcsamp_config.period_log2 = static_cast<uint32_t>(parsed);
        }
        if (pcsamp_max_launches != nullptr && parse_strict_size_t(pcsamp_max_launches, parsed) && parsed > 0) {
            g_pcsamp_config.max_launches = static_cast<uint32_t>(parsed);
        }
        if (pcsamp_scratch_mb != nullptr && parse_strict_size_t(pcsamp_scratch_mb, parsed) &&
            parsed >= 1 && parsed <= 1024) {
            g_pcsamp_config.scratch_buffer_bytes = parsed << 20;
        }
        if (pcsamp_hw_mb != nullptr && parse_strict_size_t(pcsamp_hw_mb, parsed) &&
            parsed >= 1 && parsed <= 1024) {
            g_pcsamp_config.hardware_buffer_bytes = parsed << 20;
        }
        g_pcsamp_config.continuous_mode = (pcsamp_continuous != nullptr && std::strcmp(pcsamp_continuous, "1") == 0);
        g_auto_splice = false;
        g_pm_config.enabled = false;
    }

    if (g_pcsamp_only) {
        g_match_substr = match_substr && std::strcmp(match_substr, "1") == 0;
        if (g_pcsamp_out.empty()) {
            std::fprintf(stderr, "[aiket_pcsamp] AIKET_PCSAMP_OUT is required when AIKET_PCSAMP_ONLY=1\n");
            return 0;
        }
    } else if (g_auto_splice) {
        if (splice_py == nullptr || splice_cfg == nullptr || cache_dir == nullptr) {
            std::fprintf(stderr,
                         "[aiket_inject] AIKET_SPLICE_PYTHON, AIKET_SPLICE_CONFIG, and AIKET_CACHE_DIR are required for auto-splice\n");
            return 0;
        }
        g_splice_python = splice_py;
        g_splice_config_path = splice_cfg;
        g_cache_dir = cache_dir;
        g_patched_meta_out = patched_meta_out != nullptr ? patched_meta_out : "";
        g_patched_cubin_out = patched_cubin_out != nullptr ? patched_cubin_out : "";
        if (!read_file_text(g_splice_config_path, g_splice_config_text)) {
            std::fprintf(stderr, "[aiket_inject] failed to read splice config: %s\n", g_splice_config_path.c_str());
            return 0;
        }
    } else {
        if (cubin == nullptr || std::strlen(cubin) == 0) {
            std::fprintf(stderr, "[aiket_inject] AIKET_PATCHED_CUBIN is required when AIKET_AUTO_SPLICE is not enabled\n");
            return 0;
        }
        PatchedImage image;
        image.slab_bytes = slab_bytes;
        if (orig_n_env != nullptr) {
            size_t parsed_n = 0;
            if (!parse_strict_size_t(orig_n_env, parsed_n)) {
                std::fprintf(stderr, "[aiket_inject] invalid AIKET_ORIG_PARAM_COUNT: %s\n", orig_n_env);
                return 0;
            }
            image.param_count = parsed_n;
        }
        if (param_off_env != nullptr) {
            size_t parsed_off = 0;
            if (!parse_strict_size_t(param_off_env, parsed_off)) {
                std::fprintf(stderr, "[aiket_inject] invalid AIKET_APPENDED_PARAM_OFFSET: %s\n", param_off_env);
                return 0;
            }
            image.param_offset = parsed_off;
        }
        if (!read_file_bytes(cubin, image.bytes)) {
            std::fprintf(stderr, "[aiket_inject] failed to read patched cubin: %s\n", cubin);
            return 0;
        }
        try {
            const aiket::CubinView elf({reinterpret_cast<const char*>(image.bytes.data()), image.bytes.size()});
            const auto kernels = elf.target_symbols(g_target_kernel, g_match_substr);
            if (kernels.empty()) {
                std::fprintf(stderr, "[aiket_inject] patched cubin %s has no target matching %s\n", cubin, kernel);
                return 0;
            }
            if (g_match_substr) {
                for (const auto& name : kernels) {
                    const auto encoded = elf.init_slab_bytes(name);
                    if (encoded && *encoded == image.slab_bytes) {
                        image.validated_kernels.insert(name);
                    }
                }
                if (image.validated_kernels.empty()) {
                    std::fprintf(stderr,
                                 "[aiket_inject] patched cubin %s has no target matching %s with INIT stride %zu\n",
                                 cubin, kernel, image.slab_bytes);
                    return 0;
                }
            } else {
                if (!validate_patched_stride(elf, g_target_kernel, image.slab_bytes)) return 0;
                image.validated_kernels.insert(g_target_kernel);
            }
        } catch (const std::out_of_range&) {
            std::fprintf(stderr, "[aiket_inject] malformed patched cubin %s\n", cubin);
            return 0;
        }
        g_patched_images.insert_or_assign("", std::move(image));
    }

    CUptiResult st = cuptiSubscribe(&g_subscriber, cupti_callback, nullptr);
    if (st != CUPTI_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cuptiSubscribe failed (%d)\n", static_cast<int>(st));
        return 0;
    }
    bool identity_enabled = g_auto_splice || !g_target_cubin_sha256.empty() || !g_target_kernel_sha256.empty();
    auto enable = [](CUpti_CallbackDomain domain, CUpti_CallbackId id) {
        if (cuptiEnableCallback(1, g_subscriber, domain, id) == CUPTI_SUCCESS) return true;
        std::fprintf(stderr, "[aiket_inject] cannot enable CUPTI callback %u:%u\n", unsigned(domain), unsigned(id));
        cuptiUnsubscribe(g_subscriber);
        return false;
    };
    if (!enable(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING)) return 0;
    for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
#if CUDA_VERSION >= 12000
                    CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload,
#endif
                   }) {
        if (!enable(CUPTI_CB_DOMAIN_DRIVER_API, id)) return 0;
    }
    if (identity_enabled) {
        if (!enable(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED) ||
            !enable(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING)) return 0;
    }
    // Direct mode also needs handle provenance, even without cubin identity tracking.
    for (auto id : load_callbacks) {
        bool required = identity_enabled;
#if CUDA_VERSION >= 12000
        required |= id == CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel;
#endif
#if CUDA_VERSION >= 12040
        required |= id == CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels;
#endif
        if (required && !enable(CUPTI_CB_DOMAIN_DRIVER_API, id)) return 0;
    }
    const CUpti_CallbackId cbids[] = {
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain,
        CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate,
        CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2,
        CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags,
        CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams,
        CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy,
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate,
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2,
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams,
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2,
#if CUDA_VERSION >= 12020
        CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams,
#endif
        CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetEnabled,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
        CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
#if CUDA_VERSION >= 13000
        CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2,
#endif
        CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
        CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy,
        CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2,
        CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease,
        CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2,
        CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset,
        CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset_v2,
    };
    for (CUpti_CallbackId id : cbids) {
        if (!enable(CUPTI_CB_DOMAIN_DRIVER_API, id)) return 0;
    }
    initialized = true;
    return 1;
}
