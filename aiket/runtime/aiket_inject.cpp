/*
 * Standalone zero-trampoline CUPTI Driver API injector for AIKET.
 *
 * Loaded via CUDA_INJECTION64_PATH=libaiket_inject.so. Intercepts target kernel
 * launches (cuLaunchKernel, cuLaunchKernelEx, cuGraphAddKernelNode,
 * cuGraphAddKernelNode_v2) across both kernelParams (void**) and packed extra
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
#include "kernel_identity.h"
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
#include <mutex>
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
};

struct ContextState {
    // The process locks one symbol and splice configuration; the source digest distinguishes artifacts.
    std::unordered_map<std::string, LoadedFunction> functions;
    const PatchedImage* active_image = nullptr;
    CUfunction patched_func = nullptr;
    CUdeviceptr trace_buf = 0;
    size_t trace_capacity = 0;
    size_t last_trace_bytes = 0;
    uint32_t grid[3] = {0, 0, 0};
    uint32_t block[3] = {0, 0, 0};
    std::array<unsigned int, 3> cluster{};
    uint64_t launch_count = 0;
    int device_ordinal = -1;
    std::string device_uuid;
    uint64_t host_launch_mono_ns = 0;
    uint64_t host_launch_real_ns = 0;
    bool dirty = false;
};

std::mutex g_mutex;
std::string g_target_kernel;
bool g_match_substr = false;
bool g_auto_splice = false;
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
thread_local CUDA_KERNEL_NODE_PARAMS_v1 g_tl_node_params_v1;
thread_local CUDA_KERNEL_NODE_PARAMS_v2 g_tl_node_params_v2;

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
    std::string cfg = "sm90-stop-clamp-v8\n" + kernel_name + "\n" + g_splice_config_text;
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
            g_in_internal_call = true;
            status = cuFuncGetModule(&queried_module, func);
            g_in_internal_call = false;
            lock.lock();
        }
        if (status != CUDA_SUCCESS || lookup.invalidated(ctx, std::nullopt, queried_module)) return std::nullopt;
#if CUDA_VERSION >= 12000
        if (lookup.library_unloaded(library)) return std::nullopt;
#endif
    }
    return std::nullopt;
}

bool is_target_function(CUcontext ctx, CUfunction func, const char* symbol_name, std::string& exact_name,
                        std::string& source_digest) {
    if (!func || g_materializing_owner) return false;
    const bool track_identity = g_auto_splice || !g_target_cubin_sha256.empty() || !g_target_kernel_sha256.empty();
    std::unique_lock<std::mutex> lock(g_mutex);
    if (track_identity) {
        auto& identity = g_identities[ctx];
        auto known = identity.matches.find(func);
        if (known != identity.matches.end()) {
            exact_name = g_locked_kernel;
            if (!known->second) return false;
            source_digest = *known->second;
            return true;
        }
    }
    const char* name = symbol_name;
    if (!name) {
        const auto unloads = g_owner_unloads;
        lock.unlock();
        g_in_internal_call = true;
        CUresult status = cuFuncGetName(&name, func);
        g_in_internal_call = false;
        lock.lock();
        if (status != CUDA_SUCCESS || !name || unloads != g_owner_unloads) {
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
    auto& identity = context->second;
    const auto& image = identity.cubins.at(*id);
    const auto& kernel_digest = image.kernel_digests.at(exact_name);
    if ((!g_target_cubin_sha256.empty() && g_target_cubin_sha256 != image.sha256) ||
        (!g_target_kernel_sha256.empty() && g_target_kernel_sha256 != kernel_digest) ||
        (!g_locked_module_sha256.empty() && g_locked_module_sha256 != image.sha256) ||
        (!g_locked_kernel_sha256.empty() && g_locked_kernel_sha256 != kernel_digest)) {
        identity.matches[func] = std::nullopt;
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
            identity.matches[func] = std::nullopt;
            return false;
        }
        if (verified.empty()) g_locked_module_sha256 = source_digest;
        else g_locked_kernel_sha256 = verified;
    }
    g_locked_kernel = exact_name;
    identity.matches[func] = source_digest;
    return true;
}

size_t count_func_params(CUfunction func, const PatchedImage& image) {
    if (image.param_count) {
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
    return idx;
}

void copy_func_attributes(CUfunction src, CUfunction dst, unsigned int shared_mem_bytes) {
    static const CUfunction_attribute kAttrs[] = {
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
        CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
        CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
    };
    bool copied_smem = false;
    for (CUfunction_attribute attr : kAttrs) {
        int val = 0;
        if (cuFuncGetAttribute(&val, attr, src) == CUDA_SUCCESS) {
            cuFuncSetAttribute(dst, attr, val);
            if (attr == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
                copied_smem = true;
            }
        }
    }
    if (!copied_smem && shared_mem_bytes > 49152U) {
        cuFuncSetAttribute(dst, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           static_cast<int>(shared_mem_bytes));
    }
}

bool rewrite_launch_arguments(CUfunction orig_func, ContextState* state, const PatchedImage& image, void** orig_kernel_params,
                              void** orig_extra, void*** out_kernel_params, void*** out_extra);

ContextState* ensure_patched_context(CUcontext ctx, CUfunction orig_func,
                                     const std::string& exact_kernel_name, const std::string& source_digest,
                                     unsigned int shared_mem_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz,
                                     size_t& out_trace_bytes, void**& kernel_params, void**& extra,
                                     bool is_direct_launch, const CUlaunchConfig* config = nullptr) {
    ContextState& state = g_contexts[ctx];
    if (state.device_ordinal < 0) {
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
            state.device_ordinal = static_cast<int>(dev);
            state.device_uuid = format_device_uuid(dev);
        }
    }
    const auto& image = g_patched_images.at(source_digest);
    auto& loaded = state.functions[source_digest];
    if (!loaded.function) {
        if (!image_stride_matches(image, exact_kernel_name)) return nullptr;
        if (cuModuleLoadData(&loaded.module, image.bytes.data()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleLoadData failed for %s\n", exact_kernel_name.c_str());
            return nullptr;
        }
        if (cuModuleGetFunction(&loaded.function, loaded.module, exact_kernel_name.c_str()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleGetFunction failed for %s\n", exact_kernel_name.c_str());
            cuModuleUnload(loaded.module);
            loaded = {};
            return nullptr;
        }
    }
    state.patched_func = loaded.function;
    copy_func_attributes(orig_func, state.patched_func, shared_mem_bytes);

    std::array<unsigned int, 3> cluster{};
    constexpr CUfunction_attribute axes[] = {
        CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
        CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
    };
    for (size_t axis = 0; axis < cluster.size(); ++axis) {
        int patched = 0;
        if (cuFuncGetAttribute(&patched, axes[axis], state.patched_func) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cannot read patched cluster dimension %zu\n", axis);
            return nullptr;
        }
        // CUPTI can supply a CUDART handle that the Driver attribute API cannot query.
        // The patched module retains the original cubin's static cluster dimensions.
        int original = 0;
        const CUresult orig_st = cuFuncGetAttribute(&original, axes[axis], orig_func);
        if (orig_st == CUDA_SUCCESS && original != patched &&
            (cuFuncSetAttribute(state.patched_func, axes[axis], original) != CUDA_SUCCESS ||
             cuFuncGetAttribute(&patched, axes[axis], state.patched_func) != CUDA_SUCCESS ||
             original != patched)) {
            std::fprintf(stderr, "[aiket_inject] required cluster dimension %zu differs: %d vs %d\n",
                         axis, original, patched);
            return nullptr;
        } else {
            cluster[axis] = static_cast<unsigned int>(patched);
        }
    }
    for (unsigned int i = 0; config && i < config->numAttrs; ++i) {
        const auto& attr = config->attrs[i];
        if (attr.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
            const auto& dim = attr.value.clusterDim;
            std::array<unsigned int, 3> configured{dim.x, dim.y, dim.z};
            if (configured == std::array<unsigned int, 3>{}) {
                continue;
            } else if (cluster[0] && cluster != configured) {
                std::fprintf(stderr, "[aiket_inject] launch and required function cluster dimensions disagree\n");
                return nullptr;
            } else {
                cluster = configured;
                break;
            }
        } else {
            continue;
        }
    }
    uint64_t threads_per_cta = static_cast<uint64_t>(bx) * by * bz;
    uint64_t warps_per_cta = (threads_per_cta + 31ULL) / 32ULL;
    uint64_t total_warps = static_cast<uint64_t>(gx) * gy * gz * warps_per_cta;
    size_t needed = static_cast<size_t>(total_warps * image.slab_bytes);
    if (needed == 0) {
        return nullptr;
    }
    if (needed > state.trace_capacity) {
        if (state.trace_buf != 0) {
            cuMemFree(state.trace_buf);
            state.trace_buf = 0;
            state.trace_capacity = 0;
            state.last_trace_bytes = 0;
            state.dirty = false;
        }
        if (cuMemAlloc(&state.trace_buf, needed) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuMemAlloc(%zu) failed\n", needed);
            return nullptr;
        }
        state.trace_capacity = needed;
    }
    if (!rewrite_launch_arguments(orig_func, &state, image, kernel_params, extra, &kernel_params, &extra)) {
        return nullptr;
    } else if (is_direct_launch && cluster == std::array<unsigned int, 3>{}) {
        state.cluster = {1, 1, 1};
    } else {
        state.cluster = cluster;
    }
    state.active_image = &image;
    state.last_trace_bytes = needed;
    state.grid[0] = gx;
    state.grid[1] = gy;
    state.grid[2] = gz;
    state.block[0] = bx;
    state.block[1] = by;
    state.block[2] = bz;
    state.launch_count += 1;
    state.host_launch_mono_ns = monotonic_now_ns();
    state.host_launch_real_ns = realtime_now_ns();
    state.dirty = true;
    out_trace_bytes = needed;
    return &state;
}

bool rewrite_launch_arguments(CUfunction orig_func, ContextState* state, const PatchedImage& image,
                              void** orig_kernel_params, void** orig_extra,
                              void*** out_kernel_params, void*** out_extra) {
    size_t orig_n = count_func_params(orig_func, image);
    if (orig_kernel_params != nullptr) {
        g_tl_buf_ptr = state->trace_buf;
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
        size_t appended_offset = 0;
        size_t param_off = 0;
        size_t param_sz = 0;
        if (cuFuncGetParamInfo(state->patched_func, orig_n, &param_off, &param_sz) == CUDA_SUCCESS &&
            param_sz == sizeof(CUdeviceptr)) {
            appended_offset = param_off;
        } else if (image.param_offset) {
            appended_offset = *image.param_offset;
        } else {
            appended_offset = (orig_size + 7ULL) & ~7ULL;
        }
        size_t new_size = std::max(orig_size, appended_offset + sizeof(CUdeviceptr));
        g_tl_extra_buf.assign(new_size, 0);
        if (orig_size > 0) {
            std::memcpy(g_tl_extra_buf.data(), orig_buf_ptr, orig_size);
        }
        CUdeviceptr trace_ptr = state->trace_buf;
        std::memcpy(g_tl_extra_buf.data() + appended_offset, &trace_ptr, sizeof(CUdeviceptr));
        g_tl_extra_size = new_size;

        g_tl_extra_kv.assign(orig_extra, orig_extra + idx + 1);
        g_tl_extra_kv[ptr_slot] = g_tl_extra_buf.data();
        g_tl_extra_kv[size_slot] = &g_tl_extra_size;
        *out_kernel_params = nullptr;
        *out_extra = g_tl_extra_kv.data();
        return true;
    }
    if (orig_n == 0) {
        g_tl_buf_ptr = state->trace_buf;
        g_tl_params.assign(1, &g_tl_buf_ptr);
        *out_kernel_params = g_tl_params.data();
        *out_extra = nullptr;
        return true;
    }
    return false;
}

void flush_context_locked(ContextState& state) {
    if (!state.dirty || state.trace_buf == 0 || state.last_trace_bytes == 0) {
        return;
    }
    uint64_t host_sync_mono_ns = monotonic_now_ns();
    uint64_t host_sync_real_ns = realtime_now_ns();
    std::vector<uint8_t> host(state.last_trace_bytes);
    g_in_internal_call = true;
    CUresult st = cuMemcpyDtoH(host.data(), state.trace_buf, state.last_trace_bytes);
    g_in_internal_call = false;
    if (st != CUDA_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cuMemcpyDtoH failed (%d)\n", static_cast<int>(st));
        return;
    }
    const std::string& resolved = g_locked_kernel.empty() ? g_target_kernel : g_locked_kernel;
    int rank_val = -1;
    bool has_rank = detect_rank_from_env(rank_val);
    long pid_val = static_cast<long>(getpid());
    std::string host_name = current_hostname();

    const auto& image = *state.active_image;
    if (g_auto_splice && g_published_cache_base != image.cache_base) {
        if ((!g_patched_meta_out.empty() && !copy_file_exact(image.cache_base + ".json", g_patched_meta_out)) ||
            (!g_patched_cubin_out.empty() && !copy_file_exact(image.cache_base + ".cubin", g_patched_cubin_out))) {
            std::fprintf(stderr, "[aiket_inject] failed to publish cached cubin/metadata for %s\n", resolved.c_str());
            return;
        }
        g_published_cache_base = image.cache_base;
    }
    std::ostringstream meta_ss;
    meta_ss << "{\n"
            << "  \"kernel\": \"" << json_escape(resolved) << "\",\n"
            << "  \"grid\": [" << state.grid[0] << ", " << state.grid[1] << ", " << state.grid[2] << "],\n"
            << "  \"block\": [" << state.block[0] << ", " << state.block[1] << ", " << state.block[2] << "],\n"
            << "  \"slab_bytes\": " << image.slab_bytes << ",\n"
            << "  \"trace_bytes\": " << state.last_trace_bytes << ",\n"
            << "  \"launch_count\": " << state.launch_count << ",\n"
            << "  \"pid\": " << pid_val << ",\n"
            << "  \"device\": " << state.device_ordinal << ",\n"
            << "  \"device_uuid\": \"" << json_escape(state.device_uuid) << "\",\n"
            << "  \"rank\": ";
    if (has_rank) {
        meta_ss << rank_val;
    } else {
        meta_ss << "null";
    }
    if (state.cluster[0] && state.cluster[1] && state.cluster[2]) {
        meta_ss << ",\n  \"cluster\": [" << state.cluster[0] << ", " << state.cluster[1]
                << ", " << state.cluster[2] << "]";
    } else {
        // No concrete cluster dimensions belong to this capture.
    }
    meta_ss << ",\n"
            << "  \"hostname\": \"" << json_escape(host_name) << "\",\n"
            << "  \"host_launch_monotonic_ns\": " << state.host_launch_mono_ns << ",\n"
            << "  \"host_sync_monotonic_ns\": " << host_sync_mono_ns << ",\n"
            << "  \"host_launch_realtime_ns\": " << state.host_launch_real_ns << ",\n"
            << "  \"host_sync_realtime_ns\": " << host_sync_real_ns << "\n"
            << "}\n";
    std::string meta_json = meta_ss.str();

    if (!g_trace_dir.empty()) {
        std::ostringstream tag;
        tag << "r";
        if (has_rank) {
            tag << rank_val;
        } else {
            tag << "u";
        }
        tag << "_d" << state.device_ordinal << "_p" << pid_val;
        std::string rank_trace = g_trace_dir + "/trace_" + tag.str() + ".bin";
        std::string rank_meta = g_trace_dir + "/launch_" + tag.str() + ".json";
        std::string rank_meta_tmp = rank_meta + ".tmp";
        write_file_bytes(rank_trace, host.data(), host.size());
        if (write_file_bytes(rank_meta_tmp,
                             reinterpret_cast<const uint8_t*>(meta_json.data()),
                             meta_json.size())) {
            std::rename(rank_meta_tmp.c_str(), rank_meta.c_str());
        }
    }
    if (!g_trace_out.empty()) {
        write_file_bytes(g_trace_out, host.data(), host.size());
    }
    if (!g_meta_out.empty()) {
        std::string tmp_meta = g_meta_out + ".tmp." + std::to_string(pid_val);
        if (write_file_bytes(tmp_meta,
                             reinterpret_cast<const uint8_t*>(meta_json.data()),
                             meta_json.size())) {
            std::rename(tmp_meta.c_str(), g_meta_out.c_str());
        }
    }
    state.dirty = false;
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
}

constexpr CUpti_CallbackId load_callbacks[] = {
    CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData,
    CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary,
    CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,
#if CUDA_VERSION >= 12040
    CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunctionCount, CUPTI_DRIVER_TRACE_CBID_cuModuleEnumerateFunctions,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernelCount, CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels,
#endif
#if CUDA_VERSION >= 12000
    CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile,
    CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel,
    CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction,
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
#endif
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
            kernel_count = p.numKernels;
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
        case CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction: {
            const auto& p = *static_cast<const cuKernelGetFunction_params*>(params);
            auto owner = g_kernel_libraries.find(p.kernel);
            if (owner == g_kernel_libraries.end()) return;
            library = owner->second;
            functions = p.pFunc;
            function_count = 1;
            break;
        }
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
        // Covers explicit destroy and actual primary-context release/reset, even from another current context.
        std::lock_guard<std::mutex> lock(g_mutex);
        record_unload({res.context, std::nullopt, nullptr});
        g_identities.erase(res.context);
        g_contexts.erase(res.context);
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
    if (cb->callbackSite == CUPTI_API_EXIT && cb->functionReturnValue &&
        *static_cast<const CUresult*>(cb->functionReturnValue) == CUDA_SUCCESS) {
        const void* args = cb->functionParams;
        switch (cbid) {
            case CUPTI_DRIVER_TRACE_CBID_cuModuleUnload: {
                CUmodule mod = static_cast<const cuModuleUnload_params*>(args)->hmod;
                std::lock_guard<std::mutex> lock(g_mutex);
                record_unload({cb->context, std::nullopt, mod});
                auto& state = g_identities[cb->context];
                auto image = state.modules.find(mod);
                if (image != state.modules.end()) forget_cubin(cb->context, state, image->second);
                erase_value(state.function_modules, mod);
                state.matches.clear();
                return;
            }
#if CUDA_VERSION >= 12000
            case CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload: {
                CUlibrary lib = static_cast<const cuLibraryUnload_params*>(args)->library;
                std::lock_guard<std::mutex> lock(g_mutex);
                record_unload({nullptr, std::nullopt, nullptr, lib});
                erase_value(g_kernel_libraries, lib);
                for (auto& entry : g_identities) {
                    auto& state = entry.second;
                    auto image = state.libraries.find(lib);
                    if (image != state.libraries.end()) forget_cubin(entry.first, state, image->second);
                    erase_value(state.function_libraries, lib);
                    state.matches.clear();
                }
                return;
            }
#endif
        }
    }

    if (g_materializing_owner) return;

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuLaunchKernel_params*>(
            static_cast<const cuLaunchKernel_params*>(cb->functionParams));
        std::string exact_kernel, source_digest;
        if (params == nullptr || !is_target_function(cb->context, params->f, cb->symbolName, exact_kernel, source_digest)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        void** new_kp = params->kernelParams;
        void** new_extra = params->extra;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, source_digest, params->sharedMemBytes,
            params->gridDimX, params->gridDimY, params->gridDimZ,
            params->blockDimX, params->blockDimY, params->blockDimZ,
            trace_bytes, new_kp, new_extra, true);
        if (state == nullptr) {
            g_in_internal_call = false;
            return;
        } else {
            cuMemsetD8Async(state->trace_buf, 0, trace_bytes, params->hStream);
            params->f = state->patched_func;
            params->kernelParams = new_kp;
            params->extra = new_extra;
        }
        g_in_internal_call = false;
        return;
    }

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuLaunchCooperativeKernel_params*>(
            static_cast<const cuLaunchCooperativeKernel_params*>(cb->functionParams));
        std::string exact_kernel, source_digest;
        if (params == nullptr || !is_target_function(cb->context, params->f, cb->symbolName, exact_kernel, source_digest)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        void** new_kp = params->kernelParams;
        void** new_extra = nullptr;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, source_digest, params->sharedMemBytes,
            params->gridDimX, params->gridDimY, params->gridDimZ,
            params->blockDimX, params->blockDimY, params->blockDimZ,
            trace_bytes, new_kp, new_extra, true);
        if (state == nullptr) {
            g_in_internal_call = false;
            return;
        } else {
            cuMemsetD8Async(state->trace_buf, 0, trace_bytes, params->hStream);
            params->f = state->patched_func;
            params->kernelParams = new_kp;
        }
        g_in_internal_call = false;
        return;
    }

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuLaunchKernelEx_params*>(
            static_cast<const cuLaunchKernelEx_params*>(cb->functionParams));
        std::string exact_kernel, source_digest;
        if (params == nullptr || params->config == nullptr ||
            !is_target_function(cb->context, params->f, cb->symbolName, exact_kernel, source_digest)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        const CUlaunchConfig* cfg = params->config;
        void** new_kp = params->kernelParams;
        void** new_extra = params->extra;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, source_digest, cfg->sharedMemBytes,
            cfg->gridDimX, cfg->gridDimY, cfg->gridDimZ,
            cfg->blockDimX, cfg->blockDimY, cfg->blockDimZ,
            trace_bytes, new_kp, new_extra, true, cfg);
        if (state == nullptr) {
            g_in_internal_call = false;
            return;
        } else {
            cuMemsetD8Async(state->trace_buf, 0, trace_bytes, cfg->hStream);
            params->f = state->patched_func;
            params->kernelParams = new_kp;
            params->extra = new_extra;
        }
        g_in_internal_call = false;
        return;
    }

    if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode && cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuGraphAddKernelNode_params*>(
            static_cast<const cuGraphAddKernelNode_params*>(cb->functionParams));
        std::string exact_kernel, source_digest;
        if (params == nullptr || params->nodeParams == nullptr ||
            !is_target_function(cb->context, params->nodeParams->func, cb->symbolName, exact_kernel, source_digest)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        const CUDA_KERNEL_NODE_PARAMS_v1* orig = params->nodeParams;
        size_t trace_bytes = 0;
        void** new_kp = orig->kernelParams;
        void** new_extra = orig->extra;
        ContextState* state = ensure_patched_context(
            cb->context, orig->func, exact_kernel, source_digest, orig->sharedMemBytes,
            orig->gridDimX, orig->gridDimY, orig->gridDimZ,
            orig->blockDimX, orig->blockDimY, orig->blockDimZ,
            trace_bytes, new_kp, new_extra, false);
        if (state == nullptr) {
            g_in_internal_call = false;
            return;
        } else {
            cuMemsetD8(state->trace_buf, 0, trace_bytes);
            g_tl_node_params_v1 = *orig;
            g_tl_node_params_v1.func = state->patched_func;
            g_tl_node_params_v1.kernelParams = new_kp;
            g_tl_node_params_v1.extra = new_extra;
            params->nodeParams = &g_tl_node_params_v1;
        }
        g_in_internal_call = false;
        return;
    }

    if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2 && cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuGraphAddKernelNode_v2_params*>(
            static_cast<const cuGraphAddKernelNode_v2_params*>(cb->functionParams));
        std::string exact_kernel, source_digest;
        if (params == nullptr || params->nodeParams == nullptr ||
            !is_target_function(cb->context, params->nodeParams->func, cb->symbolName, exact_kernel, source_digest)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        const CUDA_KERNEL_NODE_PARAMS_v2* orig = params->nodeParams;
        size_t trace_bytes = 0;
        void** new_kp = orig->kernelParams;
        void** new_extra = orig->extra;
        ContextState* state = ensure_patched_context(
            cb->context, orig->func, exact_kernel, source_digest, orig->sharedMemBytes,
            orig->gridDimX, orig->gridDimY, orig->gridDimZ,
            orig->blockDimX, orig->blockDimY, orig->blockDimZ,
            trace_bytes, new_kp, new_extra, false);
        if (state == nullptr) {
            g_in_internal_call = false;
            return;
        } else {
            cuMemsetD8(state->trace_buf, 0, trace_bytes);
            g_tl_node_params_v2 = *orig;
            g_tl_node_params_v2.func = state->patched_func;
            g_tl_node_params_v2.kernelParams = new_kp;
            g_tl_node_params_v2.extra = new_extra;
            params->nodeParams = &g_tl_node_params_v2;
        }
        g_in_internal_call = false;
        return;
    }

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        const auto* params = static_cast<const cuGraphLaunch_params*>(cb->functionParams);
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_contexts.find(cb->context);
        if (it != g_contexts.end() && it->second.trace_buf != 0 && it->second.last_trace_bytes > 0) {
            g_in_internal_call = true;
            cuMemsetD8Async(it->second.trace_buf, 0, it->second.last_trace_bytes,
                            params != nullptr ? params->hStream : nullptr);
            g_in_internal_call = false;
            // An executable graph can have different attributes from the last direct launch.
            it->second.cluster = {};
            it->second.dirty = true;
            it->second.launch_count += 1;
            it->second.host_launch_mono_ns = monotonic_now_ns();
            it->second.host_launch_real_ns = realtime_now_ns();
        }
        return;
    }

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize ||
#if CUDA_VERSION >= 13000
         cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2 ||
#endif
         cbid == CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize) &&
        cb->callbackSite == CUPTI_API_EXIT) {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_contexts.find(cb->context);
        if (it != g_contexts.end() && it->second.dirty) {
            flush_context_locked(it->second);
        }
        return;
    }

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2 ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2 ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset_v2) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (auto& kv : g_contexts) {
            if (kv.second.dirty) {
                g_in_internal_call = true;
                cuCtxSynchronize();
                g_in_internal_call = false;
                flush_context_locked(kv.second);
            }
        }
        return;
    }
}

}  // namespace

extern "C" int InitializeInjection(void) {
    static std::mutex initialization_mutex;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(initialization_mutex);
    if (initialized) return 1;
    const char* auto_splice = std::getenv("AIKET_AUTO_SPLICE");
    const bool auto_splice_enabled = auto_splice != nullptr && std::strcmp(auto_splice, "1") == 0;
    size_t slab_bytes = 0;
    if (!auto_splice_enabled &&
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
    g_match_substr = (g_auto_splice || (g_target_cubin_sha256.empty() && g_target_kernel_sha256.empty())) &&
                     match_substr && std::strcmp(match_substr, "1") == 0;
    g_trace_out = trace_out != nullptr ? trace_out : "";
    g_meta_out = meta_out != nullptr ? meta_out : "";
    g_trace_dir = trace_dir != nullptr ? trace_dir : "";

    if (g_auto_splice) {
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
            image.param_count = static_cast<size_t>(std::strtoull(orig_n_env, nullptr, 10));
        }
        if (param_off_env != nullptr) {
            image.param_offset = static_cast<size_t>(std::strtoull(param_off_env, nullptr, 10));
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
    if (identity_enabled) {
        if (!enable(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED) ||
            !enable(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING)) return 0;
        for (auto id : load_callbacks) {
            if (!enable(CUPTI_CB_DOMAIN_DRIVER_API, id)) return 0;
        }
        for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
#if CUDA_VERSION >= 12000
                        CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload,
#endif
                       }) {
            if (!enable(CUPTI_CB_DOMAIN_DRIVER_API, id)) return 0;
        }
    }
    const CUpti_CallbackId cbids[] = {
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode,
        CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2,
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
        cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id);
    }
    initialized = true;
    return 1;
}
