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
#include <cuda.h>
#include <cupti.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct CapturedCubin {
    uint32_t module_id = 0;
    std::vector<uint8_t> bytes;
};

struct ContextState {
    CUmodule module = nullptr;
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
std::string g_cubin_path;
std::string g_splice_python;
std::string g_splice_config_path;
std::string g_splice_config_text;
std::string g_cache_dir;
std::string g_patched_meta_out;
std::string g_patched_cubin_out;
std::string g_trace_out;
std::string g_meta_out;
std::string g_trace_dir;
size_t g_slab_bytes = 544;
size_t g_orig_param_count = 0;
bool g_has_orig_param_count = false;
size_t g_appended_param_offset = 0;
bool g_has_appended_param_offset = false;
std::vector<uint8_t> g_cubin_bytes;
std::vector<CapturedCubin> g_captured_cubins;
std::unordered_map<CUcontext, ContextState> g_contexts;
std::unordered_set<CUfunction> g_known_target_funcs;
std::unordered_set<CUfunction> g_known_other_funcs;
CUpti_SubscriberHandle g_subscriber = nullptr;
std::atomic<bool> g_initialized{false};
bool g_debug = false;

thread_local bool g_in_internal_call = false;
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

bool buffer_contains_bytes(const uint8_t* haystack, size_t hlen,
                           const uint8_t* needle, size_t nlen) {
    if (nlen == 0 || hlen < nlen) {
        return false;
    }
    const uint8_t* end = haystack + hlen;
    return std::search(haystack, end, needle, needle + nlen) != end;
}

bool cubin_contains_symbol(const std::vector<uint8_t>& cubin, const std::string& sym) {
    if (sym.empty() || cubin.size() < sym.size() + 2) {
        return false;
    }
    std::vector<uint8_t> needle;
    needle.reserve(sym.size() + 2);
    needle.push_back(0);
    needle.insert(needle.end(), sym.begin(), sym.end());
    needle.push_back(0);
    return buffer_contains_bytes(cubin.data(), cubin.size(), needle.data(), needle.size());
}

uint64_t fnv1a_64(const uint8_t* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string make_cache_key(const std::vector<uint8_t>& cubin, const std::string& kernel_name) {
    uint64_t h1 = fnv1a_64(cubin.data(), cubin.size());
    // Python includes SHA-256 digests of explicit file inputs in the serialized config.
    std::string cfg = "cluster-report-v2\n" + kernel_name + "\n" + g_splice_config_text;
    uint64_t h2 = fnv1a_64(reinterpret_cast<const uint8_t*>(cfg.data()), cfg.size(),
                           0x9e3779b97f4a7c15ULL);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

bool extract_json_uint64(const std::string& text, const char* key, size_t& out) {
    std::string quoted = std::string("\"") + key + "\"";
    size_t pos = text.find(quoted);
    if (pos == std::string::npos) {
        return false;
    }
    pos += quoted.size();
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    if (pos >= text.size() || text[pos] != ':') {
        return false;
    }
    ++pos;
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos]))) {
        return false;
    }
    char* endptr = nullptr;
    unsigned long long val = std::strtoull(text.c_str() + pos, &endptr, 10);
    if (endptr == text.c_str() + pos) {
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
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

bool load_spliced_metadata_locked(const std::string& meta_path) {
    std::string text;
    if (!read_file_text(meta_path, text)) {
        return false;
    }
    size_t slab = 0;
    size_t ordinal = 0;
    if (!extract_json_uint64(text, "warp_slab_bytes", slab) ||
        !extract_json_uint64(text, "appended_param_ordinal", ordinal)) {
        std::fprintf(stderr, "[aiket_inject] invalid spliced metadata JSON: %s\n", meta_path.c_str());
        return false;
    }
    g_slab_bytes = slab;
    g_orig_param_count = ordinal;
    g_has_orig_param_count = true;
    size_t param_off = 0;
    if (extract_json_uint64(text, "appended_param_offset", param_off)) {
        g_appended_param_offset = param_off;
        g_has_appended_param_offset = true;
    }
    return true;
}

bool ensure_auto_spliced_cubin_locked(const std::string& exact_kernel_name) {
    if (!g_cubin_bytes.empty()) {
        return true;
    }
    const CapturedCubin* matched = nullptr;
    for (auto it = g_captured_cubins.rbegin(); it != g_captured_cubins.rend(); ++it) {
        if (cubin_contains_symbol(it->bytes, exact_kernel_name)) {
            matched = &(*it);
            break;
        }
    }
    if (matched == nullptr) {
        std::fprintf(stderr, "[aiket_inject] no captured cubin contains symbol %s (captured=%zu)\n",
                     exact_kernel_name.c_str(), g_captured_cubins.size());
        return false;
    }
    std::string key = make_cache_key(matched->bytes, exact_kernel_name);
    std::string cached_cubin = g_cache_dir + "/" + key + ".cubin";
    std::string cached_meta = g_cache_dir + "/" + key + ".json";
    bool cache_hit = read_file_bytes(cached_cubin, g_cubin_bytes) && load_spliced_metadata_locked(cached_meta);
    if (!cache_hit) {
        g_cubin_bytes.clear();
        std::string pid_tag = std::to_string(static_cast<long>(getpid()));
        std::string orig_tmp = g_cache_dir + "/" + key + ".orig." + pid_tag + ".cubin";
        std::string cubin_tmp = g_cache_dir + "/" + key + ".cubin.tmp." + pid_tag;
        std::string meta_tmp = g_cache_dir + "/" + key + ".json.tmp." + pid_tag;
        if (!write_file_bytes(orig_tmp, matched->bytes.data(), matched->bytes.size())) {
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
        if (!read_file_bytes(cached_cubin, g_cubin_bytes) || !load_spliced_metadata_locked(cached_meta)) {
            std::fprintf(stderr, "[aiket_inject] failed to load newly spliced cubin/meta\n");
            return false;
        }
        if (g_debug) {
            std::fprintf(stderr, "[aiket_inject] runtime splice MISS -> cached %s\n", cached_cubin.c_str());
        }
    } else if (g_debug) {
        std::fprintf(stderr, "[aiket_inject] runtime splice HIT %s\n", cached_cubin.c_str());
    }
    g_cubin_path = cached_cubin;
    if (!g_patched_meta_out.empty()) {
        copy_file_exact(cached_meta, g_patched_meta_out);
    }
    if (!g_patched_cubin_out.empty()) {
        copy_file_exact(cached_cubin, g_patched_cubin_out);
    }
    return true;
}

bool name_matches_target_locked(const std::string& candidate) {
    if (!g_locked_kernel.empty()) {
        return candidate == g_locked_kernel;
    }
    if (g_target_kernel.empty()) {
        return false;
    }
    if (candidate == g_target_kernel) {
        g_locked_kernel = candidate;
        return true;
    }
    if (g_match_substr && candidate.find(g_target_kernel) != std::string::npos) {
        g_locked_kernel = candidate;
        return true;
    }
    return false;
}

bool is_target_function(CUfunction func, const char* symbol_name, std::string& out_exact_name) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (symbol_name != nullptr && name_matches_target_locked(symbol_name)) {
        out_exact_name = g_locked_kernel;
        if (func != nullptr) {
            g_known_target_funcs.insert(func);
        }
        return true;
    }
    if (func == nullptr) {
        return false;
    }
    if (g_known_target_funcs.count(func) > 0) {
        out_exact_name = g_locked_kernel;
        return true;
    }
    if (g_known_other_funcs.count(func) > 0) {
        return false;
    }
    const char* name = nullptr;
    CUresult st = cuFuncGetName(&name, func);
    if (g_debug) {
        std::fprintf(stderr, "[aiket_inject] check func=%p sym=%s st=%d name=%s target=%s\n",
                     static_cast<void*>(func), symbol_name != nullptr ? symbol_name : "<null>",
                     static_cast<int>(st), name != nullptr ? name : "<null>", g_target_kernel.c_str());
    }
    if (st == CUDA_SUCCESS && name != nullptr && name_matches_target_locked(name)) {
        g_known_target_funcs.insert(func);
        out_exact_name = g_locked_kernel;
        return true;
    }
    if (st == CUDA_SUCCESS && name != nullptr && g_match_substr && !g_locked_kernel.empty() &&
        std::string(name).find(g_target_kernel) != std::string::npos) {
        std::fprintf(stderr,
                     "[aiket_inject] note: skipping additional substring match %s (already locked to %s)\n",
                     name, g_locked_kernel.c_str());
    }
    g_known_other_funcs.insert(func);
    return false;
}

size_t count_func_params(CUfunction func) {
    if (g_has_orig_param_count) {
        return g_orig_param_count;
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

bool rewrite_launch_arguments(CUfunction orig_func, ContextState* state, void** orig_kernel_params,
                              void** orig_extra, void*** out_kernel_params, void*** out_extra);

ContextState* ensure_patched_context(CUcontext ctx, CUfunction orig_func,
                                     const std::string& exact_kernel_name,
                                     unsigned int shared_mem_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz,
                                     size_t& out_trace_bytes, void**& kernel_params, void**& extra,
                                     bool is_direct_launch, const CUlaunchConfig* config = nullptr) {
    if (g_auto_splice && !ensure_auto_spliced_cubin_locked(exact_kernel_name)) {
        return nullptr;
    }
    ContextState& state = g_contexts[ctx];
    if (state.device_ordinal < 0) {
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
            state.device_ordinal = static_cast<int>(dev);
            state.device_uuid = format_device_uuid(dev);
        }
    }
    if (state.patched_func == nullptr) {
        if (cuModuleLoadData(&state.module, g_cubin_bytes.data()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleLoadData failed for %s\n", g_cubin_path.c_str());
            return nullptr;
        }
        if (cuModuleGetFunction(&state.patched_func, state.module, exact_kernel_name.c_str()) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[aiket_inject] cuModuleGetFunction failed for %s\n", exact_kernel_name.c_str());
            return nullptr;
        }
    }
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
    size_t needed = static_cast<size_t>(total_warps * g_slab_bytes);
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
    if (!rewrite_launch_arguments(orig_func, &state, kernel_params, extra, &kernel_params, &extra)) {
        return nullptr;
    } else if (is_direct_launch && cluster == std::array<unsigned int, 3>{}) {
        state.cluster = {1, 1, 1};
    } else {
        state.cluster = cluster;
    }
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

bool rewrite_launch_arguments(CUfunction orig_func, ContextState* state,
                              void** orig_kernel_params, void** orig_extra,
                              void*** out_kernel_params, void*** out_extra) {
    size_t orig_n = count_func_params(orig_func);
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
        } else if (g_has_appended_param_offset) {
            appended_offset = g_appended_param_offset;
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

    std::ostringstream meta_ss;
    meta_ss << "{\n"
            << "  \"kernel\": \"" << json_escape(resolved) << "\",\n"
            << "  \"grid\": [" << state.grid[0] << ", " << state.grid[1] << ", " << state.grid[2] << "],\n"
            << "  \"block\": [" << state.block[0] << ", " << state.block[1] << ", " << state.block[2] << "],\n"
            << "  \"slab_bytes\": " << g_slab_bytes << ",\n"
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

void CUPTIAPI cupti_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                             CUpti_CallbackId cbid, const void* cbdata_raw) {
    if (g_in_internal_call) {
        return;
    }

    if (domain == CUPTI_CB_DOMAIN_RESOURCE && cbid == CUPTI_CBID_RESOURCE_MODULE_LOADED) {
        if (!g_auto_splice || cbdata_raw == nullptr) {
            return;
        }
        const auto* res = static_cast<const CUpti_ResourceData*>(cbdata_raw);
        const auto* mod = static_cast<const CUpti_ModuleResourceData*>(res->resourceDescriptor);
        if (mod == nullptr || mod->pCubin == nullptr || mod->cubinSize < 64) {
            return;
        }
        const auto* raw = reinterpret_cast<const uint8_t*>(mod->pCubin);
        if (!(raw[0] == 0x7f && raw[1] == 'E' && raw[2] == 'L' && raw[3] == 'F')) {
            return;
        }
        if (!g_target_kernel.empty() &&
            !buffer_contains_bytes(raw, mod->cubinSize,
                                   reinterpret_cast<const uint8_t*>(g_target_kernel.data()),
                                   g_target_kernel.size())) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        CapturedCubin entry;
        entry.module_id = mod->moduleId;
        entry.bytes.assign(raw, raw + mod->cubinSize);
        g_captured_cubins.push_back(std::move(entry));
        if (g_debug) {
            std::fprintf(stderr, "[aiket_inject] captured module_id=%u cubin_size=%zu\n",
                         mod->moduleId, mod->cubinSize);
        }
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

    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) &&
        cb->callbackSite == CUPTI_API_ENTER) {
        auto* params = const_cast<cuLaunchKernel_params*>(
            static_cast<const cuLaunchKernel_params*>(cb->functionParams));
        std::string exact_kernel;
        if (params == nullptr || !is_target_function(params->f, cb->symbolName, exact_kernel)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        void** new_kp = params->kernelParams;
        void** new_extra = params->extra;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, params->sharedMemBytes,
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
        std::string exact_kernel;
        if (params == nullptr || !is_target_function(params->f, cb->symbolName, exact_kernel)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        void** new_kp = params->kernelParams;
        void** new_extra = nullptr;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, params->sharedMemBytes,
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
        std::string exact_kernel;
        if (params == nullptr || params->config == nullptr ||
            !is_target_function(params->f, cb->symbolName, exact_kernel)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        size_t trace_bytes = 0;
        const CUlaunchConfig* cfg = params->config;
        void** new_kp = params->kernelParams;
        void** new_extra = params->extra;
        ContextState* state = ensure_patched_context(
            cb->context, params->f, exact_kernel, cfg->sharedMemBytes,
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
        std::string exact_kernel;
        if (params == nullptr || params->nodeParams == nullptr ||
            !is_target_function(params->nodeParams->func, cb->symbolName, exact_kernel)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        const CUDA_KERNEL_NODE_PARAMS_v1* orig = params->nodeParams;
        size_t trace_bytes = 0;
        void** new_kp = orig->kernelParams;
        void** new_extra = orig->extra;
        ContextState* state = ensure_patched_context(
            cb->context, orig->func, exact_kernel, orig->sharedMemBytes,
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
        std::string exact_kernel;
        if (params == nullptr || params->nodeParams == nullptr ||
            !is_target_function(params->nodeParams->func, cb->symbolName, exact_kernel)) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_in_internal_call = true;
        const CUDA_KERNEL_NODE_PARAMS_v2* orig = params->nodeParams;
        size_t trace_bytes = 0;
        void** new_kp = orig->kernelParams;
        void** new_extra = orig->extra;
        ContextState* state = ensure_patched_context(
            cb->context, orig->func, exact_kernel, orig->sharedMemBytes,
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
    bool expected = false;
    if (!g_initialized.compare_exchange_strong(expected, true)) {
        return 1;
    }
    const char* kernel = std::getenv("AIKET_TARGET_KERNEL");
    const char* match_substr = std::getenv("AIKET_KERNEL_MATCH_SUBSTR");
    const char* auto_splice = std::getenv("AIKET_AUTO_SPLICE");
    const char* cubin = std::getenv("AIKET_PATCHED_CUBIN");
    const char* slab = std::getenv("AIKET_SLAB_BYTES");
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
    g_auto_splice = (auto_splice != nullptr && std::strcmp(auto_splice, "1") == 0);
    g_match_substr = (match_substr != nullptr && std::strcmp(match_substr, "1") == 0);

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
        g_cubin_path = cubin;
        if (slab != nullptr) {
            g_slab_bytes = static_cast<size_t>(std::strtoull(slab, nullptr, 10));
        }
        if (orig_n_env != nullptr) {
            g_orig_param_count = static_cast<size_t>(std::strtoull(orig_n_env, nullptr, 10));
            g_has_orig_param_count = true;
        }
        if (param_off_env != nullptr) {
            g_appended_param_offset = static_cast<size_t>(std::strtoull(param_off_env, nullptr, 10));
            g_has_appended_param_offset = true;
        }
        if (!read_file_bytes(g_cubin_path, g_cubin_bytes)) {
            std::fprintf(stderr, "[aiket_inject] failed to read patched cubin: %s\n", g_cubin_path.c_str());
            return 0;
        }
    }

    CUptiResult st = cuptiSubscribe(&g_subscriber, cupti_callback, nullptr);
    if (st != CUPTI_SUCCESS) {
        std::fprintf(stderr, "[aiket_inject] cuptiSubscribe failed (%d)\n", static_cast<int>(st));
        return 0;
    }
    if (g_auto_splice) {
        cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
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
    return 1;
}
