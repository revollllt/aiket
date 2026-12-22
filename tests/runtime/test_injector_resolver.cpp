// Host-only resolver and injector initialization regression.
#include "../../aiket/runtime/aiket_inject.cpp"
#include <cassert>
#include <sys/stat.h>
#include <thread>

bool is_target_function(CUcontext ctx, CUfunction function, const char* symbol,
                        std::string& name, std::string& digest) {
    std::unique_lock<std::mutex> lock(g_mutex);
    return is_target_function_locked(lock, ctx, function, symbol, name, digest);
}

unsigned subscriptions = 0;
std::unordered_set<CUpti_CallbackId> driver_callbacks;
CUptiResult CUPTIAPI cuptiSubscribe(CUpti_SubscriberHandle*, CUpti_CallbackFunc, void*) {
    ++subscriptions;
    return CUPTI_SUCCESS;
}
CUptiResult CUPTIAPI cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain domain,
                                        CUpti_CallbackId id) {
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) assert(driver_callbacks.insert(id).second);
    return CUPTI_SUCCESS;
}
CUptiResult CUPTIAPI cuptiUnsubscribe(CUpti_SubscriberHandle) {
    std::abort();
}

#if CUDA_VERSION >= 12000
const auto lazy_kernel = reinterpret_cast<CUkernel>(23);
const auto cast_kernel = reinterpret_cast<CUfunction>(lazy_kernel);
unsigned kernel_name_lookups = 0, invalid_function_queries = 0;
#endif
const auto unknown_func = reinterpret_cast<CUfunction>(44);
const char* current_function_name = "same_symbol";
CUresult CUDAAPI cuFuncGetName(const char** name, CUfunction func) {
    if (func == unknown_func) return CUDA_ERROR_INVALID_HANDLE;
#if CUDA_VERSION >= 12000
    if (func == cast_kernel) {
        ++invalid_function_queries;
        return CUDA_ERROR_INVALID_HANDLE;
    }
#endif
    *name = current_function_name;
    return CUDA_SUCCESS;
}
#if CUDA_VERSION >= 12030
CUresult CUDAAPI cuKernelGetName(const char** name, CUkernel kernel) {
    ++kernel_name_lookups;
    if (kernel != lazy_kernel) return CUDA_ERROR_INVALID_HANDLE;
    *name = "kernel";
    return CUDA_SUCCESS;
}
#endif
CUresult CUDAAPI cuFuncGetModule(CUmodule*, CUfunction) {
    return CUDA_ERROR_INVALID_HANDLE;
}

#if CUDA_VERSION >= 12000
const auto lazy_ctx = reinterpret_cast<CUcontext>(21);
const auto lazy_lib = reinterpret_cast<CUlibrary>(22);
const auto lazy_func = reinterpret_cast<CUfunction>(24);
const auto lazy_mod = reinterpret_cast<CUmodule>(25);
std::vector<uint8_t> lazy_bytes;
CUresult lookup_status = CUDA_SUCCESS;
std::optional<LoadEvent> unload_during_lookup;
unsigned kernel_lookups = 0, module_lookups = 0;

void driver_call(CUpti_CallbackId id, const void* params, std::initializer_list<LoadEvent> loads,
                 CUresult status = CUDA_SUCCESS) {
    assert(!g_in_internal_call);
    assert(std::find(std::begin(load_callbacks), std::end(load_callbacks), id) != std::end(load_callbacks));
    CUpti_CallbackData cb{};
    cb.context = lazy_ctx;
    cb.functionParams = params;
    cb.callbackSite = CUPTI_API_ENTER;
    const size_t depth = pending_loads.size();
    record_load(id, cb);
    for (const auto& event : loads) {
        CUpti_ModuleResourceData mod{};
        mod.moduleId = event.id;
        mod.cubinSize = lazy_bytes.size();
        mod.pCubin = reinterpret_cast<const char*>(lazy_bytes.data());
        CUpti_ResourceData res{};
        res.context = event.context;
        res.resourceDescriptor = &mod;
        record_resource(CUPTI_CBID_RESOURCE_MODULE_LOADED, res);
        if (unload_during_lookup) {
            mod.moduleId = unload_during_lookup->id;
            res.context = unload_during_lookup->context;
            std::thread([&] { record_resource(CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING, res); }).join();
        }
    }
    cb.callbackSite = CUPTI_API_EXIT;
    cb.functionReturnValue = &status;
    record_load(id, cb);
    assert(pending_loads.size() == depth);
}

CUresult CUDAAPI cuKernelGetFunction(CUfunction* out, CUkernel kernel) {
    ++kernel_lookups;
    if (kernel != lazy_kernel) return CUDA_ERROR_INVALID_HANDLE;
    *out = lookup_status == CUDA_SUCCESS ? lazy_func : nullptr;
    if (g_in_internal_call) return lookup_status;
    if (g_materializing_owner) {
        std::string name, digest;
        assert(!is_target_function(lazy_ctx, lazy_func, "kernel", name, digest));
    }
    cuKernelGetFunction_params lookup{out, kernel};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, &lookup, {{lazy_ctx, 31}}, lookup_status);
    return lookup_status;
}
CUresult CUDAAPI cuLibraryGetModule(CUmodule* out, CUlibrary library) {
    ++module_lookups;
    *out = lazy_mod;
    cuLibraryGetModule_params lookup{out, library};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule, &lookup, {{lazy_ctx, 31}});
    return CUDA_SUCCESS;
}

#if CUDA_VERSION >= 12040
CUresult CUDAAPI cuLibraryGetKernelCount(unsigned* count, CUlibrary library) {
    assert(g_in_internal_call && library == lazy_lib);
    *count = 2;
    return CUDA_SUCCESS;
}
#endif

void test_lazy_materialization(const char* path) {
    assert(read_file_bytes(path, lazy_bytes));
    const auto digest = aiket::sha256(lazy_bytes.data(), lazy_bytes.size());
    g_auto_splice = false;
    g_target_kernel = "kernel";
    g_target_kernel_sha256.clear();
    g_target_cubin_sha256 = digest;
    g_locked_kernel.clear();
    g_locked_kernel_sha256.clear();
    std::string name, source;
    CUkernel kernel = lazy_kernel;
    CUfunction func = nullptr;
    CUmodule mod = nullptr;
    cuLibraryGetKernel_params get_kernel{&kernel, lazy_lib, "kernel"};
    cuModuleGetFunction_params get_func{&func, lazy_mod, "kernel"};
    auto reset = [] { g_identities.clear(); g_kernel_libraries.clear(); };

#if CUDA_VERSION >= 12040
    // DeepGEMM enumerates kernel handles before any context materializes its library.
    reset();
    CUkernel kernels[] = {reinterpret_cast<CUkernel>(26), kernel, reinterpret_cast<CUkernel>(28), nullptr};
    cuLibraryEnumerateKernels_params enumerate{kernels, 4, lazy_lib};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels, &enumerate, {});
    assert(g_kernel_libraries.size() == 2 && !g_kernel_libraries.count(kernels[2]));
    assert(cuKernelGetFunction(&func, kernel) == CUDA_SUCCESS);
    assert(is_target_function(lazy_ctx, func, "kernel", name, source));
#endif
    // A named kernel lookup likewise precedes materialization inside cuKernelGetFunction.
    reset();
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, &get_kernel, {});
    assert(cuKernelGetFunction(&func, kernel) == CUDA_SUCCESS);
    assert(is_target_function(lazy_ctx, func, "kernel", name, source));

    // SGLang materializes the library in cuLibraryGetModule.
    reset();
    assert(cuLibraryGetModule(&mod, lazy_lib) == CUDA_SUCCESS && mod == lazy_mod);
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, &get_func, {});
    assert(is_target_function(lazy_ctx, func, "kernel", name, source));

    // Direct launch with a CUkernel cast. A failed or invalidated lookup must remain retryable.
    reset();
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, &get_kernel, {});
    auto direct = reinterpret_cast<CUfunction>(kernel);
    kernel_lookups = 0;
    assert(!is_target_function(lazy_ctx, direct, "sibling", name, source) && kernel_lookups == 0);
    lookup_status = CUDA_ERROR_INVALID_HANDLE;
    assert(!is_target_function(lazy_ctx, direct, "kernel", name, source));
    lookup_status = CUDA_SUCCESS;
    unload_during_lookup = LoadEvent{lazy_ctx, 31};
    assert(!is_target_function(lazy_ctx, direct, "kernel", name, source));
    unload_during_lookup.reset();
    auto& state = g_identities.at(lazy_ctx);
    assert(state.matches.empty() && state.function_libraries.empty() && state.libraries.empty());
    unload_during_lookup = LoadEvent{lazy_ctx, 32};  // B unloads while A materializes in this same context.
    assert(is_target_function(lazy_ctx, direct, "kernel", name, source));
    unload_during_lookup.reset();
    assert(is_target_function(lazy_ctx, direct, "kernel", name, source) && kernel_lookups == 3);

    // A CUfunction associated with a library can force module lookup without casting handles.
    reset();
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, &get_kernel, {});
    cuKernelGetFunction_params get_function{&func, kernel};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, &get_function, {});
    module_lookups = 0;
    assert(is_target_function(lazy_ctx, func, "kernel", name, source) && module_lookups == 1);

    reset();
    unload_during_lookup = LoadEvent{lazy_ctx, 31};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, &get_func, {{lazy_ctx, 31}});
    assert(g_identities.at(lazy_ctx).modules.empty() && !is_target_function(lazy_ctx, func, "kernel", name, source));
    unload_during_lookup = LoadEvent{lazy_ctx, 32};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction, &get_func, {{lazy_ctx, 31}});
    unload_during_lookup.reset();
    assert(is_target_function(lazy_ctx, func, "kernel", name, source));
#if CUDA_VERSION >= 12040
    reset();
    unsigned count = 1;
    cuModuleGetFunctionCount_params mod_count{&count, lazy_mod};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunctionCount, &mod_count, {{lazy_ctx, 31}});
    CUfunction funcs[] = {func, nullptr};
    cuModuleEnumerateFunctions_params mod_enum{funcs, 2, lazy_mod};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuModuleEnumerateFunctions, &mod_enum, {});
    assert(g_identities.at(lazy_ctx).function_modules.size() == 1);
    assert(is_target_function(lazy_ctx, func, "kernel", name, source));

    // Only contexts with a single resource event have a proven library binding.
    reset();
    const auto other = reinterpret_cast<CUcontext>(27);
    cuLibraryGetKernelCount_params lib_count{&count, lazy_lib};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernelCount, &lib_count,
                {{lazy_ctx, 31}, {other, 32}, {lazy_ctx, 33}});
    assert(g_identities.at(lazy_ctx).libraries.empty());
    assert(g_identities.at(other).libraries.at(lazy_lib) == 32);
#endif
}
#endif

// Exercise driver callback entry/exit pairs with host-owned allocation IDs.
const auto original_func = reinterpret_cast<CUfunction>(41);
CUfunction graph_func = original_func;
const auto patched_func = reinterpret_cast<CUfunction>(42);
const auto target_node = reinterpret_cast<CUgraphNode>(43);
std::vector<CUgraphNode> graph_nodes{target_node};
CUcontext pushed_context = nullptr;
CUcontext primary_owner = nullptr;
int primary_refs = 0;
CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned* flags, int* active) {
    *flags = 0;
    *active = dev == 7;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* ctx, CUdevice dev) {
    assert(dev == 7);
    ++primary_refs;
    *ctx = primary_owner;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice dev) {
    assert(dev == 7);
    --primary_refs;
    return CUDA_SUCCESS;
}
CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
std::map<CUfunction, std::map<CUfunction_attribute, int>> attributes;
bool reject_attribute = false;
std::unordered_set<CUdeviceptr> allocations;
CUdeviceptr graph_address = 0;
CUdeviceptr cleared = 0;
unsigned context_syncs = 0, event_queries = 0, event_waits = 0;
CUresult event_status = CUDA_SUCCESS;
const auto completion_event = reinterpret_cast<CUevent>(80);
CUstream recorded_stream = nullptr;
bool device_updatable = false;
bool graph_reverted = false;
unsigned graph_argument = 123;
void* graph_params[] = {&graph_argument};
size_t packed_size = sizeof(graph_argument);
void* packed_params[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &graph_argument,
                         CU_LAUNCH_PARAM_BUFFER_SIZE, &packed_size, CU_LAUNCH_PARAM_END};
bool packed_graph = false;

void check_sync_unlocked() {
    std::thread([] {
        assert(g_mutex.try_lock());
        g_mutex.unlock();
    }).join();
}

CUresult CUDAAPI cuEventCreate(CUevent* event, unsigned flags) {
    assert(flags == CU_EVENT_DISABLE_TIMING);
    *event = completion_event;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
    assert(event == completion_event);
    recorded_stream = stream;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event, unsigned flags) {
    assert(event == completion_event && recorded_stream && stream != recorded_stream && flags == 0);
    assert(!cleared);
    ++event_waits;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventQuery(CUevent event) {
    assert(event == completion_event);
    check_sync_unlocked();
    ++event_queries;
    return event_status;
}
CUresult CUDAAPI cuEventDestroy(CUevent event) {
    assert(event == completion_event && event_status == CUDA_SUCCESS);
    recorded_stream = nullptr;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevice(CUdevice* device) { *device = 7; return CUDA_SUCCESS; }
CUresult CUDAAPI cuDeviceGetUuid(CUuuid*, CUdevice) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuCtxPushCurrent(CUcontext ctx) { pushed_context = ctx; return CUDA_SUCCESS; }
CUresult CUDAAPI cuCtxPopCurrent(CUcontext* ctx) { *ctx = pushed_context; pushed_context = nullptr; return CUDA_SUCCESS; }
CUresult CUDAAPI cuCtxSynchronize() {
    check_sync_unlocked();
    ++context_syncs;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamQuery(CUstream) { return CUDA_SUCCESS; }
CUcontext explicit_stream_context = nullptr;
CUresult CUDAAPI cuStreamGetCtx(CUstream stream, CUcontext* ctx) {
    assert(g_in_internal_call && stream != CU_STREAM_LEGACY && stream != CU_STREAM_PER_THREAD);
    *ctx = explicit_stream_context;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamIsCapturing(CUstream, CUstreamCaptureStatus* status) {
    *status = capture_status;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuModuleLoadData(CUmodule*, const void*) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuModuleUnload(CUmodule) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuModuleGetFunction(CUfunction* func, CUmodule, const char*) {
    *func = patched_func;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncGetParamInfo(CUfunction func, size_t index, size_t* offset, size_t* size) {
#if CUDA_VERSION >= 12000
    if (func == cast_kernel) {
        ++invalid_function_queries;
        return CUDA_ERROR_INVALID_HANDLE;
    }
#endif
    if (index >= (func == patched_func ? 2u : 1u)) return CUDA_ERROR_INVALID_VALUE;
    *offset = index ? 8 : 0;
    *size = index ? sizeof(CUdeviceptr) : sizeof(graph_argument);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncGetAttribute(int* value, CUfunction_attribute attr, CUfunction func) {
#if CUDA_VERSION >= 12000
    if (func == cast_kernel) {
        ++invalid_function_queries;
        return CUDA_ERROR_INVALID_HANDLE;
    }
#endif
    *value = attributes[func][attr];
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncSetAttribute(CUfunction func, CUfunction_attribute attr, int value) {
    if (reject_attribute) return CUDA_ERROR_INVALID_VALUE;
    attributes[func][attr] = value;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemAlloc(CUdeviceptr* address, size_t) {
    assert(!device_updatable);
    static CUdeviceptr next = 100;
    *address = ++next;
    allocations.insert(*address);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemFree(CUdeviceptr address) {
    assert(allocations.erase(address) == 1);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr address, unsigned char, size_t, CUstream) {
    assert(allocations.count(address));
    cleared = address;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoH(void* out, CUdeviceptr address, size_t bytes) {
    assert(allocations.count(address));
    std::memset(out, 0, bytes);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphGetNodes(CUgraph, CUgraphNode* nodes, size_t* count) {
    *count = graph_nodes.size();
    if (nodes) std::copy(graph_nodes.begin(), graph_nodes.end(), nodes);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode, CUgraphNodeType* type) {
    *type = CU_GRAPH_NODE_TYPE_KERNEL;
    return CUDA_SUCCESS;
}
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
CUresult CUDAAPI cuGraphKernelNodeGetAttribute(CUgraphNode node, CUkernelNodeAttrID attr, CUkernelNodeAttrValue* value) {
    assert(node == target_node && attr == CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE);
    value->deviceUpdatableKernelNode.deviceUpdatable = device_updatable;
    return CUDA_SUCCESS;
}
#endif
CUresult CUDAAPI cuGraphKernelNodeGetParams(CUgraphNode node, CUDA_KERNEL_NODE_PARAMS* params) {
    params->func = node == target_node ? graph_func : unknown_func;
    if (packed_graph) params->extra = packed_params;
    else params->kernelParams = graph_params;
    params->blockDimX = 32;
    params->gridDimX = 2;
    params->gridDimY = params->gridDimZ = params->blockDimY = params->blockDimZ = 1;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode node, const CUDA_KERNEL_NODE_PARAMS* params) {
    assert(node == target_node);
    if (params->func == graph_func) {
        assert(params->gridDimX == 2 && params->blockDimX == 32);
        assert(packed_graph ? !params->kernelParams && params->extra : params->kernelParams && !params->extra);
        if (packed_graph) assert(*static_cast<size_t*>(params->extra[3]) == sizeof(graph_argument));
        unsigned value;
        std::memcpy(&value, packed_graph ? params->extra[1] : params->kernelParams[0], sizeof(value));
        assert(value == 123);
        graph_reverted = true;
        return CUDA_SUCCESS;
    }
    assert(params->func == patched_func);
    if (packed_graph) {
        assert(*static_cast<size_t*>(params->extra[3]) == 8 + sizeof(CUdeviceptr));
        std::memcpy(&graph_address, static_cast<const uint8_t*>(params->extra[1]) + 8, sizeof(graph_address));
    } else {
        graph_address = *static_cast<CUdeviceptr*>(params->kernelParams[1]);
    }
    return CUDA_SUCCESS;
}

void test_capture_callbacks(const std::string& path) {
    g_splice_config_text = "{}";
    const auto immediate = make_cache_key("image", "kernel");
    assert(immediate != "image-d3015c11e77b0647");  // Old shared-lifetime schedule.
    g_splice_config_text = R"({"probe_schedule":"deferred"})";
    assert(make_cache_key("image", "kernel") != immediate);
    g_splice_config_text = "{}";
    g_patched_images.at("").param_count = 1;
    current_function_name = "kernel";
    CUcontext owner = reinterpret_cast<CUcontext>(51);
    auto caller = reinterpret_cast<CUcontext>(52);
    auto exec = reinterpret_cast<CUgraphExec>(53);
    CUpti_CallbackData cb{};
    cb.context = owner;
    uint64_t sync_generation = 0;
    cb.correlationData = &sync_generation;
    cb.symbolName = "kernel";
    auto callback = [&](CUpti_CallbackId id, const void* args, CUpti_ApiCallbackSite site, CUresult result = CUDA_SUCCESS) {
        cb.correlationId = id;
        cb.callbackSite = site;
        cb.functionParams = args;
        cb.functionReturnValue = &result;
        cupti_callback(nullptr, CUPTI_CB_DOMAIN_DRIVER_API, id, &cb);
    };
    cuGraphInstantiateWithFlags_params instantiate{&exec, reinterpret_cast<CUgraph>(54), 0};
#if CUDA_VERSION >= 12000
    assert(driver_callbacks.count(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel));
    assert(driver_callbacks.count(CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload));
#if CUDA_VERSION >= 12040
    assert(driver_callbacks.count(CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels));
#endif
    g_kernel_libraries.clear();
    CUkernel kernel = lazy_kernel;
    cuLibraryGetKernel_params get_kernel{&kernel, lazy_lib, "kernel"};
    callback(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, &get_kernel, CUPTI_API_ENTER);
    callback(CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel, &get_kernel, CUPTI_API_EXIT);
    assert(g_kernel_libraries.at(lazy_kernel) == lazy_lib);
    kernel_lookups = kernel_name_lookups = 0;
    graph_nodes.push_back(reinterpret_cast<CUgraphNode>(45));  // A second unresolved node prevents proving uniqueness.
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    assert(!graph_address && !kernel_name_lookups);
    graph_nodes.pop_back();
#endif
#ifdef CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE
    device_updatable = true;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    assert(!graph_address && allocations.empty());
    device_updatable = false;
#endif
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    graph_argument = 999;  // The template no longer holds the instantiated argument.
    auto& state = g_contexts.at(owner);
    assert(graph_address && !state.dirty && state.launch_generation == 0);
    cuLaunchKernel_params direct{};
    direct.gridDimY = direct.gridDimZ = direct.blockDimY = direct.blockDimZ = 1;
    direct.blockDimX = 32;
    const auto launch = CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz;
    auto submit = [&](unsigned grid, CUresult result) {
        direct.f = original_func;
        direct.kernelParams = graph_params;
        direct.gridDimX = grid;
        callback(launch, &direct, CUPTI_API_ENTER);
        assert(direct.f == patched_func && pending_launch);
        callback(launch, &direct, CUPTI_API_EXIT, result);
        assert(!pending_launch);
    };
    g_trace_dir.clear();
    g_trace_out = path + ".trace";
    g_meta_out = path + ".launch";
#if CUDA_VERSION >= 12000
    assert(!kernel_lookups && !kernel_name_lookups);
    // cudart can pass a CUkernel to cuLaunchKernelEx. Force argument discovery via the driver.
    g_patched_images.at("").param_count.reset();
    attributes[lazy_func][CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = 65536;
    CUlaunchConfig config{};
    config.gridDimX = 4;
    config.blockDimX = 32;
    config.gridDimY = config.gridDimZ = config.blockDimY = config.blockDimZ = 1;
    cuLaunchKernelEx_params extended{&config, cast_kernel, graph_params, nullptr};
    config.hStream = reinterpret_cast<CUstream>(57);
    explicit_stream_context = caller;
    callback(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz, &extended, CUPTI_API_ENTER);
    assert(!pending_launch && extended.f == cast_kernel && !kernel_lookups);
    explicit_stream_context = owner;
    lookup_status = CUDA_ERROR_CONTEXT_IS_DESTROYED;
    callback(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz, &extended, CUPTI_API_ENTER);
    assert(!pending_launch && extended.f == cast_kernel && extended.kernelParams == graph_params && kernel_lookups == 1);
    lookup_status = CUDA_SUCCESS;
    config.hStream = nullptr;
    callback(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz, &extended, CUPTI_API_ENTER);
    assert(extended.f == patched_func && pending_launch);
    assert(attributes[patched_func] == attributes[lazy_func]);
    assert(state.functions.at("").layout_owner == lazy_func);
    assert(g_tl_params.size() == 2 && extended.kernelParams[0] == &graph_argument);
    assert(*static_cast<CUdeviceptr*>(extended.kernelParams[1]) == pending_launch->launch.trace_buf);
    callback(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz, &extended, CUPTI_API_EXIT);
#else
    submit(4, CUDA_SUCCESS);
#endif
    auto first = state.last.trace_buf;
    submit(6, CUDA_ERROR_INVALID_VALUE);
    assert(state.dirty && state.last.trace_buf == first && state.launch_generation == 1);
    attributes[original_func][CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 50;
    attributes[original_func][CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH] = 2;
    callback(CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize, nullptr, CUPTI_API_ENTER);
    assert(sync_generation == 1);
    std::thread([&] { submit(8, CUDA_SUCCESS); }).join();
    callback(CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize, nullptr, CUPTI_API_EXIT);
    assert(state.dirty && !std::ifstream(g_meta_out));
    assert(state.last.cluster[0] == 2 && attributes[patched_func] == attributes[original_func]);
    submit(16, CUDA_SUCCESS);
    assert(!allocations.count(first) && allocations.count(graph_address));
    assert(state.last.grid[0] == 16 && state.launch_generation == 3);
    reject_attribute = true;
    attributes[original_func][CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED] = 1;
    direct.f = original_func;
    callback(launch, &direct, CUPTI_API_ENTER);
    assert(!pending_launch && direct.f == original_func);
    reject_attribute = false;
    cuGraphLaunch_params replay{reinterpret_cast<CUgraphExec>(55), nullptr};
    cleared = 0;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(!pending_launch && !cleared);
    replay.hGraph = exec;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(cleared == graph_address && state.last.grid[0] == 16);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    assert(state.last.grid[0] == 2 && state.last.trace_buf == graph_address && state.launch_generation == 4);
    assert(recorded_stream == CU_STREAM_LEGACY);
    cleared = 0;
    replay.hStream = reinterpret_cast<CUstream>(56);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(event_waits == 1 && !context_syncs && !state.dirty && cleared == graph_address);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT, CUDA_ERROR_INVALID_VALUE);
    assert(!state.dirty && state.launch_generation == 4);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    assert(state.dirty && recorded_stream == replay.hStream && event_waits == 1);

    attributes[original_func][CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 75;
    reject_attribute = true;
    cleared = 0;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(graph_reverted && !pending_launch && !cleared && !state.graphs.at(exec).enabled);
    reject_attribute = false;

    std::ofstream(g_trace_out) << "previous slab";
    std::ofstream(g_meta_out) << "previous metadata";
    const std::string staging = g_trace_out + ".tmp." + std::to_string(getpid());
    assert(mkdir(staging.c_str(), 0700) == 0);
    flush_context_locked(state);
    assert(state.dirty && !std::ifstream(g_meta_out));
    // The trace can be written while its metadata destination is unavailable.
    g_meta_out = path + "/missing/launch.json";
    flush_context_locked(state);
    assert(state.dirty && std::ifstream(g_trace_out));
    g_meta_out = path + ".launch";
    cuGraphExecDestroy_params destroy{exec};
    cb.context = caller;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, &destroy, CUPTI_API_EXIT);
    assert(!state.dirty && !allocations.count(graph_address) && state.graphs.empty());
    assert(!context_syncs && event_queries == 1 && !recorded_stream);
    assert(std::ifstream(g_meta_out));
    cb.context = owner;
#if CUDA_VERSION >= 12030
    // Graph nodes have no callback symbol. Resolve the name and keep the cast handle for rollback.
    std::string name, source;
    assert(is_target_function(owner, cast_kernel, nullptr, name, source) && name == "kernel");
    graph_func = cast_kernel;
    graph_argument = 123;
    graph_reverted = false;
    kernel_lookups = 0;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    assert(state.graphs.at(exec).original.func == cast_kernel && kernel_lookups == 1);
    graph_argument = 999;
    attributes[lazy_func][CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 50;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(pending_launch && cleared == graph_address && attributes[patched_func] == attributes[lazy_func]);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    lookup_status = CUDA_ERROR_CONTEXT_IS_DESTROYED;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(graph_reverted && !pending_launch && !state.graphs.at(exec).enabled);
    lookup_status = CUDA_SUCCESS;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, &destroy, CUPTI_API_EXIT);

    // Unloading a library in another context must stop replay without querying the stale handle.
    graph_argument = 123;
    graph_reverted = false;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    assert(state.dirty && state.last.trace_buf == graph_address);
    cuLibraryUnload_params unload{reinterpret_cast<CUlibrary>(58)};
    cb.context = caller;
    callback(CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload, &unload, CUPTI_API_EXIT);
    assert(state.dirty && state.graphs.at(exec).enabled && !state.graphs.at(exec).defer_free);
    cb.context = owner;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(pending_launch);
    cb.context = caller;
    unload.library = lazy_lib;
    callback(CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload, &unload, CUPTI_API_EXIT);
    cb.context = owner;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    assert(!pending_launch && !state.dirty);
    assert(!g_kernel_libraries.count(lazy_kernel) && !state.dirty);
    assert(!state.graphs.at(exec).enabled && state.graphs.at(exec).defer_free);
    kernel_lookups = kernel_name_lookups = 0;
    cleared = 0;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(!pending_launch && !cleared && !graph_reverted && !kernel_lookups && !kernel_name_lookups);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, &destroy, CUPTI_API_EXIT);
    assert(allocations.count(graph_address));
    graph_func = original_func;
#endif
    // Packed arguments must also survive changes to both the template and staging storage.
    packed_graph = true;
    graph_reverted = false;
    graph_argument = 123;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    graph_argument = 999;
    g_tl_extra_buf.clear();
    attributes[original_func][CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = 25;
    reject_attribute = true;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    assert(graph_reverted && !pending_launch);
    event_status = CUDA_ERROR_NOT_READY;
    const auto queries_before_destroy = event_queries;
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy, &destroy, CUPTI_API_EXIT);
    assert(event_queries == queries_before_destroy + 1 && allocations.count(graph_address));
    reject_attribute = false;

    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, &instantiate, CUPTI_API_EXIT);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_ENTER);
    callback(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &replay, CUPTI_API_EXIT);
    assert(state.dirty && state.last.trace_buf == graph_address);
    retire_graph(exec, false, target_node);
    assert(!state.dirty && !state.graphs.at(exec).enabled);

    g_source_recorder = true;
    capture_status = CU_STREAM_CAPTURE_STATUS_ACTIVE;
    callback(launch, &direct, CUPTI_API_ENTER);
    assert(!pending_launch && direct.f == original_func);
    capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    submit(3, CUDA_SUCCESS);
    callback(CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize, nullptr, CUPTI_API_ENTER);
    callback(CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize, nullptr, CUPTI_API_EXIT);
    assert(!state.dirty);
    const auto stream = state.last.stream;
    const auto thread_buffer = state.last.trace_buf;
    assert(stream == stream_key(CU_STREAM_PER_THREAD, false));
    std::thread([&] {
        assert(stream_key(nullptr, true) != stream);
        direct.hStream = CU_STREAM_PER_THREAD;
        submit(3, CUDA_SUCCESS);
        assert(state.last.stream != stream && state.last.trace_buf != thread_buffer);
    }).join();
    cb.context = caller;
    cuCtxDestroy_v2_params teardown{owner};
    callback(CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2, &teardown, CUPTI_API_ENTER);
    assert(!state.dirty && !pushed_context);
    state.dirty = true;
    primary_owner = owner;
    cuDevicePrimaryCtxRelease_params release{7};
    callback(CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease, &release, CUPTI_API_ENTER);
    assert(!state.dirty && !pushed_context && primary_refs == 0);
    state.dirty = true;
    cuDevicePrimaryCtxRetain_params retain{&owner, 7};
    callback(CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain, &retain, CUPTI_API_EXIT);
    cuDevicePrimaryCtxReset_v2_params reset{7};
    callback(CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset_v2, &reset, CUPTI_API_ENTER);
    assert(!state.dirty && !pushed_context);
}

int main(int argc, char** argv) {
    assert(argc == 5);
    const bool substr_mode = std::strcmp(argv[4], "substr") == 0;
    auto ctx = reinterpret_cast<CUcontext>(1);
    auto func = reinterpret_cast<CUfunction>(2);
    auto module_b = reinterpret_cast<CUmodule>(3);
    auto& state = g_identities[ctx];
    g_target_kernel = "same_symbol";
    g_target_kernel_sha256 = std::string(64, 'a');
    state.cubins[1] = {"module-a", {{g_target_kernel, g_target_kernel_sha256}}, {}};
    std::string name, source;
    // Only A has been observed. The launch belongs to B.
    assert(!is_target_function(ctx, func, "same_symbol", name, source));
    assert(!state.matches.count(func) && g_locked_kernel.empty());
    state.function_modules[func] = module_b;
    assert(!is_target_function(ctx, func, "same_symbol", name, source));
    assert(!state.matches.count(func));
    state.modules[module_b] = 2;
    state.cubins[2] = {"module-b", {{g_target_kernel, g_target_kernel_sha256}}, {}};
    assert(is_target_function(ctx, func, "same_symbol", name, source));

    // In a legacy capture the address can be recycled without an unload callback.
    g_target_kernel_sha256.clear();
    g_identities.clear();
    assert(is_target_function(ctx, func, "same_symbol", name, source));
    assert(!is_target_function(ctx, func, "other_symbol", name, source));
    current_function_name = "other_symbol";
    assert(!is_target_function(ctx, func, nullptr, name, source));
    current_function_name = "same_symbol";
    assert(is_target_function(ctx, func, nullptr, name, source));

    // ELF-only equality cannot override a null digest from disassembly during auto-splice.
    g_locked_kernel.clear();
    g_auto_splice = true;
    auto& linked = g_identities[ctx];
    linked.cubins[1] = {"module-a", {{g_target_kernel, "same-elf"}}, {}};
    linked.cubins[2] = {"module-b", {{g_target_kernel, "same-elf"}}, {}};
    auto module_a = reinterpret_cast<CUmodule>(4);
    auto func_a = reinterpret_cast<CUfunction>(5);
    linked.function_modules[func_a] = module_a;
    linked.function_modules[func] = module_b;
    linked.modules[module_a] = 1;
    linked.modules[module_b] = 2;
    // Exercise the same metadata reader used on both cache hits and freshly spliced images.
    const std::string digest(64, 'a');
    auto& patched = g_patched_images["module-a"];
    auto write_report = [&](const std::string& json_value, const char* slab = "96") {
        std::ofstream out(argv[1]);
        out << R"({"fixture":{"kernel":"sibling"},"kernel":"same_symbol","warp_slab_bytes":)" << slab
            << R"(,"appended_param_ordinal":0,"original_kernel_sha256":)" << json_value << "}";
    };
    for (const char* slab : {"24", "33", "2147483648", "18446744073709551616", "96.5"}) {
        write_report("null", slab);
        assert(!load_spliced_metadata_locked(argv[1], g_target_kernel, patched));
    }
    write_report("null");
    assert(!load_spliced_metadata_locked(argv[1], "sibling", patched));
    assert(load_spliced_metadata_locked(argv[1], g_target_kernel, patched));
    assert(is_target_function(ctx, func_a, "same_symbol", name, source));
    assert(g_locked_module_sha256 == "module-a" && g_locked_kernel_sha256.empty());
    assert(!is_target_function(ctx, func, "same_symbol", name, source));

    g_locked_kernel.clear();
    g_locked_module_sha256.clear();
    linked.matches.clear();
    write_report("\"" + digest + "\"");
    assert(load_spliced_metadata_locked(argv[1], g_target_kernel, patched));
    g_patched_images["module-b"] = patched;
    linked.cubins[1].kernel_digests[g_target_kernel] = digest;
    linked.cubins[2].kernel_digests[g_target_kernel] = digest;
    assert(is_target_function(ctx, func_a, "same_symbol", name, source) && source == "module-a");
    assert(is_target_function(ctx, func, "same_symbol", name, source) && source == "module-b");
    assert(g_locked_module_sha256.empty() && g_locked_kernel_sha256 == digest);
#if CUDA_VERSION >= 12000
    test_lazy_materialization(argv[2]);
#endif

    assert(setenv("AIKET_TARGET_KERNEL", "kernel", 1) == 0);
    assert(setenv("AIKET_PATCHED_CUBIN", argv[3], 1) == 0);
    assert(unsetenv("AIKET_AUTO_SPLICE") == 0);
    assert(unsetenv("AIKET_SLAB_BYTES") == 0);
    assert(InitializeInjection() == 0);
    for (const char* slab : {"", "-544", "+544", " 544", "544 ", "544junk", "24", "33", "2147483648",
                             "18446744073709551616"}) {
        assert(setenv("AIKET_SLAB_BYTES", slab, 1) == 0);
        assert(InitializeInjection() == 0);
    }
    assert(setenv("AIKET_SLAB_BYTES", "544", 1) == 0);
    assert(InitializeInjection() == 0);
    assert(setenv("AIKET_SLAB_BYTES", "552", 1) == 0);
    assert(setenv("AIKET_PATCHED_CUBIN", argv[2], 1) == 0);
    assert(InitializeInjection() == 0);
    assert(setenv("AIKET_PATCHED_CUBIN", argv[3], 1) == 0);
    assert(setenv("AIKET_TARGET_KERNEL", "unknown_kernel", 1) == 0);
    assert(InitializeInjection() == 0);
    assert(subscriptions == 0 && !g_patched_images.count(""));
    assert(setenv("AIKET_TARGET_KERNEL", "kernel", 1) == 0);
    if (substr_mode) {
        assert(setenv("AIKET_KERNEL_MATCH_SUBSTR", "1", 1) == 0);
    } else {
        assert(unsetenv("AIKET_KERNEL_MATCH_SUBSTR") == 0);
    }
    assert(setenv("AIKET_SLAB_BYTES", "544", 1) == 0);
    assert(InitializeInjection() == 0);
    assert(setenv("AIKET_SLAB_BYTES", "552", 1) == 0);
    assert(InitializeInjection() == 1);
    assert(subscriptions == 1 && g_patched_images.at("").slab_bytes == 552);
    assert(!g_patched_images.at("").bytes.empty());
    // Exact-kernel stride validation accepts patched kernel and rejects untouched sibling or stale cache stride.
    assert(image_stride_matches(g_patched_images.at(""), "kernel"));
    assert(!image_stride_matches(g_patched_images.at(""), "kernel_variant"));
    PatchedImage stale_cache = g_patched_images.at("");
    stale_cache.slab_bytes = 544;
    assert(!image_stride_matches(stale_cache, "kernel"));
    // Launching untouched sibling first in substring mode must not lock out the patched kernel.
    g_locked_kernel.clear();
    g_locked_module_sha256.clear();
    g_locked_kernel_sha256.clear();
    g_identities.clear();
    assert(!is_target_function(ctx, func, "kernel_variant", name, source));
    assert(g_locked_kernel.empty());
    assert(is_target_function(ctx, func, "kernel", name, source));
    assert(g_locked_kernel == "kernel");
    test_capture_callbacks(std::string(argv[1]) + "." + std::to_string(getpid()));
#if CUDA_VERSION >= 12000
    assert(!invalid_function_queries);
#endif
}
