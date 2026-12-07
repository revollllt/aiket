// Host-only resolver regression. Link with unused injector callbacks stripped.
#include "../aiket/runtime/aiket_inject.cpp"
#include <cassert>
#include <thread>

const char* current_function_name = "same_symbol";
CUresult CUDAAPI cuFuncGetName(const char** name, CUfunction) {
    *name = current_function_name;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncGetModule(CUmodule*, CUfunction) {
    return CUDA_ERROR_INVALID_HANDLE;
}

#if CUDA_VERSION >= 12000
const auto lazy_ctx = reinterpret_cast<CUcontext>(21);
const auto lazy_lib = reinterpret_cast<CUlibrary>(22);
const auto lazy_kernel = reinterpret_cast<CUkernel>(23);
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
    if (g_materializing_owner) {
        std::string name, digest;
        assert(!is_target_function(lazy_ctx, lazy_func, "kernel", name, digest));
    }
    *out = lookup_status == CUDA_SUCCESS ? lazy_func : nullptr;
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
    CUkernel kernels[] = {reinterpret_cast<CUkernel>(26), kernel, nullptr};
    cuLibraryEnumerateKernels_params enumerate{kernels, 3, lazy_lib};
    driver_call(CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels, &enumerate, {});
    assert(g_kernel_libraries.size() == 2 && !g_kernel_libraries.count(nullptr));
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

int main(int argc, char** argv) {
    assert(argc == 3);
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
    auto write_report = [&](const std::string& json_value) {
        std::ofstream out(argv[1]);
        out << R"({"fixture":{"kernel":"sibling"},"kernel":"same_symbol","warp_slab_bytes":96,"appended_param_ordinal":0,"original_kernel_sha256":)"
            << json_value << "}";
    };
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
}
