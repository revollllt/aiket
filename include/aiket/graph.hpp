#pragma once

#include <cuda.h>
#include <cstddef>
#include <cstring>
#include <vector>

namespace aiket {

// Replace one top-level kernel node before (re)instantiation. Keep the original
// capture, inputs, outputs and workspaces alive; this function owns none of them.
// Pass an empty module and retain it until every graph/executable using it is
// destroyed. A successfully loaded module remains caller-owned even on failure.
// The CUDA context must be the graph's context. Packed arguments, zero/multiple
// target matches and changed parameter layouts are unsupported. Node edges and
// attributes stay on the same node. Existing graph executables are not updated.
inline CUresult replace_kernel(CUgraph graph, const char* symbol, const char* cubin_path,
                               CUmodule& module, const char*& operation) {
    std::size_t node_count = 0;
    operation = "cuGraphGetNodes";
    CUresult status = cuGraphGetNodes(graph, nullptr, &node_count);
    if (status != CUDA_SUCCESS) { return status; }
    std::vector<CUgraphNode> nodes(node_count);
    status = cuGraphGetNodes(graph, nodes.data(), &node_count);
    if (status != CUDA_SUCCESS) { return status; }
    CUgraphNode selected = nullptr;
    CUDA_KERNEL_NODE_PARAMS parameters{};
    unsigned matches = 0;
    for (CUgraphNode node : nodes) {
        CUgraphNodeType type;
        operation = "cuGraphNodeGetType";
        status = cuGraphNodeGetType(node, &type);
        if (status != CUDA_SUCCESS) { return status; }
        if (type != CU_GRAPH_NODE_TYPE_KERNEL) { continue; }
        CUDA_KERNEL_NODE_PARAMS candidate{};
        operation = "cuGraphKernelNodeGetParams";
        status = cuGraphKernelNodeGetParams(node, &candidate);
        if (status != CUDA_SUCCESS) { return status; }
        const char* name = nullptr;
        operation = "cuFuncGetName";
        status = cuFuncGetName(&name, candidate.func);
        if (status != CUDA_SUCCESS) { return status; }
        if (std::strcmp(name, symbol) != 0) { continue; }
        selected = node;
        parameters = candidate;
        ++matches;
    }
    operation = "Expected one top-level target with unpacked captured arguments";
    if (matches != 1 || parameters.kernelParams == nullptr) { return CUDA_ERROR_INVALID_VALUE; }
    operation = "cuModuleLoad";
    status = cuModuleLoad(&module, cubin_path);
    if (status != CUDA_SUCCESS) { return status; }
    CUfunction replacement;
    operation = "cuModuleGetFunction";
    status = cuModuleGetFunction(&replacement, module, symbol);
    if (status != CUDA_SUCCESS) { return status; }
    std::vector<void*> arguments;
    std::vector<std::vector<unsigned char>> values;
    for (std::size_t index = 0; ; ++index) {
        std::size_t old_offset, old_size, offset, size;
        operation = "cuFuncGetParamInfo(original)";
        status = cuFuncGetParamInfo(parameters.func, index, &old_offset, &old_size);
        if (status == CUDA_ERROR_INVALID_VALUE) { break; }
        if (status != CUDA_SUCCESS) { return status; }
        operation = "cuFuncGetParamInfo(replacement)";
        status = cuFuncGetParamInfo(replacement, index, &offset, &size);
        if (status != CUDA_SUCCESS) { return status; }
        operation = "Replacement changed an original parameter layout";
        if (offset != old_offset || size != old_size) { return CUDA_ERROR_INVALID_VALUE; }
        values.emplace_back(size);
        std::memcpy(values.back().data(), parameters.kernelParams[index], size);
        arguments.push_back(values.back().data());
    }
    std::size_t offset, size;
    operation = "Replacement has an unexpected parameter count";
    status = cuFuncGetParamInfo(replacement, arguments.size(), &offset, &size);
    if (status != CUDA_ERROR_INVALID_VALUE) {
        return status == CUDA_SUCCESS ? CUDA_ERROR_INVALID_VALUE : status;
    }
    for (CUfunction_attribute attribute : {CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                                          CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT}) {
        int value;
        operation = "cuFuncGetAttribute(original)";
        status = cuFuncGetAttribute(&value, attribute, parameters.func);
        if (status != CUDA_SUCCESS) { return status; }
        operation = "cuFuncSetAttribute(replacement)";
        status = cuFuncSetAttribute(replacement, attribute, value);
        if (status != CUDA_SUCCESS) { return status; }
    }
    operation = "cuFuncSetAttribute(dynamic shared memory)";
    status = cuFuncSetAttribute(replacement, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               parameters.sharedMemBytes);
    if (status != CUDA_SUCCESS) { return status; }
    parameters.func = replacement;
    parameters.kernelParams = arguments.data();
    operation = "cuGraphKernelNodeSetParams";
    status = cuGraphKernelNodeSetParams(selected, &parameters);
    if (status != CUDA_SUCCESS) { return status; }
    CUDA_KERNEL_NODE_PARAMS retained{};
    operation = "cuGraphKernelNodeGetParams(updated)";
    status = cuGraphKernelNodeGetParams(selected, &retained);
    if (status != CUDA_SUCCESS) { return status; }
    operation = "Replacement changed original argument bytes";
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (std::memcmp(retained.kernelParams[index], values[index].data(), values[index].size()) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    operation = nullptr;
    return CUDA_SUCCESS;
}

}  // namespace aiket
