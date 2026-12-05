#include <aiket/graph.hpp>
extern "C" CUresult aiket_graph_replace(CUgraph graph, const char* symbol, const char* image,
                                        CUmodule* module, const char** operation) {
    return aiket::replace_kernel(graph, symbol, image, *module, *operation);
}
