// cuda_kv_offload.cpp - host-side helpers for the pinned-RAM Q8 KV cache (run_qwen3_nf4.py --kv-offload pinned).
//
//   alloc_pinned(nbytes)        one cudaHostAlloc block wrapped as a CPU uint8 tensor (freed with cudaFreeHost).
//                               torch's pinned caching allocator rounds every block up to a power of two (1.17 GiB
//                               of KV would take 2 GiB), so the cache is allocated here. With UVA the block is
//                               mapped: device_ptr() gives the address kernels write through.
//   memcpy_async(dst, src, n, kind)   cudaMemcpyAsync on the current stream (capturable into a CUDA graph).
//   graph_memcpy_nodes(graph)   the memcpy nodes of a captured graph: (node, dst, src, bytes, kind).
//   set_memcpy_sizes(exec, nodes, dsts, srcs, bytes, kind)   resizes those nodes in the instantiated graph
//                               (cudaGraphExecMemcpyNodeSetParams1D: applies to later launches only), so one
//                               graph copies exactly the filled tokens at every position.
//   graph_kernel_nodes(graph, func)   kernel nodes of a captured graph that launch `func` (a host stub address).
//   set_kernel_grid_x(exec, nodes, grid_x)   sets gridDim.x of those nodes in the instantiated graph (later
//                               launches only): the decode attention grid follows the live length (PROJECT_HANDOFF §4n).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x " failed: ", cudaGetErrorString(e_)); } while (0)

torch::Tensor alloc_pinned(int64_t nbytes) {
    TORCH_CHECK(nbytes > 0, "nbytes must be > 0");
    void* p = nullptr;
    CK(cudaHostAlloc(&p, (size_t)nbytes, cudaHostAllocDefault));
    return torch::from_blob(p, {nbytes}, [](void* q) { cudaFreeHost(q); },
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
}

int64_t device_ptr(torch::Tensor host) {
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, host.data_ptr(), 0));
    return (int64_t)(uintptr_t)d;
}

static cudaMemcpyKind to_kind(int64_t kind) {
    TORCH_CHECK(kind >= 0 && kind <= 4, "bad cudaMemcpyKind");
    return (cudaMemcpyKind)kind;
}

void memcpy_async(int64_t dst, int64_t src, int64_t nbytes, int64_t kind) {
    if (nbytes <= 0) return;
    CK(cudaMemcpyAsync((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, (size_t)nbytes, to_kind(kind),
                       at::cuda::getCurrentCUDAStream()));
}

std::vector<std::vector<int64_t>> graph_memcpy_nodes(int64_t graph) {
    cudaGraph_t g = (cudaGraph_t)(uintptr_t)graph;
    size_t n = 0;
    CK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) CK(cudaGraphGetNodes(g, nodes.data(), &n));
    std::vector<std::vector<int64_t>> out;
    for (auto node : nodes) {
        cudaGraphNodeType t;
        CK(cudaGraphNodeGetType(node, &t));
        if (t != cudaGraphNodeTypeMemcpy) continue;
        cudaMemcpy3DParms p{};
        CK(cudaGraphMemcpyNodeGetParams(node, &p));
        const int64_t bytes = (int64_t)(p.extent.width * p.extent.height * p.extent.depth);
        out.push_back({(int64_t)(uintptr_t)node, (int64_t)(uintptr_t)p.dstPtr.ptr, (int64_t)(uintptr_t)p.srcPtr.ptr,
                       bytes, (int64_t)p.kind});
    }
    return out;
}

void set_memcpy_sizes(int64_t exec, const std::vector<int64_t>& nodes, const std::vector<int64_t>& dsts,
                      const std::vector<int64_t>& srcs, const std::vector<int64_t>& bytes, int64_t kind) {
    TORCH_CHECK(nodes.size() == dsts.size() && nodes.size() == srcs.size() && nodes.size() == bytes.size(),
                "length mismatch");
    cudaGraphExec_t e = (cudaGraphExec_t)(uintptr_t)exec;
    for (size_t i = 0; i < nodes.size(); ++i) {
        TORCH_CHECK(bytes[i] > 0, "a captured memcpy node cannot be resized to 0 bytes");
        CK(cudaGraphExecMemcpyNodeSetParams1D(e, (cudaGraphNode_t)(uintptr_t)nodes[i], (void*)(uintptr_t)dsts[i],
                                              (const void*)(uintptr_t)srcs[i], (size_t)bytes[i], to_kind(kind)));
    }
}

std::vector<int64_t> graph_kernel_nodes(int64_t graph, int64_t func) {
    cudaGraph_t g = (cudaGraph_t)(uintptr_t)graph;
    size_t n = 0;
    CK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) CK(cudaGraphGetNodes(g, nodes.data(), &n));
    std::vector<int64_t> out;
    for (auto node : nodes) {
        cudaGraphNodeType t;
        CK(cudaGraphNodeGetType(node, &t));
        if (t != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess) {   // driver-API launches (cuBLAS): not ours
            cudaGetLastError();
            continue;
        }
        if ((int64_t)(uintptr_t)p.func == func) out.push_back((int64_t)(uintptr_t)node);
    }
    return out;
}

void set_kernel_grid_x(int64_t exec, const std::vector<int64_t>& nodes, int64_t grid_x) {
    TORCH_CHECK(grid_x > 0, "grid_x must be > 0");
    cudaGraphExec_t e = (cudaGraphExec_t)(uintptr_t)exec;
    for (int64_t nd : nodes) {
        cudaGraphNode_t node = (cudaGraphNode_t)(uintptr_t)nd;
        cudaKernelNodeParams p{};
        CK(cudaGraphKernelNodeGetParams(node, &p));      // the template node's arguments (owned by the graph)
        p.gridDim.x = (unsigned)grid_x;
        CK(cudaGraphExecKernelNodeSetParams(e, node, &p));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_pinned", &alloc_pinned, "cudaHostAlloc block as a CPU uint8 tensor");
    m.def("device_ptr", &device_ptr, "device address of a mapped pinned tensor");
    m.def("memcpy_async", &memcpy_async, "cudaMemcpyAsync on the current stream");
    m.def("graph_memcpy_nodes", &graph_memcpy_nodes, "memcpy nodes of a cudaGraph_t: (node, dst, src, bytes, kind)");
    m.def("set_memcpy_sizes", &set_memcpy_sizes, "resize memcpy nodes of an instantiated graph");
    m.def("graph_kernel_nodes", &graph_kernel_nodes, "kernel nodes of a cudaGraph_t that launch the given function");
    m.def("set_kernel_grid_x", &set_kernel_grid_x, "set gridDim.x of kernel nodes of an instantiated graph");
}
