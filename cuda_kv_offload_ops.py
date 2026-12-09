"""
cuda_kv_offload_ops.py - loader for cuda_kv_offload.cpp (pinned host blocks, capturable copies, graph memcpy resize).
"""
import os

from torch.utils.cpp_extension import load

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(CURRENT_DIR, "build_cuda_kv_offload")
H2D, D2H = 1, 2                                    # cudaMemcpyKind
_EXT = None


def get_offload_ext():
    global _EXT
    if _EXT is None:
        os.makedirs(BUILD_DIR, exist_ok=True)
        _EXT = load(name="cuda_kv_offload_ext", sources=[os.path.join(CURRENT_DIR, "cuda_kv_offload.cpp")],
                    build_directory=BUILD_DIR, extra_cflags=["/O2"], with_cuda=True, verbose=False)
    return _EXT


def alloc_pinned(nbytes):
    """Exact-size pinned (page-locked, UVA-mapped) host block as a CPU uint8 tensor."""
    return get_offload_ext().alloc_pinned(int(nbytes))
