"""Common for kernel_forge."""

from __future__ import annotations

from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline.config import effective_settings
from proofline.hardware.devices import GPU

_FAMILIES = ("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel")


_BACKENDS = ("triton", "cuda")


_LAUNCH_MODES = (
    "eager_triton_python",
    "eager_cpp_aot_launcher",
    "cuda_graph_capture",
    "pdl_cuda_graph_chain",
    "grouped_single_launch",
    "persistent_megakernel",
)


_REDUCTION_KINDS = ("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope")


def _resolve_gpu(gpu: GPU | str | None) -> GPU:
    if gpu is None:
        gpu = effective_settings("forge")["gpu"]
    return _resolve_gpu_shared(gpu, single_only=True, caller="kernel_forge")


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()
