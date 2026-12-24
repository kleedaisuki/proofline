#include "emission_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::kernels::emission {

std::string
cuda_prelude() {
    // Header-free NVRTC kernels also run on hosts with a runtime-only CUDA install.
    return R"CUDA(
_cuda_storage: str = r"""
#if PRECISION == 32
using scalar = float;
__device__ float decode(float x) { return x; }
__device__ float encode(float x) { return x; }
#define EPS 1.1920928955078125e-7f
#elif PRECISION == 16
using scalar = unsigned short;
__device__ float decode(scalar x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
}
__device__ scalar encode(float x) {
    scalar y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
#define EPS 0.0009765625f
#else
using scalar = unsigned short;
__device__ float decode(scalar x) { return __uint_as_float((unsigned)x << 16); }
__device__ scalar encode(float x) {
    scalar y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
#define EPS 0.0078125f
#endif
__device__ float rounded(float x) { return decode(encode(x)); }
"""
_cuda_reduction: str = r"""
template<bool Max>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float t = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, t) : x + t;
    }
    if ((tid & 31) == 0) partial[tid / 32] = x;
    __syncthreads();
    if (tid < 32) {
        x = tid < blockDim.x / 32 ? partial[tid] : (Max ? -__int_as_float(0x7f800000) : 0.f);
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float t = __shfl_down_sync(0xffffffff, x, d);
            x = Max ? fmaxf(x, t) : x + t;
        }
        if (tid == 0) partial[0] = x;
    }
    __syncthreads();
    return partial[0];
}
"""
)CUDA";
}

namespace {

std::string
expression(const Instruction& instruction) {
    if (instruction.op == Op::Constant)
        return scalar(instruction.literal.value()) + "f";
    const std::string x = "v" + std::to_string(instruction.inputs.at(0));
    const std::string y =
        instruction.inputs.size() < 2 ? "" : "v" + std::to_string(instruction.inputs[1]);
    switch (instruction.op) {
    case Op::Neg:
        return "(-" + x + ")";
    case Op::Abs:
        return "fabsf(" + x + ")";
    case Op::Square:
        return "(" + x + " * " + x + ")";
    case Op::Sqrt:
        return "sqrtf(" + x + ")";
    case Op::Rsqrt:
        return "rsqrtf(" + x + ")";
    case Op::Exp:
        return "expf(" + x + ")";
    case Op::Log:
        return "logf(" + x + ")";
    case Op::Sin:
        return "sinf(" + x + ")";
    case Op::Cos:
        return "cosf(" + x + ")";
    case Op::Tanh:
        return "tanhf(" + x + ")";
    case Op::Relu:
        return "(" + x + " < 0.0f ? 0.0f : " + x + ")";
    case Op::Sigmoid:
        return "(1.0f / (1.0f + expf(-" + x + ")))";
    case Op::Silu:
        return "(" + x + " / (1.0f + expf(-" + x + ")))";
    case Op::Gelu:
        return "(0.5f * " + x + " * (1.0f + erff(" + x + " * 0.7071067811865476f)))";
    case Op::Add:
        return "(" + x + " + " + y + ")";
    case Op::Sub:
        return "(" + x + " - " + y + ")";
    case Op::Mul:
        return "(" + x + " * " + y + ")";
    case Op::Div:
        return "(" + x + " / " + y + ")";
    case Op::Gt:
        return "(" + x + " > " + y + ")";
    case Op::Ge:
        return "(" + x + " >= " + y + ")";
    case Op::Lt:
        return "(" + x + " < " + y + ")";
    case Op::Le:
        return "(" + x + " <= " + y + ")";
    case Op::Eq:
        return "(" + x + " == " + y + ")";
    case Op::Ne:
        return "(" + x + " != " + y + ")";
    case Op::Maximum:
    case Op::Minimum: {
        const std::string cmp = instruction.op == Op::Maximum ? " >= " : " <= ";
        return "((isnan(" + x + ") || " + x + cmp + y + ") ? " + x + " : " + y + ")";
    }
    case Op::Where:
        return "(" + x + " ? " + y + " : v" + std::to_string(instruction.inputs.at(2)) + ")";
    case Op::Constant:
        break;
    }
    throw std::invalid_argument("Unknown CUDA operation");
}

std::string
values(const KernelProgram& kernel, const std::string& indent) {
    // Round at each eager-visible scalar operation. A GEMM epilogue receives
    // the product in slot zero, while a learned RMS weight is consumed last.
    const std::string sep = ";\n" + indent;
    std::string code;
    if (kernel.family == KernelFamily::Gemm) {
        code = kernel.bias ? "float v0 = rounded(acc[s] + decode(x2[col]))"
                           : "float v0 = rounded(acc[s])";
        code += sep;
    } else {
        const bool scale = kernel.family == KernelFamily::RmsNorm && kernel.bias;
        for (std::size_t i = 0; i < kernel.input_count - scale; ++i) {
            const std::string id = std::to_string(i);
            const auto& broadcasts = kernel.broadcast_inputs;
            const std::string index = std::ranges::find(broadcasts, i) == broadcasts.end()
                                          ? "idx"
                                          : "(idx / span_" + id + ") % n_" + id;
            code += "float v" + id + " = decode(x" + id + "[" + index + "])" + sep;
        }
    }
    std::size_t slot = kernel.input_count;
    for (const Instruction& ins : kernel.program) {
        const std::string id = std::to_string(slot++);
        const std::string expr = expression(ins);
        if (comparison(ins.op))
            code += "bool v" + id + " = " + expr + sep;
        else
            code += "float v" + id + " = rounded(" + expr + ")" + sep;
    }
    return code + "float value = v" + std::to_string(kernel.program.empty() ? 0 : slot - 1) + ";";
}

std::string
signature(const KernelProgram& kernel, const std::string& dims) {
    std::string code = "\nextern \"C\" __global__ void region(";
    for (std::size_t i = 0; i < kernel.input_count; ++i)
        code += "const scalar* x" + std::to_string(i) + ", ";
    return code + "scalar* out, " + dims + ") {";
}

struct Region {
    std::string body;
    std::string setup;
    std::string arguments;
};

// Keep C++ parameters and host-side scalar arguments in the same order.
// The dispatcher checks the broadcast domain before computing these spans.
struct Broadcast {
    std::string parameters;
    std::string arguments;

    explicit Broadcast(const KernelProgram& kernel) {
        for (const std::size_t index : kernel.broadcast_inputs) {
            const std::string id = std::to_string(index);
            parameters += ", int span_" + id + ", int n_" + id;
            arguments += " _span(args[0], args[" + id + "]), args[" + id + "].numel(),";
        }
    }
};

Region
pointwise(const KernelProgram& kernel) {
    const Broadcast broadcast(kernel);
    return {
        signature(kernel, "int n" + broadcast.parameters)
            + R"CUDA(
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    )CUDA"
            + values(kernel, "    ")
            + R"CUDA(
    out[idx] = encode(value);
}
)CUDA",
        "    n: int = x.numel()\n",
        R"CUDA(tuple(x.shape), (n,)CUDA"
            + broadcast.arguments
            + R"CUDA(), (n + block - 1) // block, block))CUDA"
    };
}

Region
reduction(const KernelProgram& kernel) {
    const Broadcast broadcast(kernel);
    const bool softmax = kernel.family == KernelFamily::Softmax;
    const std::string initial = softmax ? "-__int_as_float(0x7f800000)" : "0.f";
    const std::string update = softmax ? "fmaxf(acc, value)" : "acc + value * value";
    const std::string epsilon = kernel.epsilon ? scalar(*kernel.epsilon) + "f" : "EPS";
    const std::string post =
        softmax ? R"CUDA(float maximum = reduce<true>(acc);
    float total = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        row[j] = expf(row[j] - maximum);
        total += row[j];
    }
    float inv = 1.f / reduce<false>(total);)CUDA"
                : "float inv = rsqrtf(reduce<false>(acc) / width + " + epsilon + ");";
    const std::string weight =
        kernel.bias ? " * decode(x" + std::to_string(kernel.input_count - 1) + "[j])" : "";
    return {
        signature(kernel, "int width" + broadcast.parameters)
            + R"CUDA(
    extern __shared__ float row[];
    unsigned start = blockIdx.x * width;
    float acc = )CUDA"
            + initial
            + R"CUDA(;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        unsigned idx = start + j;
        )CUDA"
            + values(kernel, "        ")
            + R"CUDA(
        row[j] = value;
        acc = )CUDA"
            + update
            + R"CUDA(;
    }
    )CUDA"
            + post
            + R"CUDA(
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        out[start + j] = encode(row[j] * inv)CUDA"
            + weight
            + R"CUDA();
}
)CUDA",
        "    width: int = x.shape[-1]\n",
        R"CUDA(tuple(x.shape), (width,)CUDA" + broadcast.arguments + R"CUDA(), x.numel() // width,
                     32 * warps, shared_bytes=width * 4))CUDA"
    };
}

Region
gemm(const KernelProgram& kernel, bool graph) {
    // Flatten tile coordinates to avoid grid-y overflow for tall matrices.
    const std::string b_index = kernel.transpose_b ? "col * k + b_row" : "b_row * n + col";
    const std::string dim = kernel.transpose_b ? "0" : "1";
    return {
        signature(kernel, "int m, int n, int k")
            + R"CUDA(
    __shared__ float a[TILE][TILE];
    __shared__ float b[TILE][TILE];
    unsigned tiles_n = (n + TILE - 1u) / TILE;
    unsigned first = blockIdx.x / tiles_n * TILE;
    unsigned tx = threadIdx.x % TILE;
    unsigned ty = threadIdx.x / TILE;
    unsigned col = blockIdx.x % tiles_n * TILE + tx;
    float acc[TILE/8] = {};
    for (unsigned base = 0; base < k; base += TILE) {
        #pragma unroll
        for (int s = 0; s < TILE/8; ++s) {
            unsigned y = ty + 8*s, row = first + y, b_row = base + y;
            a[y][tx] = row < m && base + tx < k ? decode(x0[row*k + base + tx]) : 0.f;
            b[y][tx] = b_row < k && col < n ? decode(x1[)CUDA"
            + b_index
            + R"CUDA(]) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t)
            #pragma unroll
            for (int s = 0; s < TILE/8; ++s)
                acc[s] = fmaf(a[ty + 8*s][t], b[t][tx], acc[s]);
        __syncthreads();
    }
    #pragma unroll
    for (int s = 0; s < TILE/8; ++s) {
        unsigned row = first + ty + 8*s;
        if (row < m && col < n) {
            )CUDA"
            + values(kernel, "            ")
            + R"CUDA(
            out[row*n + col] = encode(value);
        }
    }
}
)CUDA",
        (graph ? std::string("    k: int = x.shape[-1]\n    m: int = x.numel() // k\n")
               : std::string("    m, k = x.shape\n"))
            + R"CUDA(    n: int = args[1].shape[)CUDA"
            + dim
            + R"CUDA(]
    grid: int = ((m + block - 1) // block) * ((n + block - 1) // block)
)CUDA",
        std::string(graph ? "(*x.shape[:-1], n)" : "(m, n)")
            + ", (m, n, k), grid, 8 * block, tile=block)"
    };
}

std::string
launcher(const KernelProgram& kernel, const std::string& key, bool graph) {
    const bool row =
        kernel.family == KernelFamily::Softmax || kernel.family == KernelFamily::RmsNorm;
    const Region region = row                                   ? reduction(kernel)
                          : kernel.family == KernelFamily::Gemm ? gemm(kernel, graph)
                                                                : pointwise(kernel);
    const std::string name = "_cuda_" + key;
    const std::string prelude = row ? "_cuda_storage + _cuda_reduction" : "_cuda_storage";
    return "\n"
           + name
           + ": str = "
           + prelude
           + " + r\"\"\""
           + region.body
           + "\"\"\"\n\n\n"
           + (graph ? "@_cuda_site\n" : "")
           + "def _launch_"
           + key
           + "(args: tuple[torch.Tensor, ...], block: int, warps: int) -> "
           + (graph ? "_CudaPrepared" : "torch.Tensor")
           + ":\n    source: str = "
           + name
           + "\n    x: torch.Tensor = args[0]\n"
           + region.setup
           + (graph ? "    return _cuda_prepare(source, args, "
                    : "    return _cuda_run(source, args, ")
           + region.arguments
           + "\n";
}

} // namespace

std::string
cuda(const KernelProgram& kernel, const std::string& key) {
    return launcher(kernel, key, false);
}

std::string
cuda_graph_launcher(const KernelProgram& kernel, const std::string& key) {
    return launcher(kernel, key, true);
}

std::string
cuda_graph_runtime() {
    return R"PY(
_CudaOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
_CudaPrepared = tuple[_CudaOutput, Callable[[tuple[torch.Tensor, ...]], _CudaOutput]]


def _cuda_context() -> int:
    return int(_cuda_value(_cuda_driver().cuCtxGetCurrent(), "current context"))


def _cuda_stream_handle(index: int) -> int:
    return torch.cuda.current_stream(index).cuda_stream


_cuda_stream = getattr(torch._C, "_cuda_getCurrentRawStream", _cuda_stream_handle)


class _CudaParams(_cuda_threading.local):
    # cuLaunchKernel copies its parameters before returning, but the binding
    # can release the GIL during the call. Each thread owns its pointer slots.
    def __init__(self, count: int, dims: tuple[int, ...]) -> None:
        self.pointers = (_cuda_ct.c_void_p * count)()
        self.scalars = (_cuda_ct.c_int * len(dims))(*dims)
        self.params = (_cuda_ct.c_void_p * (count + len(dims)))(
            *(_cuda_ct.addressof(self.pointers) + i * _cuda_ct.sizeof(_cuda_ct.c_void_p)
              for i in range(count)),
            *(_cuda_ct.addressof(self.scalars) + j * _cuda_ct.sizeof(_cuda_ct.c_int)
              for j in range(len(dims))),
        )
        self.packet = self.pointers, _cuda_ct.addressof(self.params)


def _cuda_prepare(
    source: str, args: tuple[torch.Tensor, ...], shape: tuple[int, ...],
    dims: tuple[int, ...], grid: int, threads: int, tile: int = 0, shared_bytes: int = 0,
    *, outputs: int = 1,
) -> _CudaPrepared:
    # The first call compiles, loads and executes exactly once. The enclosing
    # site owns the device scope and specializes by context, dtype and shapes.
    x: torch.Tensor = args[0]
    paired: bool = outputs == 2
    # _cuda_run supplies the last pointer. For a paired region, insert the
    # first destination immediately before it, preserving the device ABI.
    cold: tuple[torch.Tensor, ...] = (*args, x.new_empty(shape)) if paired else args
    out: torch.Tensor = _cuda_run(source, cold, shape, dims, grid, threads, tile, shared_bytes)
    device: int = x.get_device()
    function: Any = _cuda_functions[_cuda_context(), source, x.dtype, tile][1]
    driver: _CudaModule = _cuda_driver()
    launch: Any = driver.cuLaunchKernel
    stream: Any = driver.CUstream
    params: _CudaParams = _CudaParams(len(cold) + 1, dims)

    def warmed(inputs: tuple[torch.Tensor, ...]) -> _CudaOutput:
        if paired:
            first: torch.Tensor = inputs[0].new_empty(shape)
        result: torch.Tensor = inputs[0].new_empty(shape)
        current: Any = stream(_cuda_stream(device))
        pointers, address = params.packet
        for i, value in enumerate(inputs):
            pointers[i] = value.data_ptr()
        if paired:
            pointers[-2] = first.data_ptr()
        pointers[-1] = result.data_ptr()
        status = launch(function, grid, 1, 1, threads, 1, 1, shared_bytes, current, address, 0)
        if status[0] != 0:
            _cuda_value(status, "launch region")
        return (first, result) if paired else result

    return ((cold[-1], out) if paired else out), warmed


def _cuda_site(prepare: Callable[..., _CudaPrepared]) -> Callable[..., torch.Tensor]:
    def launch(args: tuple[torch.Tensor, ...], block: int, warps: int) -> torch.Tensor:
        return prepare(args, block, warps)[0]
    launch.prepare = prepare
    return launch
)PY";
}

} // namespace proofline::kernels::emission
