#include "emission_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::kernels::emission {
namespace {

std::string
slot(std::size_t index) {
    return "v" + std::to_string(index);
}

std::string
expression(const Instruction& instruction) {
    if (instruction.op == Op::Constant) {
        return "tl.full((), " + scalar(instruction.literal.value()) + ", tl.float32)";
    }
    const std::string x = slot(instruction.inputs.at(0));
    const auto binary = [&](const std::string& token) {
        return x + " " + token + " " + slot(instruction.inputs.at(1));
    };
    switch (instruction.op) {
    case Op::Add:
        return binary("+");
    case Op::Sub:
        return binary("-");
    case Op::Mul:
        return binary("*");
    case Op::Div:
        return binary("/");
    case Op::Gt:
        return binary(">");
    case Op::Ge:
        return binary(">=");
    case Op::Lt:
        return binary("<");
    case Op::Le:
        return binary("<=");
    case Op::Eq:
        return binary("==");
    case Op::Ne:
        return binary("!=");
    case Op::Neg:
        return "-" + x;
    case Op::Abs:
        return "tl.abs(" + x + ")";
    case Op::Square:
        return x + " * " + x;
    case Op::Sqrt:
        return "tl.sqrt(" + x + ")";
    case Op::Rsqrt:
        return "tl.rsqrt(" + x + ")";
    case Op::Relu:
        // A comparison with zero preserves negative zero and propagates NaN.
        return "tl.where(" + x + " < 0.0, 0.0, " + x + ")";
    case Op::Silu:
        return x + " * tl.sigmoid(" + x + ")";
    case Op::Gelu:
        return "0.5 * " + x + " * (1.0 + tl.erf(" + x + " * 0.7071067811865476))";
    case Op::Sigmoid:
        return "tl.sigmoid(" + x + ")";
    case Op::Tanh:
        return "tl.extra.cuda.libdevice.tanh(" + x + ")";
    case Op::Exp:
        return "tl.exp(" + x + ")";
    case Op::Log:
        return "tl.log(" + x + ")";
    case Op::Sin:
        return "tl.sin(" + x + ")";
    case Op::Cos:
        return "tl.cos(" + x + ")";
    case Op::Maximum:
    case Op::Minimum: {
        const std::string y = slot(instruction.inputs.at(1));
        const std::string test = binary(instruction.op == Op::Maximum ? ">=" : "<=");
        return "tl.where((" + x + " != " + x + ") | (" + test + "), " + x + ", " + y + ")";
    }
    case Op::Where:
        return "tl.where("
               + x
               + ", "
               + slot(instruction.inputs.at(1))
               + ", "
               + slot(instruction.inputs.at(2))
               + ")";
    case Op::Constant:
        break;
    }
    throw std::invalid_argument("Unknown Triton operation");
}

struct Launch {
    std::string parameters;
    std::string body;
    std::string setup;
};

std::string
compute(const KernelProgram& kernel, std::string& body) {
    std::size_t next = kernel.input_count;
    std::string result = "v0";
    for (const Instruction& instruction : kernel.program) {
        result = slot(next++);
        std::string code = expression(instruction);
        if (!comparison(instruction.op)) {
            // Preserve eager rounding points between fused FP16/BF16 operations.
            code = "(" + code + ").to(out.dtype.element_ty).to(tl.float32)";
        }
        if (instruction.op == Op::Tanh) {
            // The interpreter cannot call libdevice. A small-argument Padé
            // approximation avoids cancellation; exp(-2|x|) stays finite
            // in the tails. Native execution keeps CUDA's tanh intrinsic.
            const std::string x = slot(instruction.inputs.at(0));
            body += "        if _triton_interpret:\n";
            body += "            arg = " + x + "\n";
            body += R"(            small = tl.abs(arg) < 0.25
            z = tl.where(small, arg, 0.0)
            s = z * z
            near_zero = z * (105.0 + 10.0 * s) / (105.0 + (45.0 + s) * s)
            e = tl.exp(-2.0 * tl.abs(arg))
            tail = (1.0 - e) / (1.0 + e)
            t = tl.where(small, near_zero, tl.where(arg < 0.0, -tail, tail))
)";
            body += "            " + result + " = t.to(out.dtype.element_ty).to(tl.float32)\n";
            body += "        else:\n";
            body += "            " + result + " = " + code + "\n";
        } else {
            body += "        " + result + " = " + code + "\n";
        }
    }
    return result;
}

Launch
elementwise(const KernelProgram& kernel) {
    const bool weighted = kernel.family == KernelFamily::RmsNorm && kernel.bias;
    const std::size_t inputs = kernel.input_count - static_cast<std::size_t>(weighted);
    Launch launch;
    if (kernel.family == KernelFamily::Pointwise) {
        launch.parameters = "size";
        launch.body =
            R"(        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
)";
        launch.setup = R"(    size: int = args[0].numel()
    grid: tuple[int] = (triton.cdiv(size, block),)
)";
    } else {
        launch.parameters = "width";
        launch.body = R"(        col = tl.arange(0, BLOCK)
        offsets = tl.program_id(0).to(tl.int64) * width + col
        mask = col < width
)";
        launch.setup = R"(    width: int = args[0].shape[-1]
    grid: tuple[int] = (args[0].numel() // width,)
)";
    }
    launch.setup += "    out: torch.Tensor = torch.empty_like(args[0])\n";
    for (std::size_t i = 0; i < inputs; ++i) {
        const std::string index = std::to_string(i);
        std::string address = "offsets";
        // Broadcast axes surround one contiguous run of varying dimensions.
        // Divide out repetitions of each scalar, then wrap at the operand size.
        if (std::ranges::find(kernel.broadcast_inputs, i) != kernel.broadcast_inputs.end())
            address = "((offsets // span_" + index + ") % n_" + index + ")";
        launch.body += "        "
                       + slot(i)
                       + " = tl.load(x"
                       + index
                       + " + "
                       + address
                       + ", mask=mask, other=0.0).to(tl.float32)\n";
    }
    std::string result = compute(kernel, launch.body);
    // Re-mask after the prefix: at padded indices f(0) can be nonzero or NaN.
    if (kernel.family == KernelFamily::Softmax) {
        launch.body += "        row = tl.where(mask, " + result + ", -float('inf'))\n";
        launch.body += R"(        numerator = tl.exp(row - tl.max(row, axis=0))
        normalized = numerator / tl.sum(numerator, axis=0)
)";
        result = "normalized";
    } else if (kernel.family == KernelFamily::RmsNorm) {
        launch.parameters += ", epsilon";
        const std::string epsilon =
            kernel.epsilon ? scalar(*kernel.epsilon) : "torch.finfo(args[0].dtype).eps";
        launch.setup += "    epsilon: float = " + epsilon + "\n";
        launch.body += "        row = tl.where(mask, " + result + ", 0.0)\n";
        launch.body += R"(        variance = tl.sum(row * row, axis=0) / width
        normalized = row * tl.rsqrt(variance + epsilon)
)";
        result = "normalized";
        if (weighted) {
            launch.body += "        weight = tl.load(x"
                           + std::to_string(inputs)
                           + " + col, mask=mask, other=0.0).to(tl.float32)\n";
            result += " * weight";
        }
    }
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string index = std::to_string(i);
        launch.parameters += ", span_" + index + ", n_" + index;
        launch.setup += "    span_" + index + ": int = _span(args[0], args[" + index + "])\n";
        launch.setup += "    n_" + index + ": int = args[" + index + "].numel()\n";
    }
    launch.body += "        tl.store(out + offsets, " + result + ", mask=mask)\n";
    return launch;
}

Launch
gemm(const KernelProgram& kernel) {
    // A one-dimensional launch avoids the 65535 limit on the grid's y axis.
    const std::string rhs = kernel.transpose_b ? "col[None, :] * k + inner[:, None]"
                                               : "inner[:, None] * n + col[None, :]";
    Launch launch;
    launch.parameters = "m, n, k";
    launch.body = R"(        pid = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(n, BLOCK)
        row = (pid // tiles) * BLOCK + tl.arange(0, BLOCK)
        col = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
        for step in range(tl.cdiv(k, BLOCK)):
            inner = step * BLOCK + tl.arange(0, BLOCK)
            a = tl.load(x0 + row[:, None] * k + inner[None, :],
                        mask=(row[:, None] < m) & (inner[None, :] < k), other=0.0)
)";
    launch.body += "            b = tl.load(x1 + " + rhs + ",\n";
    launch.body +=
        R"(                        mask=(inner[:, None] < k) & (col[None, :] < n), other=0.0)
            acc = tl.dot(a, b, acc, input_precision='ieee')
)";
    if (kernel.bias)
        launch.body += "        acc = acc + tl.load(x2 + col, mask=col < n, other=0.0)[None, :]\n";
    launch.body += "        v0 = acc.to(out.dtype.element_ty).to(tl.float32)\n";
    const std::string result = compute(kernel, launch.body);
    launch.body += "        tl.store(out + row[:, None] * n + col[None, :], "
                   + result
                   + ",\n                 mask=(row[:, None] < m) & (col[None, :] < n))\n";
    launch.setup = "    m: int = args[0].shape[0]\n    k: int = args[0].shape[1]\n";
    launch.setup +=
        "    n: int = args[1].shape[" + std::to_string(kernel.transpose_b ? 0 : 1) + "]\n";
    launch.setup += R"(    grid: tuple[int] = (triton.cdiv(m, block) * triton.cdiv(n, block),)
    out: torch.Tensor = args[0].new_empty((m, n))
)";
    return launch;
}
} // namespace

std::string
triton(const KernelProgram& kernel, const std::string& key) {
    const Launch launch = kernel.family == KernelFamily::Gemm ? gemm(kernel) : elementwise(kernel);
    std::string source = R"(try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
)";
    if (std::ranges::any_of(kernel.program, [](const Instruction& step) {
            return step.op == Op::Tanh;
        })) {
        source += R"(    import os
    _runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    _triton_interpret = tl.constexpr(
        getattr(_runtime_knobs, "interpret", os.getenv("TRITON_INTERPRET") == "1")
    )

)";
    }
    source += "    @triton.jit\n    def _kernel_";
    source += key + "(";
    for (std::size_t i = 0; i < kernel.input_count; ++i)
        source += "x" + std::to_string(i) + ", ";
    source += "out, " + launch.parameters + ", BLOCK: tl.constexpr):\n" + launch.body;
    source += "\n\ndef _launch_"
              + key
              + "(args: tuple[torch.Tensor, ...], block: int, warps: int) -> torch.Tensor:\n"
              + launch.setup
              + "    _kernel_"
              + key
              + "[grid](*args, out, "
              + launch.parameters
              + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n    return out\n";
    return source;
}
} // namespace proofline::kernels::emission
