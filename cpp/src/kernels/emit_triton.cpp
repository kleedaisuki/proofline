#include "emission_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::kernels::emission {

std::string
triton_offset(const std::string& index, const std::string& indent) {
    const std::string layout = "LAYOUT[" + index + "]";
    const std::string row = "row_" + index;
    return indent
           + row
           + " = offsets // "
           + layout
           + "[2]\n"
           + indent
           + "if "
           + layout
           + "[4] > 0:\n"
           + indent
           + "    "
           + row
           + " = "
           + row
           + " % "
           + layout
           + "[4]\n"
           + indent
           + "offset_"
           + index
           + " = "
           + row
           + " * "
           + layout
           + "[3] + (offsets % "
           + layout
           + "[1]) * "
           + layout
           + "[0]\n";
}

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
    std::string allocation;
};

std::string
compute(const KernelProgram& kernel, std::string& body, std::string_view indent = "        ") {
    const auto line = [&](std::string_view text) {
        body.append(indent).append(text).push_back('\n');
    };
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
            line("if _triton_interpret:");
            line("    arg = " + x);
            line("    small = tl.abs(arg) < 0.25");
            line("    z = tl.where(small, arg, 0.0)");
            line("    s = z * z");
            line("    near_zero = z * (105.0 + 10.0 * s) / (105.0 + (45.0 + s) * s)");
            line("    e = tl.exp(-2.0 * tl.abs(arg))");
            line("    tail = (1.0 - e) / (1.0 + e)");
            line("    t = tl.where(small, near_zero, tl.where(arg < 0.0, -tail, tail))");
            line("    " + result + " = t.to(out.dtype.element_ty).to(tl.float32)");
            line("else:");
            line("    " + result + " = " + code);
        } else {
            line(result + " = " + code);
        }
    }
    return result;
}

Launch
elementwise(const KernelProgram& kernel, bool dynamic_epsilon, bool layout) {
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
    launch.allocation = layout ? "torch.empty_like(args[0], memory_format=torch.contiguous_format)"
                               : "torch.empty_like(args[0])";
    launch.setup += "    out: torch.Tensor = " + launch.allocation + "\n";
    for (std::size_t i = 0; i < inputs; ++i) {
        const std::string index = std::to_string(i);
        std::string address = "offsets";
        // Broadcast axes surround one contiguous run of varying dimensions.
        // Divide out repetitions of each scalar, then wrap at the operand size.
        if (std::ranges::find(kernel.broadcast_inputs, i) != kernel.broadcast_inputs.end())
            address = "((offsets // span_" + index + ") % n_" + index + ")";
        if (layout) {
            // A logical row can repeat (rotary frequencies) or have gaps
            // between adjacent rows (interleaved Q/K heads). Each quotient
            // and remainder has a compile-time constant divisor.
            launch.body += "        if LAYOUT is not None:\n";
            launch.body += triton_offset(index, "            ");
            launch.body += "        else:\n            offset_" + index + " = " + address + "\n";
            address = "offset_" + index;
        }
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
        const std::string epsilon = dynamic_epsilon  ? "args[-1]"
                                    : kernel.epsilon ? scalar(*kernel.epsilon)
                                                     : "torch.finfo(args[0].dtype).eps";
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
        launch.setup += "    span_"
                        + index
                        + ": int = "
                        + (layout ? "1 if layout is not None else " : "")
                        + "_span(args[0], args["
                        + index
                        + "])\n";
        launch.setup += "    n_" + index + ": int = args[" + index + "].numel()\n";
    }
    launch.body += "        tl.store(out + offsets, " + result + ", mask=mask)\n";
    return launch;
}

void
left_tile(std::string& body, const KernelProgram* prefix, bool packed) {
    if (!prefix) {
        body += R"(            a = tl.load(x0 + row[:, None] * k + inner[None, :],
                        mask=(row[:, None] < m) & (inner[None, :] < k), other=0.0)
)";
        return;
    }

    // Adjacent output-column tiles revisit these inputs instead of writing
    // and reading a full [M,K] intermediate through global memory.
    // Consecutive projections can be adjacent slices of one packed row.
    // Offset their reads directly, avoiding a split followed by P clones.
    const std::string pitch = packed ? std::to_string(prefix->input_count) + " * k" : "k";
    body += "            offsets = row[:, None] * " + pitch + " + inner[None, :]\n";
    body += "            valid = (row[:, None] < m) & (inner[None, :] < k)\n";
    for (std::size_t i = 0; i < prefix->input_count; ++i) {
        const std::string pointer =
            packed ? "x0 + " + std::to_string(i) + " * k" : "x" + std::to_string(i);
        body += "            "
                + slot(i)
                + " = tl.load("
                + pointer
                + " + offsets, mask=valid, other=0.0).to(tl.float32)\n";
    }
    const std::string result = compute(*prefix, body, "            ");
    // A masked load alone is insufficient: e.g. log(0) * 0 poisons the dot.
    body += "            a = tl.where(valid, " + result + ", 0.0).to(x0.dtype.element_ty)\n";
}

Launch
gemm(const KernelProgram& kernel, const KernelProgram* prefix, bool packed, bool graph) {
    // A one-dimensional launch avoids the 65535 limit on the grid's y axis.
    const std::string rhs = kernel.transpose_b ? "col[None, :] * k + inner[:, None]"
                                               : "inner[:, None] * n + col[None, :]";
    const std::size_t weight = prefix && !packed ? prefix->input_count : 1;
    Launch launch;
    launch.parameters = "m, n, k";
    launch.body = R"(        pid = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(n, BLOCK)
        row = (pid // tiles) * BLOCK + tl.arange(0, BLOCK)
        col = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
        for step in range(tl.cdiv(k, BLOCK)):
            inner = step * BLOCK + tl.arange(0, BLOCK)
)";
    left_tile(launch.body, prefix, packed);
    launch.body += "            b = tl.load(x" + std::to_string(weight) + " + " + rhs + ",\n";
    launch.body +=
        R"(                        mask=(inner[:, None] < k) & (col[None, :] < n), other=0.0)
            acc = tl.dot(a, b, acc, input_precision='ieee')
)";
    if (kernel.bias)
        launch.body += "        acc = acc + tl.load(x"
                       + std::to_string(weight + 1)
                       + " + col, mask=col < n, other=0.0)[None, :]\n";
    launch.body += "        v0 = acc.to(out.dtype.element_ty).to(tl.float32)\n";
    const std::string result = compute(kernel, launch.body);
    launch.body += "        tl.store(out + row[:, None] * n + col[None, :], "
                   + result
                   + ",\n                 mask=(row[:, None] < m) & (col[None, :] < n))\n";
    // All leading dimensions of a contiguous activation form M. The static
    // deployment path can launch directly against these bytes at any rank.
    launch.setup = graph ? "    m: int = args[0].numel() // args[0].shape[-1]\n"
                           "    k: int = args[0].shape[-1]"
                         : "    m: int = args[0].shape[0]\n    k: int = args[0].shape[1]";
    if (packed)
        launch.setup += " // " + std::to_string(prefix->input_count);
    launch.setup += "\n";
    launch.setup += "    n: int = args["
                    + std::to_string(weight)
                    + "].shape["
                    + std::to_string(kernel.transpose_b ? 0 : 1)
                    + "]\n";
    launch.setup += "    grid: tuple[int] = (triton.cdiv(m, block) * triton.cdiv(n, block),)\n";
    if (graph)
        launch.setup += "    shape: tuple[int, ...] = (*args[0].shape[:-1], n)\n";
    launch.allocation = graph ? "args[0].new_empty(shape)" : "args[0].new_empty((m, n))";
    launch.setup += "    out: torch.Tensor = " + launch.allocation + "\n";
    return launch;
}

std::string
generate(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix,
    bool graph
) {
    const bool dynamic_epsilon = form == TritonForm::DynamicNorm;
    const bool packed = form == TritonForm::PackedGemm;
    const bool layout = graph && kernel.family == KernelFamily::Pointwise;
    const Launch launch = kernel.family == KernelFamily::Gemm
                              ? gemm(kernel, prefix, packed, graph)
                              : elementwise(kernel, dynamic_epsilon, layout);
    const std::size_t inputs =
        kernel.input_count + (prefix && !packed ? prefix->input_count - 1 : 0);
    std::string source = R"(try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
)";
    const auto tanh = [](const KernelProgram& program) {
        return std::ranges::find(program.program, Op::Tanh, &Instruction::op)
               != program.program.end();
    };
    const bool dynamic_k =
        kernel.family == KernelFamily::Gemm && form != TritonForm::TiledGemm && !packed;
    if (dynamic_k || tanh(kernel) || (prefix && tanh(*prefix))) {
        source += R"(    import os
    _runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    _triton_interpret = tl.constexpr(
        getattr(_runtime_knobs, "interpret", os.getenv("TRITON_INTERPRET") == "1")
    )

)";
    }
    source += "    @triton.jit\n    def _kernel_";
    source += key + "(";
    for (std::size_t i = 0; i < inputs; ++i)
        source += "x" + std::to_string(i) + ", ";
    // Specialize the tiled product on the reduction dimension of the weight.
    // Its tile count stays a Python integer in the Triton interpreter, too.
    source += "out, "
              + launch.parameters
              + (form == TritonForm::TiledGemm || packed ? ": tl.constexpr" : "")
              + (layout ? ", LAYOUT: tl.constexpr" : "")
              + ", BLOCK: tl.constexpr):\n"
              + launch.body;
    std::string argument_types = "torch.Tensor, ...";
    if (dynamic_epsilon) {
        argument_types.clear();
        for (std::size_t i = 0; i < inputs; ++i)
            argument_types += "torch.Tensor, ";
        argument_types += "float";
    }
    const auto args = "tuple[" + argument_types + "]";
    const auto signature = "(args: " + args + ", block: int, warps: int)";
    const auto invoke = "_kernel_"
                        + key
                        + (dynamic_epsilon ? "[grid](*args[:-1], out, " : "[grid](*args, out, ")
                        + launch.parameters
                        + (layout ? ", layout" : "")
                        + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n";
    source += "\n\ndef _launch_" + key + signature + " -> torch.Tensor:\n";
    // Triton 3.6's interpreter converts a dynamic integer into a length-one
    // NumPy array. NumPy 2.4+ requires a scalar for range(). Keep k dynamic
    // in the actual GPU kernel, including its offline compilation signature.
    const std::string setup =
        launch.setup
        + (dynamic_k ? "    if _triton_interpret:\n        k = tl.constexpr(k)\n" : "");
    if (!graph)
        return source + setup + "    " + invoke + "    return out\n";

    // Capture only dimensions, allocation geometry and the executable. The
    // next call supplies every pointer and (for dynamic RMSNorm) live epsilon.
    source += "    return _prepare_" + key + "(args, block, warps)[0]\n";
    const auto prepare = layout ? signature.substr(0, signature.size() - 1)
                                      + ", layout: tuple[_Layout, ...] | None = None)"
                                : signature;
    source += "\n\ndef _prepare_"
              + key
              + prepare
              + " -> tuple[torch.Tensor, Callable[["
              + args
              + "], torch.Tensor]]:\n";
    source += setup + "    compiled = " + invoke;
    source += "    run = _triton_runner(compiled, grid[0], args[0].device.index)\n";
    source += "    if run is None:\n        return out, lambda values: _prepare_"
              + key
              + (layout ? "(values, block, warps, layout)[0]\n" : "(values, block, warps)[0]\n");
    source += "\n    def warmed(args: " + args + ") -> torch.Tensor:\n";
    source += "        out: torch.Tensor = " + launch.allocation + "\n        run(";
    for (std::size_t i = 0; i < inputs; ++i)
        source += "args[" + std::to_string(i) + "], ";
    source += "out, "
              + (dynamic_epsilon ? "width, args[-1]" : launch.parameters)
              + (layout ? ", layout" : "")
              + ", block)\n        return out\n\n    return out, warmed\n";
    source += "\n\n_launch_" + key + ".prepare = _prepare_" + key + "\n";
    return source;
}
} // namespace

std::string
triton(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix
) {
    return generate(kernel, key, form, prefix, false);
}

std::string
triton_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix
) {
    return generate(kernel, key, form, prefix, true);
}

std::string
triton_graph_runtime() {
    return R"PY(
def _triton_runner(compiled: Any, blocks: int, device: int | None) -> Callable[..., None] | None:
    # From Triton 3.3 the compiled launcher receives all arguments, including
    # constexpr slots. Earlier releases pass only non-constexpr arguments.
    if compiled is None or device is None:
        return None
    version: list[str] = triton.__version__.split(".")
    if version[0] != "3" or len(version) < 2 or not version[1].isdigit() or int(version[1]) < 3:
        return None
    runner = compiled[blocks, 1, 1]
    if version[:3] != ["3", "6", "0"]:
        return runner

    # Bind the 3.6 NVIDIA launch ABI once. The general runner retains
    # ownership of scratch allocation, profiler metadata and launch hooks.
    launcher = compiled.run
    if (type(launcher).__module__ != "triton.backends.nvidia.driver"
            or type(launcher).__name__ != "CudaLauncher"
            or launcher.global_scratch_size or launcher.profile_scratch_size):
        return runner
    from triton.runtime import driver
    current_stream = driver.active.get_current_stream
    runtime = triton.knobs.runtime
    native = launcher.launch
    function = compiled.function
    metadata = compiled.packed_metadata
    cooperative: bool = launcher.launch_cooperative_grid
    pdl: bool = launcher.launch_pdl

    def launch(*args: Any) -> None:
        # A profiler may attach after warmup. Keep runner alive: it owns
        # the compiled module, while function alone is just a device handle.
        enter = runtime.launch_enter_hook
        leave = runtime.launch_exit_hook
        if ((enter is not None and getattr(enter, "calls", True))
                or (leave is not None and getattr(leave, "calls", True))):
            runner(*args)
            return
        native(blocks, 1, 1, current_stream(device), function, cooperative, pdl,
               None, None, metadata, None, None, None, *args)

    return launch
)PY";
}
} // namespace proofline::kernels::emission
