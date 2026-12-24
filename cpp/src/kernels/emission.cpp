#include "emission_internal.hpp"
#include "kernel_runtime.inc"
#include "opcodes.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace proofline::kernels {
namespace {
using namespace std::string_view_literals;

enum class Slot { Tensor, Predicate, Scalar, Reserved };
constexpr std::array families = {"pointwise"sv, "softmax"sv, "rmsnorm"sv, "gemm"sv};

template <class T, std::size_t N>
T
parse_name(std::string_view name, const std::array<std::string_view, N>& names) {
    auto entry = std::ranges::find(names, name);
    if (entry == names.end())
        throw std::invalid_argument("Unsupported kernel expression: " + std::string(name));
    return static_cast<T>(entry - names.begin());
}

// Well-formed regions use straight-line SSA. Restrict slots so an epilogue
// cannot accidentally consume a pointer, a bias or a reduction scale as data.
void
validate(const KernelProgram& kernel) {
    using enum KernelFamily;
    const auto kind = kernel.family;
    if (!kernel.input_count || (kind == Pointwise && kernel.program.empty()))
        throw std::invalid_argument("A tensor kernel needs inputs and a result");
    if (kind == Gemm && kernel.input_count != 2u + kernel.bias)
        throw std::invalid_argument("GEMM requires two factors and its declared bias");
    if (kind != Gemm && kernel.transpose_b)
        throw std::invalid_argument("Only GEMM can transpose the right factor");
    if (kernel.bias && (kind != Gemm && (kind != RmsNorm || kernel.input_count < 2)))
        throw std::invalid_argument("Expected a final projection bias or RMSNorm scale input");
    if (kernel.epsilon
        && (kind != RmsNorm
            || !std::isfinite(*kernel.epsilon)
            || *kernel.epsilon < 0
            || *kernel.epsilon > std::numeric_limits<float>::max()))
        throw std::invalid_argument("Expected nonnegative finite RMSNorm epsilon");
    std::vector<Slot> slots(kernel.input_count, Slot::Tensor);
    if (kind == Gemm)
        std::fill(slots.begin() + 1, slots.end(), Slot::Reserved);
    else if (kernel.bias)
        slots.back() = Slot::Reserved;

    std::vector<bool> broadcast(kernel.input_count);
    for (const auto index : kernel.broadcast_inputs) {
        if (!index || index >= slots.size() || slots[index] == Slot::Reserved || broadcast[index])
            throw std::invalid_argument("Invalid broadcast operand in tensor kernel");
        broadcast[index] = true;
    }
    for (const Instruction& step : kernel.program) {
        if (step.inputs.size() != operations::signature(step.op).arity)
            throw std::invalid_argument(
                "Wrong operand count at kernel slot " + std::to_string(slots.size())
            );
        if (step.op == Op::Constant) {
            if (!step.literal
                || !std::isfinite(*step.literal)
                || std::abs(*step.literal) > std::numeric_limits<float>::max())
                throw std::invalid_argument("Expected a finite scalar literal");
            slots.push_back(Slot::Scalar);
            continue;
        }
        if (step.literal)
            throw std::invalid_argument("Only a constant can carry a literal");
        bool tensor = false;
        for (std::size_t i = 0; i < step.inputs.size(); ++i) {
            const std::size_t index = step.inputs[i];
            if (index >= slots.size() || slots[index] == Slot::Reserved)
                throw std::invalid_argument(
                    "Invalid operand at kernel slot " + std::to_string(slots.size())
                );
            const bool predicate = step.op == Op::Where && !i;
            if (predicate != (slots[index] == Slot::Predicate))
                throw std::invalid_argument("A comparison is valid only as a where condition");
            tensor |= slots[index] == Slot::Tensor;
        }
        if (!tensor)
            throw std::invalid_argument("Scalar expressions belong to the caller");
        slots.push_back(emission::comparison(step.op) ? Slot::Predicate : Slot::Tensor);
    }
    if (!kernel.program.empty() && slots.back() != Slot::Tensor)
        throw std::invalid_argument("A fused kernel must return a tensor");
}

std::string_view
backend_name(Backend backend) {
    switch (backend) {
    case Backend::Triton:
        return "triton";
    case Backend::Cuda:
        return "cuda";
    }
    throw std::invalid_argument("Unknown target backend");
}
} // namespace

namespace emission {
std::string
scalar(double value) {
    char text[64];
    const auto converted = std::to_chars(text, text + sizeof(text), value);
    if (converted.ec != std::errc{})
        throw std::invalid_argument("Unrepresentable kernel literal");
    std::string result(text, converted.ptr);
    if (result.find_first_of(".eE") == std::string::npos)
        result += ".0";
    return result;
}

bool
comparison(Op op) {
    return operations::signature(op).predicate;
}
} // namespace emission

Backend
parse_backend(std::string_view name) {
    if (name == "triton")
        return Backend::Triton;
    if (name == "cuda")
        return Backend::Cuda;
    throw std::invalid_argument("Unknown target backend: " + std::string(name));
}

Op
parse_opcode(std::string_view name) {
    if (const operations::Signature* item = operations::find(name))
        return item->op;
    throw std::invalid_argument("Unsupported kernel operation: " + std::string(name));
}

KernelFamily
parse_family(std::string_view name) {
    return parse_name<KernelFamily>(name, families);
}

KernelSpec
kernel_spec(
    const KernelProgram& kernel,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics
) {
    validate(kernel);
    KernelSpec spec{
        std::string(families.at(static_cast<std::size_t>(kernel.family))),
        std::string(backend_name(backend)),
        std::string(dtype),
        std::string(semantics),
        {}
    };
    for (const Instruction& step : kernel.program) {
        spec.ops.emplace_back(operations::signature(step.op).name);
        if (step.literal)
            spec.constants.push_back(*step.literal);
    }
    return spec;
}

std::string
kernel_preamble(Backend backend) {
    std::string source(dispatch_runtime_source);
    if (backend == Backend::Cuda) {
        source += cuda_runtime_source;
        source += emission::cuda_prelude();
    }
    return source;
}

namespace {

void
validate_key(const std::string& key) {
    constexpr std::string_view identifier =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
    if (key.empty() || key.find_first_not_of(identifier) != std::string::npos)
        throw std::invalid_argument(
            "Kernel launcher key must contain only ASCII letters, digits or '_'"
        );
}

} // namespace

std::string
emit_launcher(const KernelProgram& program, Backend backend, const std::string& key) {
    validate(program);
    validate_key(key);
    return backend == Backend::Triton ? emission::triton(program, key)
                                      : emission::cuda(program, key);
}

std::string
emit_tiled_gemm(const KernelProgram& product, const std::string& key, const KernelProgram* prefix) {
    return emit_tiled_gemm(product, key, prefix, false);
}

std::string
emit_tiled_gemm(
    const KernelProgram& product,
    const std::string& key,
    const KernelProgram* prefix,
    bool packed
) {
    validate(product);
    validate_key(key);
    if (product.family != KernelFamily::Gemm)
        throw std::invalid_argument("Expected a GEMM program");
    if (prefix) {
        validate(*prefix);
        if (prefix->family != KernelFamily::Pointwise || !prefix->broadcast_inputs.empty())
            throw std::invalid_argument("A GEMM prelude requires an equal-shape pointwise program");
    }
    if (packed && (!prefix || prefix->input_count < 2))
        throw std::invalid_argument("A packed GEMM requires multiple prelude inputs");
    const auto form = packed ? emission::TritonForm::PackedGemm : emission::TritonForm::TiledGemm;
    return emission::triton(product, key, form, prefix);
}

std::string
emit_dynamic_norm(const KernelProgram& kernel, const std::string& key) {
    validate(kernel);
    validate_key(key);
    if (kernel.family != KernelFamily::RmsNorm || kernel.epsilon)
        throw std::invalid_argument("Dynamic RMSNorm expects a runtime epsilon");
    return emission::triton(kernel, key, emission::TritonForm::DynamicNorm);
}

KernelArtifact
emit_binding(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key,
    const std::string& launcher_key
) {
    const KernelSpec spec = kernel_spec(program, backend, dtype, semantics);
    Guard guard = plan_kernel(spec, {});
    if (!guard.supported)
        return {std::move(guard), {}};
    if (!domain.masked_tails && domain.shapes.empty())
        throw std::invalid_argument("A launch domain requires shapes or a dynamic template");
    validate_key(key);
    validate_key(launcher_key);
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    const auto write_shape = [&](const LaunchShape& shape) {
        stream << "(";
        for (auto extent : shape)
            stream << extent << ",";
        stream << ")";
    };
    stream
        << "dispatch_"
        << key
        << " = _Dispatch(\n    '"
        << key
        << "', _launch_"
        << launcher_key
        << ", backend='"
        << spec.backend
        << "', mode='"
        << (domain.admission == Admission::OnDemand ? "jit"
            : domain.admission == Admission::Fixed  ? "aot"
                                                    : "hybrid")
        << "', family='"
        << spec.family
        << "',\n"
        << "    input_count="
        << program.input_count
        << ", broadcast=(";
    for (const auto input : program.broadcast_inputs)
        stream << input << ",";
    stream
        << "),\n"
        << "    transpose_b="
        << (program.transpose_b ? "True" : "False")
        << ", bias="
        << (program.bias ? "True" : "False")
        << ", dtype=torch."
        << (dtype == "bf16"   ? "bfloat16"
            : dtype == "fp16" ? "float16"
                              : "float32")
        << ", min_sm="
        << guard.min_sm
        << ",\n"
        << "    max_width="
        << guard.max_width
        << ", max_elements="
        << Guard::max_elements
        << ",\n    static={";
    bool first = true;
    for (const auto& shape : domain.shapes) {
        Guard exact = plan_kernel(spec, shape);
        if (!exact.supported)
            return {std::move(exact), {}};
        if (!first)
            stream << ", ";
        else
            guard = exact;
        first = false;
        write_shape(shape);
        stream << ": (" << exact.block << ", " << exact.warps << ")";
    }
    stream << "},\n    buckets=(";
    if (domain.masked_tails) {
        for (const auto& [limit, block, warps] : guard.buckets)
            stream << "(" << limit << "," << block << "," << warps << "),";
    }
    stream << "), excluded=(";
    for (const auto& shape : domain.excluded) {
        write_shape(shape);
        stream << ",";
    }
    stream
        << "), hot_threshold="
        << domain.hot_threshold
        << ", capacity="
        << domain.capacity
        << ",\n)\n";
    return {std::move(guard), stream.str()};
}

KernelArtifact
emit_site(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key
) {
    KernelArtifact site = emit_binding(program, backend, dtype, semantics, domain, key, key);
    if (site.guard.supported)
        site.source = emit_launcher(program, backend, key) + "\n\n" + site.source;
    return site;
}

KernelArtifact
emit_kernel(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape
) {
    LaunchDomain domain;
    domain.masked_tails = shape.empty();
    if (!shape.empty())
        domain.shapes.emplace_back(shape.begin(), shape.end());
    KernelArtifact site = emit_site(program, backend, dtype, semantics, domain, "region");
    if (site.guard.supported)
        site.source = kernel_preamble(backend) + "\n\n" + site.source + "\nrun = dispatch_region\n";
    return site;
}
} // namespace proofline::kernels
