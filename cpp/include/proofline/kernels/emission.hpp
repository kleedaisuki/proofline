#pragma once

#include <proofline/kernels/codegen.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace proofline::kernels {
enum class KernelFamily { Pointwise, Softmax, RmsNorm, Gemm };
enum class Backend { Triton, Cuda };
enum class Op {
    Constant,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Square,
    Sqrt,
    Rsqrt,
    Relu,
    Silu,
    Gelu,
    Sigmoid,
    Tanh,
    Exp,
    Log,
    Sin,
    Cos,
    Maximum,
    Minimum,
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
    Where
};

struct Instruction {
    Op op;
    std::vector<std::size_t> inputs;
    std::optional<double> literal{};
};

// Slots 0..input_count-1 are external tensors. Instruction i defines slot
// input_count+i. A GEMM epilogue may read only slot 0 (product plus optional
// bias) and computed slots. Row kernels reduce the last pointwise result.
struct KernelProgram {
    KernelFamily family;
    std::size_t input_count;
    std::vector<Instruction> program;
    std::optional<double> epsilon{};
    bool transpose_b{};
    bool bias{}; // GEMM bias or learned RMSNorm scale in the final input
    // Optional contiguous blocks repeated over outer and inner tensor axes.
    std::vector<std::size_t> broadcast_inputs{};
};

struct KernelArtifact {
    Guard guard;
    // Standalone Python source. run(reference, *inputs) calls the reference
    // thunk outside the guarded domain and the generated kernel otherwise.
    std::string source;
};

[[nodiscard]] Backend parse_backend(std::string_view name);
[[nodiscard]] Op parse_opcode(std::string_view name);
[[nodiscard]] KernelFamily parse_family(std::string_view name);
[[nodiscard]] KernelSpec kernel_spec(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics
);
// A multi-site module can share one runtime and a launcher per program.
[[nodiscard]] std::string kernel_preamble(Backend backend);
[[nodiscard]] std::string
emit_launcher(const KernelProgram& program, Backend backend, const std::string& key);

// A backend consumes a finite launch domain, independent of how the
// application selected or priced each shape.
using LaunchShape = std::vector<std::int64_t>;

enum class Admission { Fixed, OnDemand, Hybrid };

struct LaunchDomain {
    std::vector<LaunchShape> shapes;
    std::vector<LaunchShape> excluded;
    bool masked_tails{};
    std::size_t hot_threshold{1};
    std::size_t capacity{};
    Admission admission{};
};

[[nodiscard]] KernelArtifact emit_site(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key
);

[[nodiscard]] KernelArtifact emit_kernel(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape = {}
);
} // namespace proofline::kernels
