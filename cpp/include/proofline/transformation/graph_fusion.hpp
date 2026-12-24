#pragma once

#include "proofline/kernels/emission.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/tensor_ir.hpp"

namespace proofline::transformation::graph_fusion {

using semantics::Id;

struct Kernel {
    kernels::KernelProgram program;
    std::vector<Id> inputs, members;
    // Additional axis contracts for explicit normalized_shape and positive
    // dimension arguments. The ordinary launcher validates its own ABI.
    std::optional<std::size_t> width{}, rank{};
};

struct Launch {
    Id root;
    Kernel kernel;
    // A tile-local program computes the left matrix directly into fast
    // storage. Its operands replace the first matrix in kernel.inputs.
    std::optional<kernels::KernelProgram> prelude{};
};

enum class Strategy { Fuse, Materialize, Recompute, TileRecompute, LibraryGemm, LibraryConsumers };

struct Candidate {
    Strategy strategy;
    std::vector<Launch> launches;
    std::optional<machine::Cost> cost;
    // Framework operations retained in the same cut as the generated
    // launches. Their work and allocation lifetimes belong to the cut.
    std::vector<Id> library{};
};

// All alternatives implement the same observable outputs of the original
// subgraph. Duplicated member IDs in different launches denote real repeated
// work, not additional SSA definitions. Unknown dimensions have no time.
struct Choice {
    Id root;
    std::vector<Id> members;
    std::optional<machine::Cost> original{};
    std::vector<Candidate> alternatives{};
    std::optional<machine::Decision> decision{};
};

struct Options {
    kernels::Backend backend = kernels::Backend::Triton;
    rewrites::Numerics numerics = rewrites::Numerics::Exact;
    std::string dtype = "fp32";
    const machine::Target* target{};
};

[[nodiscard]] std::string_view name(Strategy strategy);
[[nodiscard]] std::vector<Choice>
plan(const tensor_ir::Function& function, const Options& options = {});
// One physical cut, independent of source publication and backend spelling.
[[nodiscard]] machine::Decision
assess(const Choice& choice, const machine::Target& target, std::string site);

} // namespace proofline::transformation::graph_fusion
