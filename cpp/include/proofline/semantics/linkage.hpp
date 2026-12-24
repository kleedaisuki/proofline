#pragma once

#include "proofline/semantics/refinement.hpp"
#include "proofline/semantics/semantic_program.hpp"
#include "proofline/semantics/tensor_facts.hpp"

namespace proofline::semantics {

using InputTypes = std::map<std::string, ValueType>;

struct LinkRequest {
    // A model selects its forward method. Empty selects every definition.
    std::string entry;
    InputTypes inputs;
    // Workload facts specialize this projection, not the saved definitions.
    // State keys can name a declaration (pkg.Layer.W), an entry-relative
    // receiver path (first.W), or an unambiguous member (W).
    InputTypes members;
    Attributes bindings;
};

struct FunctionFacts {
    std::string symbol;
    InputTypes inputs;
    Attributes bindings;
    std::map<Id, TensorFacts> facts;
    InputTypes members;
    // Intermediate results at a Sequential call, indexed in execution
    // order up to the first child whose output shape is unknown.
    std::map<Id, std::vector<TensorFacts>> slots;
    // Workload projection and facts that hold independently of its bindings.
    // Only the latter can erase a guard from a reusable source export.
    Refinements refinements, invariants;
};

struct CallEdge {
    std::string caller;
    Id site{};
    std::string target, receiver;
    SourceSpan location;
    bool recursive{};
    std::string original_target;
    InputTypes inputs;
    Attributes bindings;
    InputTypes members;
};

// One body per definition. Per-site bindings live on ordinary call edges,
// never in copies of the callee. Facts are a projection, not symbol identity.
struct Linkage {
    Program program;
    std::vector<std::string> roots;
    std::vector<FunctionFacts> functions;
    std::vector<CallEdge> calls;
};

[[nodiscard]] Linkage link_program(const Program& program, const LinkRequest& request = {});

// Price the original terms at one call without relinking, cloning the body,
// or adding a call-string identity to any semantic value.
[[nodiscard]] std::map<Id, ValueType>
edge_types(const FunctionFacts& summary, const CallEdge& edge);

namespace workload {
// Reuse the linker's constructor environment for layers nested in containers.
[[nodiscard]] std::string substitute(std::string_view text, const Attributes& bindings);
[[nodiscard]] Member
instantiate(Member field, const Attributes& bindings, const InputTypes& members);
} // namespace workload

} // namespace proofline::semantics
