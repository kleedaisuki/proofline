#pragma once

#include "proofline/semantics/region.hpp"
#include "proofline/transformation/edit_policy.hpp"

namespace proofline::transformation::rewrites {

enum class OperationKind {
    Other,
    Zeros,
    Ones,
    Add,
    Subtract,
    Multiply,
    Divide,
    Product,
    Linear,
    Convolution,
    BatchNorm,
    ObserveLayout
};

// Supplied in Region order. A nonzero signature interns a pure expression's
// operator, constants and argument structure, excluding the ordered input IDs.
// Placement tokens partition weights by dtype, device and gradient participation.
struct Traits {
    OperationKind kind{OperationKind::Other};
    std::size_t signature{};
    std::size_t placement{};
    std::size_t in_features{}, out_features{};
    bool bias{};
    std::optional<double> scalar;
    bool scalar_first{};
    double alpha{1.0};
};

enum class Action { Substitute, Zero, Reuse, Reassociate, Pack, Fold };

struct Edit {
    Action action;
    // IDs refer to the original source region. For Fold, the first item
    // names the batch normalization and the second the affine producer.
    // Reassociate records its root first, then single-use internal products.
    std::vector<semantics::Id> members;
    std::vector<semantics::Id> operands;
    std::vector<compiler::Edge> steps;
    double original_work{};
    double replacement_work{};
    double original_elements{};
    double replacement_elements{};
    // Packed projections normally split into views. Observable or layout-
    // sensitive uses require independent contiguous storage.
    std::vector<semantics::Id> materialized_outputs;
};

struct RewritePlan {
    std::vector<Edit> edits;
    // Keep host-visible operations during dead-code elimination, even if a
    // mutation returns an unused tensor (FX alone cannot infer all effects).
    std::vector<semantics::Id> effects;
};

[[nodiscard]] RewritePlan plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy
);

} // namespace proofline::transformation::rewrites
