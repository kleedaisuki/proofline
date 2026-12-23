#pragma once

#include "proofline/semantics/region.hpp"
#include "proofline/transformation/edit_policy.hpp"

namespace proofline::transformation::machine {
struct Target;
struct Decision;
} // namespace proofline::transformation::machine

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

// A materializable family on one set of leaves. Steps use compiler slots
// and are indexed like the corresponding decision's variants. The region
// owner can change a choice without cloning the SSA function.
struct ProductOrders {
    std::vector<semantics::Id> members;
    std::size_t decision{};
    std::vector<compiler::ChainPlan> plans;
};

// Price the complete product forest before committing to any edit, including
// chains for which the source order already minimizes the arithmetic count.
struct ProductStudy {
    const machine::Target* target;
    std::string_view function;
    std::vector<machine::Decision>& decisions;
    std::vector<ProductOrders>* orders{};
};

[[nodiscard]] RewritePlan plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy,
    const ProductStudy& study
);

} // namespace proofline::transformation::rewrites
