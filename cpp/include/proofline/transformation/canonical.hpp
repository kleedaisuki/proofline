#pragma once

#include "proofline/compiler.hpp"
#include "proofline/performance/recipes.hpp"
#include "proofline/performance/stage_fusion.hpp"
#include "proofline/semantics/region.hpp"
#include "proofline/transformation/projections.hpp"

#include <optional>
#include <span>
#include <unordered_map>
#include <variant>
#include <vector>

namespace proofline::transformation {

using ValueNumber = std::int64_t;
using Extent = compiler::Dimension;
using TensorShape = std::vector<Extent>;

// Structural facts beyond the semantic Region. Absence of a shape or a
// value number is expressible for legacy, partially annotated cost graphs.
struct MatrixProduct {
    Extent batch, rows, inner, columns;
    bool implicit_transpose{}; // Linear's second argument is a weight.
};

struct CanonicalFacts {
    bool parameter_gradient{};
    bool linear_or_convolution{};
    bool bias{};
    bool attention_product{};
    bool normalization{};
    bool softmax{};
    bool scale{};
    bool mask{};
    std::optional<MatrixProduct> product;
    std::optional<ProjectionKey> projection;
    std::vector<TensorShape> shapes;
    std::vector<ValueNumber> operands, results, bases;
    std::optional<std::pair<ValueNumber, double>> gather;
    double parameter_bytes{};
};

struct CapturedBoundary {
    std::unordered_map<ValueNumber, double> inputs;
    std::unordered_map<ValueNumber, double> parameters;
};

struct CanonicalPolicy {
    bool attention{};
    bool fold_batch_norm{};
    bool reassociate{};
    bool group_projections{};
    std::size_t projection_min_count{2};
    double write_cost{};
};

struct AttentionPattern {
    semantics::Id score;
    bool causal;
};

struct ProductPattern {
    std::vector<Extent> dimensions;
    compiler::ChainPlan plan;
};

struct ProjectionPattern {};

struct CanonicalStep {
    // All IDs refer to the captured region except parents, which reference
    // earlier steps in this compacted plan.
    semantics::Id anchor;
    std::vector<semantics::Id> members;
    std::vector<std::size_t> parents;
    std::variant<std::monostate, AttentionPattern, ProductPattern, ProjectionPattern> replacement;
};

struct NormalizationFold {
    semantics::Id producer, normalization;
    double added_bias_bytes;
};

struct CanonicalPlan {
    std::vector<CanonicalStep> steps;
    // Surviving source operations include normalization and projection aliases.
    std::unordered_map<semantics::Id, std::size_t> source_to_step;
    std::vector<NormalizationFold> folds;
    std::size_t pruned{};
    double input_bytes{}, parameter_bytes{};
};

// A boundary denotes a captured trace: prune from its observable roots and
// account for live inputs. An analytical DAG retains its caller's boundary.
[[nodiscard]] CanonicalPlan plan_canonical(
    const semantics::Region& region,
    std::span<const CanonicalFacts> facts,
    const CanonicalPolicy& policy,
    const expression::Expression& contraction,
    const CapturedBoundary* boundary = nullptr
);

struct CanonicalModel {
    const performance::StagePolicy& stages;
    const performance::AttentionAccounting& attention;
    const expression::Expression& contraction;
    double element_bytes;
    double fast_bytes;
    double attention_gradient_ratio;
    bool already_fused{};
};

struct CanonicalMetrics {
    std::size_t chains{}, attention{}, projections{};
    double saved_work{}, normalization_work{}, attention_bytes{}, projection_bytes{};
};

struct CanonicalAnalysis {
    CanonicalPlan plan;
    CanonicalMetrics metrics;
    std::vector<performance::Operation> operations;
    performance::FusedStages stages;
};

// Apply the abstract plan to one cost snapshot, then pass the compacted
// projection to the same stage model used for untransformed programs.
[[nodiscard]] CanonicalAnalysis analyze_canonical(
    const semantics::Region& region,
    std::span<const CanonicalFacts> facts,
    std::vector<performance::Operation> operations,
    const CanonicalPolicy& policy,
    const CanonicalModel& model,
    const CapturedBoundary* boundary = nullptr
);
} // namespace proofline::transformation
