#pragma once

#include "proofline/semantics/region.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace proofline::kernels::signatures {

using Dimension = std::int64_t;
using Shape = std::vector<Dimension>;
using Dense = std::array<Dimension, 4>;     // batch, M, N, K
using Attention = std::array<Dimension, 7>; // batch, Hq, Hkv, Nq, Nkv, Dqk, Dv

// A partial capture can describe a conv/attention without establishing all
// of the facts required to treat it as a particular kernel implementation.
struct Convolution {
    std::optional<Dimension> batch, height, width, outputs, inputs;
    std::optional<Dimension> groups, kh, kw;
    Shape stride, padding;
    std::optional<bool> depthwise, transposed;
};

struct AttentionFacts {
    Attention dimensions{};
    std::optional<bool> causal, masked;
    bool dropout_declared{};
    std::optional<double> dropout;
};

struct ReductionFacts {
    Shape input_shape, normalized;
    bool last_axis{};
};

// Region adapters only need dependency edges starting with the first
// schedulable operation. Earlier operations cannot be its epilogue.
[[nodiscard]] bool starts_schedule(std::string_view kind, const std::string& name);

struct Pointwise {};

struct OperationFacts {
    semantics::Id id;
    std::variant<std::monostate, Dense, Convolution, AttentionFacts, Pointwise> operation;
    bool bias{};
    std::optional<double> work;
    ReductionFacts reduction;
};

struct Limits {
    std::size_t gemm, attention, reduction;
};

struct GemmJob {
    Dense dimensions;
    std::vector<std::string> epilogue;
    std::vector<semantics::Id> instances;
};

struct AttentionJob {
    Attention dimensions;
    bool causal;
    std::vector<semantics::Id> instances;
};

struct ReductionJob {
    std::string kind;
    Dimension rows, width;
    std::vector<semantics::Id> instances;
};

struct Assignment {
    semantics::Id id;
    std::size_t job;
    double scaled_work;
};

struct Exclusion {
    semantics::Id id;
    std::string reason;
};

struct Coverage {
    std::size_t eligible, attempted_shapes, feasible_shapes, feasible_jobs, feasible_instances,
        invalid;
    std::optional<double> work_percent;
};

// Required IDs are the coverage obligation of the enclosing fusion plan.
// Invalid observations still represent potential work, not an empty graph.
struct WorkLedger {
    std::vector<semantics::Id> all, required, invalid;
    void record(semantics::Id id, std::optional<double> flops, std::optional<double> traffic);
};

struct Batch {
    std::vector<GemmJob> gemms;
    std::vector<AttentionJob> attention;
    std::vector<ReductionJob> reductions;
    std::vector<semantics::Id> skipped_convolutions;
    std::vector<Exclusion> exclusions;
    std::vector<Assignment> assignments;
    std::size_t eligible{}, invalid{};
    double scaled_total{};

    // Feasibility belongs to a schedule signature, while coverage belongs
    // to the original graph. Equal dimensions may have different epilogues.
    [[nodiscard]] Coverage coverage(const std::vector<bool>& feasible) const;
};

// Select once per region. The caller runs a solver once per returned job,
// then reports its outcome to the immutable batch to account for every use.
[[nodiscard]] Batch
prepare(const semantics::Region& region, std::span<const OperationFacts> facts, Limits limits);

} // namespace proofline::kernels::signatures
