#pragma once

#include "proofline/graph.hpp"
#include "proofline/microarch.hpp"

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace proofline::performance {

using UnitMix = std::array<double, 3>;
using Tokens = std::unordered_set<std::string>;

struct StagePolicy {
    Tokens pointwise, nonlinear, barriers, local_reductions, pure_sfu, mixed_sfu;
    std::unordered_map<std::string, UnitMix> kind_mix;
    UnitMix softmax, attention, complex_sfu, mixed, norm;
    double local_output_fraction, attention_softmax_cap, attention_softmax_flops;
};

struct Operation {
    graph::Node node;
    std::string name;
    std::string kind;
    std::optional<UnitMix> units;
    double activation_input{}, output{}, parameters{};
    double rows{}, columns{}, depth{}, batch{1}, heads{1};
    bool complex{};
};

struct ModeledStage {
    graph::Node node;
    UnitMix units;
    double activation_input, output;
    bool nonlinear{}, external_merge{};
    std::vector<std::size_t> members;
};

struct FusedStages {
    std::vector<ModeledStage> stages;
    std::vector<microarch::Stage> demand;
    std::unordered_map<graph::Id, graph::Id> stage_of;
};

[[nodiscard]] UnitMix classify(const Operation& op, const StagePolicy& policy);

// This is an analytical execution model, not proof of a backend rewrite.
// Earlier-stage parents are visited before their users. An elementwise op
// can merge into the latest parent and account for external reads once.
[[nodiscard]] FusedStages model_stages(
    std::span<const Operation> operations,
    const StagePolicy& policy,
    bool already_fused = false
);
} // namespace proofline::performance
