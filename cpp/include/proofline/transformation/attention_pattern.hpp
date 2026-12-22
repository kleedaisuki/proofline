#pragma once

#include <proofline/semantics/region.hpp>

#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace proofline::transformation::attention {

using semantics::Id;
using Shape = std::vector<std::int64_t>;
using Ids = std::vector<Id>;

// Only probabilities qualify: log-softmax has the same output shape but
// changes the contraction. Adapters project operand facts for these roles.
enum class Role { Other, Product, Probability, Scale, Bias, Mask, Bound, Softcap };
[[nodiscard]] Role role(std::string_view name) noexcept;

// Unlike a dependency edge, an operand can be an external input. Keep
// its position and gradient requirements even when it has no producer.
struct Operand {
    std::optional<Id> producer;
    Shape shape;
    bool view_changed{};
    std::optional<bool> gradient;
    bool parameter{};
};

struct Facts {
    bool gemm{}, trainable{}, last_dim{}, causal{};
    std::optional<double> scalar;
    std::optional<Id> inferred_heads;
    Ids expansions;
    std::vector<Operand> operands;
    double output_bytes{}, parameter_bytes{}, traffic{};
    std::vector<double> external_bytes;
    // A legacy trace may supply only dependencies and shapes.
    bool has_operand_map{true};
};

struct Pattern {
    Ids members;
    Id anchor{};
    Ids prescale, score;
    Ids query_inputs, key_inputs, value_inputs, mask_inputs;
    Shape query, key, value, bias_shape;
    Id batch{}, heads{}, key_heads{}, value_heads{}, kv_heads{};
    Id queries_per_batch{}, keys_per_batch{}, values_per_batch{}, kv_per_batch{};
    bool causal{}, bias{}, mask{}, mask_gradient{}, softcap{}, alias_qk{};
    bool query_gradient{}, key_gradient{}, value_gradient{};
    double mask_bytes{}, scale{1.}, score_bytes{}, eliminated_bytes{};
    std::optional<double> cap;
};

// The matcher proposes, in priority order, both a packed and an expanded
// realization. The partitioner owns overlap and contraction legality.
[[nodiscard]] std::vector<Pattern> recognize(
    const semantics::Region& region,
    const std::unordered_map<Id, Facts>& facts,
    std::span<const Id> active,
    double element_bytes
);
} // namespace proofline::transformation::attention
