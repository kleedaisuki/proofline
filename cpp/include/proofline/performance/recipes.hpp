#pragma once

#include "proofline/expression.hpp"
#include "proofline/graph.hpp"

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>

namespace proofline::performance {

using Formula = expression::Expression;
using Assignment = std::pair<std::string, Formula>;
using Overrides = std::unordered_map<std::string, double>;
using GemmShape = std::array<Formula, 4>;      // M, N, K, batch
using AttentionShape = std::array<Formula, 5>; // heads, queries, keys, dimension, causal
using TiledIO = std::variant<Formula, GemmShape, AttentionShape>;

struct RecipeStage {
    std::string kind;
    std::vector<std::size_t> after;
    Formula repeat;
    Formula work;
    Formula traffic;
    TiledIO tiled;
    std::optional<Formula> dx, dw, store, remat, tiled_backward, saved, recompute;
    std::optional<Formula> steps, gradient_steps, gradient_input, gradient_parameter;
};

struct RecipeInputs {
    double element_bytes;
    double fast_bytes;
    double sdpa_backward_ratio;
    Overrides overrides{};
};

struct RecipeGraph {
    std::vector<double> variables;
    std::vector<graph::Node> nodes;
    // Each node identifies its stage template and zero-based iteration for host labels.
    std::vector<std::pair<std::size_t, std::size_t>> origins;
    graph::Boundary boundary{};

    [[nodiscard]] graph::Plan
    compile() const {
        return graph::Plan(nodes, boundary);
    }
};

// The frontend supplies assignments and templates in dependency order. Binding
// once keeps repeated stages entirely within a positional expression frame.
class OperatorRecipe {
public:
    OperatorRecipe(
        std::string name,
        std::vector<Assignment> assignments,
        std::vector<RecipeStage> stages
    );

    [[nodiscard]] std::span<const std::string>
    names() const noexcept {
        return names_;
    }

    [[nodiscard]] std::vector<double> variables(const RecipeInputs& inputs) const;
    [[nodiscard]] RecipeGraph instantiate(const RecipeInputs& inputs) const;

private:
    std::string name_;
    std::vector<std::string> names_;
    std::vector<Formula> assignments_;
    std::vector<RecipeStage> stages_;
    std::array<std::optional<std::size_t>, 3> boundary_{};
};

struct AttentionWork {
    double tensor, scalar, sfu;
};

// Charge only enabled terms: the optional softcap/dropout formulas may have
// narrower domains than the dot-product and softmax formulas.
class AttentionAccounting {
public:
    AttentionAccounting(
        const Formula& dot,
        const Formula& softmax,
        const Formula& softcap,
        const Formula& dropout,
        const Formula& sfu
    );
    [[nodiscard]] double dot(double pairs, double qk, double value) const;
    [[nodiscard]] AttentionWork
    evaluate(double pairs, double qk, double value, bool masked, bool softcap, bool dropout) const;

private:
    Formula dot_, softmax_, softcap_, dropout_, sfu_;
};
} // namespace proofline::performance
