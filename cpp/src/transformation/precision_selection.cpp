#include "proofline/transformation/precision_selection.hpp"
#include "proofline/decimal.hpp"
#include "proofline/pareto.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

#if defined(__APPLE__) || (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000)
#include <locale>
#include <sstream>
#endif

namespace proofline::transformation {
namespace {

// Uniform comparisons historically use the published error (six significant
// digits), while the final replay of an assignment checks unrounded RMS.
double
reported_error(double error) {
    char buffer[32];
    const std::to_chars_result text =
        std::to_chars(buffer, buffer + sizeof(buffer), error, std::chars_format::general, 6);
    double rounded = error;
#if defined(__APPLE__) || (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000)
    // Floating from_chars requires a newer libc++ runtime than macOS 14.
    // Parse the same six digits without using the process's numeric locale.
    std::istringstream input(std::string(buffer, text.ptr));
    input.imbue(std::locale::classic());
    if (!(input >> rounded))
        return error;
#else
    std::from_chars(buffer, text.ptr, rounded);
#endif
    return rounded;
}

// Calibrated errors and times are nonnegative; retain tiny layer terms even
// when adding a large projection.
struct Total {
    double sum{};
    double correction{};

    void
    add(double x) {
        const double next = sum + x;
        correction += sum >= x ? (sum - next) + x : (x - next) + sum;
        sum = next;
    }

    [[nodiscard]] double
    value() const {
        return sum + correction;
    }
};

struct Charges {
    double latency_us;
    double error;
};

Charges
charges(const std::vector<PrecisionLayer>& layers, const precision::Assignment& assignment) {
    Total latency;
    Total error;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const CalibratedRecipe& option = layers[i].options[assignment[i]];
        latency.add(option.latency_us);
        error.add(option.weighted_error);
    }
    return {latency.value(), error.value()};
}
} // namespace

RecipeSelection
select_recipes(std::span<const RecipeRating> recipes, std::span<const double> budgets) {
    std::vector<double> objectives;
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < recipes.size(); ++i) {
        const RecipeRating& recipe = recipes[i];
        if (recipe.error) {
            objectives.push_back(*recipe.error);
            objectives.push_back(recipe.latency_us);
            ids.push_back(i);
        }
    }
    RecipeSelection result;
    for (const std::size_t index : pareto::frontier(objectives, 2)) {
        result.frontier.push_back(ids[index]);
    }
    // At equal error Pareto survivors have equal latency. Keep the first
    // recipe in declaration order. The remaining latencies strictly decrease.
    std::vector<std::size_t>& frontier = result.frontier;
    std::stable_sort(frontier.begin(), frontier.end(), [&](std::size_t a, std::size_t b) {
        return recipes[a].error < recipes[b].error;
    });
    const auto duplicate = [&](std::size_t a, std::size_t b) {
        return recipes[a].error == recipes[b].error;
    };
    frontier.erase(std::unique(frontier.begin(), frontier.end(), duplicate), frontier.end());
    for (const double budget : budgets) {
        const auto limit = std::upper_bound(
            frontier.begin(),
            frontier.end(),
            budget,
            [&](double bound, std::size_t i) { return bound < *recipes[i].error; }
        );
        result.recommendations.emplace_back(
            limit == frontier.begin() ? std::nullopt : std::optional<std::size_t>(limit[-1])
        );
    }
    return result;
}

PrecisionSession::PrecisionSession(
    std::vector<PrecisionLayer> layers,
    std::size_t recipe_count,
    std::span<const double> budgets,
    PrecisionPolicy policy
)
    : layers_(std::move(layers)),
      policy_(policy),
      by_recipe_(recipe_count) {
    if (!std::isfinite(policy.bandwidth)
        || policy.bandwidth <= 0
        || !std::isfinite(policy.cast_traffic_ratio)
        || policy.cast_traffic_ratio < 0) {
        throw std::invalid_argument("Invalid precision cast bandwidth or traffic ratio");
    }
    std::vector<precision::Layer> costs;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const PrecisionLayer& layer = layers_[i];
        if (!std::isfinite(layer.output_elements) || layer.output_elements < 0)
            throw std::invalid_argument("Invalid output element count");
        const std::vector<CalibratedRecipe>& options = layer.options;
        precision::Assignment& order = error_order_.emplace_back(options.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        for (const std::size_t j : order) {
            const CalibratedRecipe& r = options[j];
            if (r.recipe >= recipe_count
                || !std::isfinite(r.activation_bytes)
                || r.activation_bytes < 0
                || !std::isfinite(r.weighted_error)
                || !std::isfinite(r.latency_us)) {
                throw std::invalid_argument("Invalid calibrated precision recipe");
            }
            // Only a recipe seen on every preceding layer can remain uniform.
            if (by_recipe_[r.recipe].size() == i)
                by_recipe_[r.recipe].push_back(j);
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return std::tie(options[a].weighted_error, options[a].latency_us)
                   < std::tie(options[b].weighted_error, options[b].latency_us);
        });
        precision::Layer& prices = costs.emplace_back();
        for (const std::size_t index : order)
            prices.push_back({options[index].weighted_error, options[index].latency_us});
    }
    precision::Solutions solutions = precision::allocate(costs, budgets, policy.buckets);
    for (std::size_t i = 0; i < budgets.size(); ++i) {
        BudgetAllocation& plan = allocations_.emplace_back();
        plan.budget = budgets[i];
        plan.assignment = std::move(solutions[i]);
        if (plan.assignment) {
            for (std::size_t j = 0; j < layers_.size(); ++j) {
                std::size_t& option = (*plan.assignment)[j];
                option = error_order_[j][option];
            }
        }
    }
    advance();
}

void
PrecisionSession::accept_uniform(std::optional<double> rms) {
    const Charges price = charges(layers_, by_recipe_[cursor_]);
    uniforms_.push_back(
        {cursor_,
         decimal::round_scaled(price.latency_us, 1e4),
         reported_error(price.error),
         reported_error(rms.value_or(price.error)),
         rms ? std::optional(trial_) : std::nullopt}
    );
}

void
PrecisionSession::advance() {
    if (phase_ == Phase::Uniform) {
        for (; cursor_ < by_recipe_.size(); ++cursor_) {
            if (by_recipe_[cursor_].size() != layers_.size())
                continue;
            if (policy_.verify)
                return;
            accept_uniform(std::nullopt);
        }
        cursor_ = 0;
        phase_ = Phase::Mixed;
    }
    for (; cursor_ < allocations_.size(); ++cursor_) {
        BudgetAllocation& plan = allocations_[cursor_];
        for (std::size_t i = 0; i < uniforms_.size(); ++i) {
            const UniformPrecision& u = uniforms_[i];
            if (u.effective_error <= plan.budget
                && (!plan.best_uniform || u.latency_us < uniforms_[*plan.best_uniform].latency_us))
                plan.best_uniform = i;
        }
        if (!plan.assignment && plan.best_uniform)
            plan.assignment = by_recipe_[uniforms_[*plan.best_uniform].recipe];
        if (!plan.assignment)
            continue;
        if (policy_.verify)
            return;
        assess_mixed(true);
    }
    phase_ = Phase::Done;
}

double
PrecisionSession::cast_cost(const precision::Assignment& assignment) const {
    double us = 0;
    for (std::size_t i = 1; i < layers_.size(); ++i) {
        const CalibratedRecipe& previous = layers_[i - 1].options[assignment[i - 1]];
        const CalibratedRecipe& current = layers_[i].options[assignment[i]];
        if (previous.recipe == current.recipe)
            continue;
        const double bytes = layers_[i - 1].output_elements
                             * std::max(previous.activation_bytes, current.activation_bytes);
        us += (policy_.cast_traffic_ratio * bytes / std::max(1., policy_.bandwidth)) * 1e6;
    }
    return us;
}

bool
PrecisionSession::upgrade(BudgetAllocation& plan) const {
    precision::Assignment& current = *plan.assignment;
    double best = 0;
    std::size_t layer = 0, replacement = 0;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const std::vector<CalibratedRecipe>& options = layers_[i].options;
        const CalibratedRecipe& old = options[current[i]];
        const precision::Assignment& order = error_order_[i];
        // Consider the nearest strictly more accurate recipe on each layer.
        for (auto it = std::find(order.begin(), order.end(), current[i]); it != order.begin();) {
            const std::size_t next = *--it;
            const double drop = old.weighted_error - options[next].weighted_error;
            if (drop <= 1e-12)
                continue;
            const double score = drop / std::max(1e-6, options[next].latency_us - old.latency_us);
            if (score > best) {
                best = score;
                layer = i;
                replacement = next;
            }
            break;
        }
    }
    if (best == 0)
        return false;
    current[layer] = replacement;
    ++plan.tighten_steps;
    return true;
}

void
PrecisionSession::assess_mixed(bool passed) {
    BudgetAllocation& plan = allocations_[cursor_];
    const Charges price = charges(layers_, *plan.assignment);
    plan.cast_us = cast_cost(*plan.assignment);
    plan.latency_us = price.latency_us + plan.cast_us;
    plan.predicted_error = price.error;
    plan.feasible = passed;
    if (!plan.best_uniform)
        return;
    const UniformPrecision& uniform = uniforms_[*plan.best_uniform];
    if (plan.latency_us > uniform.latency_us + 1e-9 || (policy_.tighten && !passed)) {
        plan.assignment = by_recipe_[uniform.recipe];
        plan.latency_us = uniform.latency_us;
        plan.predicted_error = uniform.predicted_error;
        plan.cast_us = 0;
        if (policy_.verify)
            phase_ = Phase::ReplayUniform;
    }
}

std::optional<PrecisionTrial>
PrecisionSession::pending() const {
    if (phase_ == Phase::Done)
        return std::nullopt;
    return PrecisionTrial{
        trial_,
        phase_ == Phase::Uniform ? by_recipe_[cursor_] : *allocations_[cursor_].assignment
    };
}

void
PrecisionSession::observe(std::size_t trial, std::optional<double> rms) {
    if (phase_ == Phase::Done || trial != trial_)
        throw std::invalid_argument("Observation does not match pending precision trial");
    const bool valid = rms && std::isfinite(*rms) && *rms >= 0;
    if (phase_ == Phase::Uniform) {
        if (valid)
            accept_uniform(rms);
        ++trial_;
    } else {
        BudgetAllocation& plan = allocations_[cursor_];
        plan.trial = trial_++;
        const bool passed = valid && *rms <= plan.budget;
        if (phase_ == Phase::Mixed) {
            if (!passed && policy_.tighten && upgrade(plan))
                return;
            assess_mixed(passed);
            if (phase_ == Phase::ReplayUniform)
                return;
        } else {
            plan.feasible = passed;
            phase_ = Phase::Mixed;
        }
    }
    ++cursor_;
    advance();
}

const std::vector<UniformPrecision>&
PrecisionSession::uniforms() const {
    if (phase_ != Phase::Done)
        throw std::logic_error("Precision verification is pending");
    return uniforms_;
}

const std::vector<BudgetAllocation>&
PrecisionSession::allocations() const {
    if (phase_ != Phase::Done)
        throw std::logic_error("Precision verification is pending");
    return allocations_;
}

} // namespace proofline::transformation
