#pragma once

#include "proofline/expression.hpp"
#include "proofline/kernels/dispatch.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace proofline::transformation::equality {

using Id = std::size_t;
using Shape = std::vector<std::uint64_t>;
using Formula = expression::Expression;

// Each use points to an earlier term in the same expression. Symbols identify
// leaves; equal shapes alone do not make two model parameters interchangeable.
struct Term {
    std::string op;
    std::vector<Id> inputs;
    std::string symbol;
    std::string algorithm;
    std::map<std::string, double> attributes;

    auto operator<=>(const Term&) const = default;
};

struct Value {
    Term term;
    Shape shape;
    bool constant;
};

struct TensorExpression {
    std::vector<Value> values;
    Id root;
};

struct RewritePolicy {
    std::set<std::string, std::less<>> rules;
    std::size_t iterations;
    double strassen_min_size;
    double fft_min_kernel;
    double leaf_size;
    double min_launch_us;
    double slower_ratio;
};

// Operand and accumulation epsilons are distinct even for the same graph.
struct ErrorBudget {
    double storage_epsilon;
    double accumulator_epsilon;
    double max_finite;
    double tolerance;
    double matrix_size;
    double condition;
    double mean_to_std;
    std::string format;
};

struct Stability {
    std::string algorithm;
    double amplification;
    double relative_error;
    bool overflow;
    bool stable;
};

struct Amplification {
    Formula formula;
    Formula overflow_when;
    std::set<std::string> overflow_formats;
    bool storage_sensitive;

    [[nodiscard]] Stability
    assess(const std::string& algorithm, const ErrorBudget& budget, double leaf_size) const;
};

struct OperatorCost {
    std::string algorithm;
    std::vector<std::string> inputs;
    std::vector<Formula> bindings;
    Formula work, traffic, kernels;
};

struct SearchPolicy {
    RewritePolicy rewrites;
    std::map<std::string, OperatorCost> costs;
    std::map<std::string, Amplification> amplification;
};

struct Target {
    double throughput, bandwidth, element_bytes;
    kernels::LaunchTarget launch;
    kernels::LaunchPolicy policy;
};

struct Assessment {
    double work{}, traffic{}, kernels{}, wall_us{};
    Stability stability;
};

enum class Rejection { Unstable, Slower };

struct Rejected {
    std::string op;
    Rejection reason;
    Assessment assessment;
};

struct Discovery {
    TensorExpression selected;
    Assessment baseline, candidate;
    std::vector<Rejected> rejected;
    std::size_t classes{}, nodes{}, applications{};
};

// Saturate a private e-graph and extract a stable DAG using the supplied
// hardware/launch model. Input and output IDs are local to each expression.
[[nodiscard]] Discovery discover(
    const TensorExpression& expression,
    const SearchPolicy& policy,
    const Target& target,
    const ErrorBudget& budget,
    bool precompute_constants,
    std::size_t max_nodes
);
} // namespace proofline::transformation::equality
