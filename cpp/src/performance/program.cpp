#include "proofline/program.hpp"

#include "proofline/pareto.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::program {
namespace {

// Keep the expression frame contiguous: an expression always reads a prefix
// whose layout was fixed at link time. No symbol lookup in the candidate loop.
enum Metric : Index { latency, critical_path, capacity, serial, metric_count };

constexpr Index none = std::numeric_limits<Index>::max();

Index
metric_slots(Index resources, Index stages) {
    return metric_count + 2 * (resources + stages);
}

void
validate(const Model& model) {
    if (model.stages.empty() || model.objectives.empty())
        throw std::invalid_argument("a program needs stages and objectives");
    Index width = model.parameters;
    const auto check = [&width](const Expression& code) {
        if (code.arity() > width)
            throw std::invalid_argument("expression reads an undefined slot: " + code.source());
    };
    for (const auto& [name, code] : model.definitions) {
        check(code);
        ++width;
    }
    for (const auto& [name, code] : model.requirements)
        check(code);
    for (const auto& rate : model.rates)
        check(rate.amount);
    std::vector<Index> last(model.rates.size(), none);
    for (Index i = 0; i < model.stages.size(); ++i) {
        const auto& stage = model.stages[i];
        for (Index parent : stage.after) {
            if (parent >= i)
                throw std::invalid_argument(stage.name + ": expected producers before consumers");
        }
        for (const auto& [resource, code] : stage.demand) {
            if (resource >= last.size() || last[resource] == i)
                throw std::invalid_argument(stage.name + ": invalid or duplicate resource index");
            last[resource] = i;
            check(code);
        }
        for (const auto* code : {&stage.latency, &stage.repeat, &stage.when}) {
            if (*code)
                check(**code);
        }
    }
    width += metric_slots(model.rates.size(), model.stages.size());
    for (const auto& [name, code] : model.metrics) {
        check(code);
        ++width;
    }
    for (const auto& [name, code] : model.constraints)
        check(code);
    for (const auto& objective : model.objectives) {
        if (objective.slot >= width)
            throw std::invalid_argument("objective reads an undefined slot");
    }
}

double
evaluate(const Expression& code, std::span<const double> inputs, const std::string& field) {
    try {
        return code.evaluate(inputs);
    } catch (const std::exception& e) {
        throw std::invalid_argument(field + " (" + code.source() + "): " + e.what());
    }
}

double
checked(double value, const std::string& field) {
    if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument(field + ": expected a finite nonnegative quantity");
    return value;
}

class Evaluator {
    const Model& model_;
    const Index start_;
    const Index outputs_;
    Axis frame_;
    Axis rates_;
    std::vector<Index> previous_;
    std::vector<std::optional<Index>> stage_bindings_;
    std::vector<Index> violations_;
    std::optional<Index> binding_;
    Index leaf_ = none;
    std::vector<Index> coordinates_;
    Index context_ = 0;
    Index next_ = none;

    // Consecutive candidates change only a suffix, last axis fastest.
    // Frontier replay can jump to any point, so seek by ID on a miss.
    // Return the number of input slots shared with the previous frame.
    Index
    load(Index id, std::span<const Axis> contexts, std::span<const Axis> axes) {
        const Index first = model_.parameters - axes.size();
        if (id == next_) {
            ++next_;
            for (Index i = axes.size(); i-- > 0;) {
                Index& pos = coordinates_[i];
                const auto& axis = axes[i];
                if (++pos < axis.size()) {
                    frame_[first + i] = axis[pos];
                    return first + i;
                }
                pos = 0;
                frame_[first + i] = axis.front();
            }
            ++context_;
        } else {
            next_ = id + 1;
            context_ = id;
            for (Index i = axes.size(); i-- > 0;) {
                const auto& axis = axes[i];
                coordinates_[i] = context_ % axis.size();
                frame_[first + i] = axis[coordinates_[i]];
                context_ /= axis.size();
            }
        }
        std::copy(contexts[context_].begin(), contexts[context_].end(), frame_.begin());
        return 0;
    }

    void
    derive(Index slot, std::span<const Formula> formulas, Index shared_inputs = 0) {
        // A definition reading another derived value has read_width >
        // model.parameters and is therefore always evaluated in order.
        for (const auto& [name, code] : formulas) {
            if (!shared_inputs || code.read_width() > shared_inputs)
                frame_[slot] = evaluate(code, frame_, name);
            ++slot;
        }
    }

    void
    test(Index offset, std::span<const Formula> tests) {
        for (const auto& [name, code] : tests) {
            if (evaluate(code, frame_, name) == 0)
                violations_.push_back(offset);
            ++offset;
        }
    }

    // An unused resource imposes no duration, even if a machine has no such
    // link. Evaluate each needed rate exactly once, at its first nonzero use.
    double
    charge(Index id, double quantity, bool first_use) {
        if (quantity == 0)
            return 0;
        const auto& [name, code, unit] = model_.rates[id];
        if (first_use) {
            rates_[id] = checked(evaluate(code, frame_, name), name);
            if (unit == Unit::PerSecond && rates_[id] == 0)
                throw std::invalid_argument(name + ": positive demand requires a positive rate");
        }
        return checked(
            unit == Unit::PerSecond ? quantity / rates_[id] : quantity * rates_[id],
            name
        );
    }

    // Independent resource work can overlap within a stage. A latency floor
    // constrains elapsed time without charging an exclusive physical resource.
    double
    duration(Index i, std::span<double> totals) {
        const Stage& s = model_.stages[i];
        stage_bindings_[i].reset();
        if (s.when && evaluate(*s.when, frame_, s.name) == 0)
            return 0;
        const double count = s.repeat ? checked(evaluate(*s.repeat, frame_, s.name), s.name) : 1;
        if (count == 0)
            return 0;
        if (std::trunc(count) != count)
            throw std::invalid_argument(s.name + ".repeat: expected an integer");
        double bound =
            s.latency ? checked(evaluate(*s.latency, frame_, s.name), s.name) * count : 0;
        for (const auto& [id, code] : s.demand) {
            const double quantity = checked(evaluate(code, frame_, s.name) * count, s.name);
            const double seconds = charge(id, quantity, totals[2 * id] == 0);
            totals[2 * id] = checked(totals[2 * id] + quantity, s.name);
            if (seconds > bound) {
                bound = seconds;
                stage_bindings_[i] = id;
            }
        }
        return checked(bound, s.name);
    }

    void
    schedule() {
        auto summary = std::span(frame_).subspan(start_, outputs_);
        const auto totals = summary.subspan(metric_count, 2 * rates_.size());
        const auto times = summary.subspan(metric_count + totals.size());
        std::fill(summary.begin(), summary.end(), 0.0);
        for (Index i = 0; i < model_.stages.size(); ++i) {
            const auto& stage = model_.stages[i];
            double begin = 0;
            previous_[i] = none;
            for (const Index p : stage.after) {
                if (times[2 * p + 1] > begin) {
                    begin = times[2 * p + 1];
                    previous_[i] = p;
                }
            }
            const double seconds = duration(i, totals);
            const double end = begin + seconds;
            times[2 * i] = seconds;
            times[2 * i + 1] = end;
            summary[serial] = checked(summary[serial] + seconds, stage.name);
            if (end > summary[critical_path]) {
                leaf_ = i;
                summary[critical_path] = end;
            }
        }
        for (Index r = 0; r < rates_.size(); ++r) {
            const double seconds = charge(r, totals[2 * r], false);
            totals[2 * r + 1] = seconds;
            if (seconds > summary[capacity]) {
                summary[capacity] = seconds;
                binding_ = r;
            }
        }
        // A fork can saturate a shared resource even when neither arm is long.
        // A dependency chain can also bind while every resource is underused.
        summary[latency] = std::max(summary[critical_path], summary[capacity]);
        if (summary[critical_path] > summary[capacity])
            binding_.reset();
    }

public:
    Evaluator(const Model& model, Index axes)
        : model_(model),
          start_(model.parameters + model.definitions.size()),
          outputs_(metric_slots(model.rates.size(), model.stages.size())),
          frame_(start_ + outputs_ + model.metrics.size()),
          rates_(model.rates.size()),
          previous_(model.stages.size()),
          stage_bindings_(model.stages.size()),
          coordinates_(axes) {}

    void
    operator()(Index id, std::span<const Axis> contexts, std::span<const Axis> axes) {
        violations_.clear();
        binding_.reset();
        leaf_ = none;
        const Index shared_inputs = load(id, contexts, axes);
        try {
            derive(model_.parameters, model_.definitions, shared_inputs);
            test(0, model_.requirements);
            if (!violations_.empty())
                return;
            schedule();
            derive(start_ + outputs_, model_.metrics);
            test(model_.requirements.size(), model_.constraints);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("candidate " + std::to_string(id) + ": " + e.what());
        }
    }

    [[nodiscard]] std::span<const Index>
    violations() const noexcept {
        return violations_;
    }

    [[nodiscard]] double
    objective(const Objective& obj) const noexcept {
        return obj.maximize ? -frame_[obj.slot] : frame_[obj.slot];
    }

    [[nodiscard]] Record
    capture(Index id) const {
        if (!violations_.empty() && violations_.front() < model_.requirements.size()) {
            // Only the initialized prefix belongs to this case. Never expose
            // the preceding case's results for an excluded point.
            return {id, {frame_.begin(), frame_.begin() + start_}, violations_, {}, {}, {}};
        }
        Record row{id, frame_, violations_, {}, binding_, stage_bindings_};
        for (Index i = leaf_; i != none; i = previous_[i])
            row.critical_path.push_back(i);
        std::reverse(row.critical_path.begin(), row.critical_path.end());
        return row;
    }
};

Index
grid_size(Index width, std::span<const Axis> contexts, std::span<const Axis> axes) {
    if (contexts.empty() || axes.size() > width)
        throw std::invalid_argument("invalid context or axis count");
    const auto finite = [](double x) { return std::isfinite(x); };
    for (const auto& row : contexts) {
        if (row.size() != width - axes.size() || !std::ranges::all_of(row, finite))
            throw std::invalid_argument("inconsistent context width or non-finite value");
    }
    Index count = contexts.size();
    for (const auto& axis : axes) {
        if (axis.empty() || !std::ranges::all_of(axis, finite))
            throw std::invalid_argument("an axis must be a nonempty sequence of finite numbers");
        if (count > none / axis.size())
            throw std::overflow_error("Cartesian product exceeds the addressable size");
        count *= axis.size();
    }
    return count;
}
} // namespace

std::vector<std::string>
result_names(std::span<const std::string> resources, std::span<const std::string> stages) {
    std::vector<std::string> names{"latency_s", "critical_path_s", "resource_bound_s", "serial_s"};
    for (const auto& name : resources) {
        names.push_back("demand_" + name);
        names.push_back("time_" + name);
    }
    for (const auto& name : stages) {
        names.push_back("duration_" + name);
        names.push_back("finish_" + name);
    }
    return names;
}

Plan::Plan(Model model)
    : model_(std::move(model)) {
    validate(model_);
}

Solution
Plan::run(std::span<const Axis> contexts, std::span<const Axis> axes, bool frontier_only) const {
    Solution result;
    result.evaluated = grid_size(model_.parameters, contexts, axes);
    result.rejected.resize(model_.requirements.size() + model_.constraints.size());
    Evaluator evaluator(model_, axes.size());
    const auto& goals = model_.objectives;
    std::vector<Index> feasible;
    Axis scores;
    double best = std::numeric_limits<double>::infinity();
    for (Index id = 0; id < result.evaluated; ++id) {
        evaluator(id, contexts, axes);
        if (!frontier_only)
            result.rows.push_back(evaluator.capture(id));
        if (!evaluator.violations().empty()) {
            for (Index violation : evaluator.violations())
                ++result.rejected[violation];
            continue;
        }
        ++result.feasible;
        if (goals.size() == 1) {
            const double value = evaluator.objective(goals.front());
            if (value < best) {
                best = value;
                result.frontier.clear();
            }
            if (value == best)
                result.frontier.push_back(id);
        } else {
            feasible.push_back(id);
            for (const auto& goal : goals)
                scores.push_back(evaluator.objective(goal));
        }
    }
    if (!feasible.empty()) {
        for (Index index : pareto::frontier(scores, goals.size()))
            result.frontier.push_back(feasible[index]);
    }
    if (frontier_only) {
        // Replay only winning rows. This avoids retaining a diagnostic trace
        // for every combination in a potentially very large product.
        for (Index id : result.frontier) {
            evaluator(id, contexts, axes);
            result.rows.push_back(evaluator.capture(id));
        }
    }
    return result;
}

} // namespace proofline::program
