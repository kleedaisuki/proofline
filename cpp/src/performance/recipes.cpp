#include "proofline/performance/recipes.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace proofline::performance {
namespace {
using Frame = std::vector<double>;
using Inputs = std::span<const double>;

void
link_stage(RecipeStage& stage, std::vector<std::string> names) {
    stage.repeat = stage.repeat.bind(names);
    names.emplace_back("i");
    stage.work = stage.work.bind(names);
    // A user dimension can have the same spelling as a local cost. Preserve
    // its original slot for previously bound formulas, and shadow it locally.
    const auto publish = [&](const std::string& field) {
        const auto old = std::ranges::find(names, field);
        if (old != names.end()) {
            while (std::ranges::count(names, *old) > 1 || *old == field)
                old->insert(0, "$");
        }
        names.push_back(field);
    };
    publish("W_fwd");
    stage.traffic = stage.traffic.bind(names);
    publish("Q_fwd");
    std::visit(
        [&](auto& io) {
            if constexpr (std::is_same_v<std::decay_t<decltype(io)>, Formula>) {
                io = io.bind(names);
            } else {
                for (Formula& dim : io)
                    dim = dim.bind(names);
            }
        },
        stage.tiled
    );
    publish("Q_hk_fwd");
    for (auto* f :
         {&stage.dx,
          &stage.dw,
          &stage.store,
          &stage.remat,
          &stage.tiled_backward,
          &stage.saved,
          &stage.recompute,
          &stage.steps,
          &stage.gradient_steps,
          &stage.gradient_input,
          &stage.gradient_parameter}) {
        if (*f)
            *f = (*f)->bind(names);
    }
}

double
tiled_io(const TiledIO& rule, Inputs frame, double traffic) {
    const double element = frame[0], fast = frame[1];
    if (const auto* f = std::get_if<Formula>(&rule))
        return f->evaluate(frame);
    if (const auto* g = std::get_if<GemmShape>(&rule)) {
        const auto& [m, n, k, b] = *g;
        return graph::gemm_io(
            m.evaluate(frame),
            n.evaluate(frame),
            k.evaluate(frame),
            b.evaluate(frame),
            element,
            traffic,
            fast
        );
    }
    const auto& [h, q, k, d, causal] = std::get<AttentionShape>(rule);
    return graph::sdpa_io(
        h.evaluate(frame),
        q.evaluate(frame),
        k.evaluate(frame),
        d.evaluate(frame),
        element,
        traffic,
        fast,
        causal.evaluate(frame) != 0
    );
}

graph::Costs
cost(const RecipeStage& stage, Frame& frame, std::size_t iteration) {
    const std::size_t base = frame.size();
    frame.push_back(static_cast<double>(iteration));
    graph::Costs c;
    c.work = stage.work.evaluate(frame);
    frame.push_back(c.work);
    c.traffic = stage.traffic.evaluate(frame);
    frame.push_back(c.traffic);
    c.tiled_traffic = tiled_io(stage.tiled, frame, c.traffic);
    frame.push_back(c.tiled_traffic);

    const auto eval = [&](const std::optional<Formula>& f, double fallback = 0.) {
        return f ? f->evaluate(frame) : fallback;
    };
    c.dx = eval(stage.dx);
    c.dw = eval(stage.dw);
    c.store_traffic = eval(stage.store);
    c.remat_traffic = eval(stage.remat);
    c.tiled_backward = eval(stage.tiled_backward);
    c.saved_bytes = eval(stage.saved);
    c.recompute_work = eval(stage.recompute);
    c.steps = eval(stage.steps, 1.);
    c.gradient_input = eval(stage.gradient_input, c.dx > 0) != 0.;
    c.gradient_parameter = eval(stage.gradient_parameter, c.dw > 0) != 0.;
    c.gradient_steps = eval(stage.gradient_steps, c.gradient_input || c.gradient_parameter);
    frame.resize(base);
    return c;
}

double
checked_work(const Formula& f, Inputs frame, const char* name) {
    const double result = f.evaluate(frame);
    if (result < 0 || !std::isfinite(result))
        throw std::invalid_argument(
            std::string("work model '")
            + name
            + "' produced invalid FLOPs: "
            + std::to_string(result)
        );
    return result;
}
} // namespace

OperatorRecipe::OperatorRecipe(
    std::string name,
    std::vector<Assignment> assignments,
    std::vector<RecipeStage> stages
)
    : name_(std::move(name)),
      names_{"element_bytes", "fast_bytes", "sdpa_backward_ratio"},
      stages_(std::move(stages)) {
    for (auto& [key, expr] : assignments) {
        if (key.empty()
            || key == "i"
            || key == "op"
            || std::ranges::find(names_, key) != names_.end())
            throw std::invalid_argument(name_ + ": invalid or duplicate variable " + key);
        assignments_.push_back(expr.bind(names_));
        if (key == "input_bytes")
            boundary_[0] = names_.size();
        if (key == "param_bytes")
            boundary_[1] = names_.size();
        if (key == "output_bytes")
            boundary_[2] = names_.size();
        names_.push_back(std::move(key));
    }
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        RecipeStage& stage = stages_[i];
        for (const std::size_t parent : stage.after)
            if (parent >= i)
                throw std::invalid_argument(name_ + ": expected preceding stage dependency");
        link_stage(stage, names_);
    }
}

Frame
OperatorRecipe::variables(const RecipeInputs& inputs) const {
    Frame frame{inputs.element_bytes, inputs.fast_bytes, inputs.sdpa_backward_ratio};
    frame.reserve(names_.size() + 4);
    std::size_t used = 0;
    for (const Formula& expr : assignments_) {
        const std::string& key = names_[frame.size()];
        const auto it = inputs.overrides.find(key);
        const double value = it == inputs.overrides.end() ? expr.evaluate(frame) : it->second;
        if (!std::isfinite(value))
            throw std::invalid_argument(name_ + "." + key + ": expected a finite number");
        used += it != inputs.overrides.end();
        frame.push_back(value);
    }
    if (used != inputs.overrides.size()) {
        std::vector<std::string> unknown;
        for (const auto& entry : inputs.overrides)
            if (std::find(names_.begin() + 3, names_.end(), entry.first) == names_.end())
                unknown.push_back(entry.first);
        std::sort(unknown.begin(), unknown.end());
        std::string message = name_ + ": unknown parameter(s): [";
        for (const auto& key : unknown) {
            if (message.back() != '[')
                message += ", ";
            message += "'" + key + "'";
        }
        throw std::invalid_argument(message + "]");
    }
    return frame;
}

RecipeGraph
OperatorRecipe::instantiate(const RecipeInputs& inputs) const {
    RecipeGraph result;
    result.variables = variables(inputs);
    std::vector<std::vector<graph::Id>> tails(stages_.size());
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        const RecipeStage& stage = stages_[i];
        std::vector<graph::Id>& parents = tails[i];
        std::unordered_set<graph::Id> seen;
        for (const std::size_t incoming : stage.after)
            for (const graph::Id id : tails[incoming])
                if (seen.insert(id).second)
                    parents.push_back(id);

        const double count = stage.repeat.evaluate(result.variables);
        if (!(count >= 0
              && count < static_cast<double>(result.nodes.max_size() - result.nodes.size()))
            || std::trunc(count) != count)
            throw std::invalid_argument(
                name_
                + ": "
                + stage.kind
                + ".repeat must produce a nonnegative integer, got "
                + std::to_string(count)
            );
        // A zero-trip stage forwards its entire incoming cut, including forks.
        for (std::size_t j = 0; j < static_cast<std::size_t>(count); ++j) {
            const graph::Id id = static_cast<graph::Id>(result.nodes.size());
            result.nodes.push_back({id, cost(stage, result.variables, j), std::move(parents)});
            result.origins.emplace_back(i, j);
            parents = {id};
        }
    }
    const auto read = [&](std::size_t k) {
        return boundary_[k] ? result.variables[*boundary_[k]] : 0.;
    };
    result.boundary = {read(0), read(1), read(2)};
    // A standalone operation without a declared boundary has no internal traffic.
    if (result.nodes.size() == 1 && !boundary_[0] && !boundary_[1] && !boundary_[2])
        result.boundary.inputs = result.nodes.front().costs.traffic;
    return result;
}

AttentionAccounting::AttentionAccounting(
    const Formula& dot,
    const Formula& softmax,
    const Formula& softcap,
    const Formula& dropout,
    const Formula& sfu
)
    : dot_(dot.bind(std::vector<std::string>{"pairs", "qk", "value"})),
      softmax_(softmax.bind(std::vector<std::string>{"pairs", "masked"})),
      softcap_(softcap.bind(std::vector<std::string>{"pairs"})),
      dropout_(dropout.bind(std::vector<std::string>{"pairs"})),
      sfu_(sfu.bind(std::vector<std::string>{"softmax", "softcap"})) {}

double
AttentionAccounting::dot(double pairs, double qk, double value) const {
    return checked_work(dot_, std::array{pairs, qk, value}, "attention_dot");
}

AttentionWork
AttentionAccounting::evaluate(
    double pairs,
    double qk,
    double value,
    bool masked,
    bool softcap,
    bool dropout
) const {
    const double tensor = dot(pairs, qk, value);
    const double norm =
        checked_work(softmax_, std::array{pairs, static_cast<double>(masked)}, "attention_softmax");
    const double cap =
        softcap ? checked_work(softcap_, std::array{pairs}, "attention_softcap") : 0.;
    const double drop =
        dropout ? checked_work(dropout_, std::array{pairs}, "attention_dropout") : 0.;
    const double scalar = norm + cap + drop;
    const double sfu = checked_work(sfu_, std::array{norm, cap}, "attention_sfu");
    if (sfu > scalar || !std::isfinite(scalar + tensor))
        throw std::invalid_argument(
            "invalid attention work: scalar="
            + std::to_string(scalar)
            + ", sfu="
            + std::to_string(sfu)
        );
    return {tensor, scalar, sfu};
}
} // namespace proofline::performance
