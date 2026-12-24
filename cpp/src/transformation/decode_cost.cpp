#include "decode_cost.hpp"

#include "decode_graph.hpp"
#include "demand_rows.hpp"
#include "deployment_extent.hpp"
#include "machine_tiles.hpp"
#include "proofline/graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using machine::Cost;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Term;
using Size = std::size_t;
constexpr Size unbounded = std::numeric_limits<Size>::max();

Size
window_size(const FunctionFacts& root, const std::string& window) {
    if (window.empty())
        return unbounded;
    const auto resolve = [&](std::string_view name) {
        return extent(semantics::workload::substitute(name, root.bindings));
    };
    if (const Size direct = resolve(window))
        return direct;
    // A generation method can read self.config.limit even when the
    // constructor received its configuration as a differently named argument.
    for (Size i = window.rfind('.'); i != window.npos; i = window.rfind('.', i - 1)) {
        const auto it = root.bindings.find(window.substr(0, i));
        if (it != root.bindings.end())
            if (const Size bound = resolve(it->second + window.substr(i)))
                return bound;
        if (!i)
            break;
    }
    const auto dot = window.find('.');
    return dot == window.npos ? 0 : resolve(std::string_view(window).substr(dot + 1));
}

Size
visits(const Context& context, const Function& fn) {
    Size result = 0;
    for (const Invocation& edge : context.invocations(fn.symbol)) {
        if (!edge.exact || result > unbounded - edge.count)
            return 0;
        result += edge.count;
    }
    return result ? result : 1;
}

struct Geometry {
    Size batch, prompt, heads, groups, key, value, layers;
    // Shared projections still run once per visit. Grouping equal shapes
    // avoids a new GEMM tile search for every layer of a homogeneous stack.
    std::map<std::pair<Size, Size>, Size> projections;
    double peak_width{};

    void
    linear(Size input, Size output, Size count) {
        projections[{input, output}] += count;
        peak_width = std::max(peak_width, double(input) + output);
    }

    [[nodiscard]] double
    kv_bytes(Size length, const machine::Target& target) const {
        return double(batch) * groups * length * (double(key) + value) * target.element_bytes;
    }
};

Size
axis(const Term* term, Size index) {
    if (!term || !term->type.shape || index >= term->type.shape->size())
        return 0;
    return extent((*term->type.shape)[index]);
}

// A paired rotary helper often returns a tuple built by stacking real
// and imaginary parts. Recover its projected lane for pricing when
// linkage preserves the tuple but lacks a shape for the unpacked value.
const Term*
lane(const Function& fn, const Term* value) {
    if (!value || value->op != "getitem" || value->inputs.empty() || axis(value, 3))
        return value;
    const auto index = tail::attribute(*value, "index");
    const auto* pair = tail::get(fn, value->inputs.front());
    if (!pair || pair->op != "call" || pair->inputs.size() < 2 || (index != "0" && index != "1"))
        return value;
    return tail::get(fn, pair->inputs[index == "1"]);
}

// The decoder's repeated block owns the output and FFN projections as
// well as Q/K/V. The vocabulary projection consumes one row in either
// implementation and belongs to the generation caller, outside this cut.
bool
projections(const Context& context, const Function& attention, Geometry& geometry) {
    std::unordered_set<std::string_view> active{attention.symbol};
    for (const Invocation& visit : context.invocations(attention.symbol))
        if (visit.edge->caller != context.linked.roots.front())
            active.emplace(visit.edge->caller);
    const auto& functions = context.linked.program.functions;
    for (Size i = functions.size(); i-- > 0;) {
        const Function& fn = functions[i];
        if (!active.contains(fn.symbol))
            continue;
        const Size count = visits(context, fn);
        if (!count)
            return false;
        const auto& facts = context.linked.functions[i];
        for (const Term& term : fn.terms) {
            if (term.block || term.inputs.empty())
                continue;
            if (term.op == "call_module" || term.op == "call" || term.op == "call_method")
                active.emplace(term.target);
            // Gate inputs and the pointwise result coexist until the join.
            if (fn.symbol != attention.symbol && term.op == "mul")
                geometry.peak_width = std::max(geometry.peak_width, 3. * axis(&term, 2));
            const auto member = tail::attribute(term, "member");
            if (const auto slots = facts.slots.find(term.id); slots != facts.slots.end()) {
                for (Size index = 0; index < slots->second.size(); ++index) {
                    const auto name = std::string(member) + "[" + std::to_string(index) + "]";
                    const auto* layer = context.member(fn.owner, name);
                    if (!layer || layer->target != "torch.nn.Linear")
                        continue;
                    const auto slot = facts.members.find(name + ".weight");
                    if (slot == facts.members.end()
                        || !slot->second.shape
                        || slot->second.shape->size() != 2)
                        return false;
                    const Size input = extent(slot->second.shape->back());
                    const Size output = extent(slot->second.shape->front());
                    if (!input || !output)
                        return false;
                    geometry.linear(input, output, count);
                }
            }
            if (term.target != "torch.nn.Linear.forward" && term.op != "linear")
                continue;
            Size input = axis(tail::get(fn, term.inputs.front()), 2);
            Size output = axis(&term, 2);
            // A flatten after SDPA may still have a symbolic inferred
            // dimension. Its receiving weight has [out_features,in_features].
            const auto weight = facts.members.find(std::string(member) + ".weight");
            if (weight != facts.members.end()
                && weight->second.shape
                && weight->second.shape->size() == 2) {
                if (!input)
                    input = extent(weight->second.shape->back());
                if (!output)
                    output = extent(weight->second.shape->front());
            }
            if (!input || !output)
                return false;
            geometry.linear(input, output, count);
        }
    }
    return true;
}

Cost
repeated(Cost op, Size calls) {
    op.work *= calls;
    op.bytes *= calls;
    op.launches *= calls;
    op.us *= calls;
    return op;
}

enum class Path { Recompute, Compact, Graph, GroupedGraph };

class Estimate {
public:
    Estimate(const machine::Target& target, const Geometry& geometry)
        : target_(target),
          shape_(geometry),
          tiles_(machine::tiles(target)),
          token_(linear(geometry.batch)) {}

    // prefill/recompute: queries == visible; decode: one query over
    // the whole prefix, with the original upper-left causal flag removed.
    [[nodiscard]] Cost
    forward(Size queries, Size visible, Path path) const {
        const bool cache = path != Path::Recompute;
        const bool grouped = path == Path::GroupedGraph;
        const bool capture = path == Path::Graph || grouped;
        const auto& s = shape_;
        const Size rows = s.batch * queries;
        const double bytes = target_.element_bytes;
        const double heads = double(s.heads) * s.batch;
        const double q = heads * queries * s.key * bytes;
        const double out = heads * queries * s.value * bytes;
        const double kv = s.kv_bytes(visible, target_);
        const bool repeat = !grouped && s.heads > s.groups && s.groups > 1;
        const double expanded = repeat ? kv * s.heads / s.groups : kv;
        // A growing prefix changes attention, not one-token GEMM shapes.
        Cost result = queries == 1 ? token_ : linear(rows);
        const double peak = s.peak_width * rows * bytes + result.peak_bytes.value_or(0.);
        const bool causal = queries == visible;
        const double positions = causal ? queries * (.5 * (double(queries) + 1.)) : double(visible);
        const double pairs = heads * positions;
        const double tensor = 2. * pairs * (s.key + s.value);
        const double mask = capture ? visible * bytes : 0.;
        double workspace = heads * queries * sizeof(float);
        Cost attention;
        if (grouped && bytes == sizeof(float)) {
            // The numerical FP32 path lowers each KV group into QKᵀ,
            // softmax, PV. Both score arrays overlap, unlike tiled SDPA.
            const Size batch = s.batch * s.groups, group_rows = s.heads / s.groups;
            const auto qk = machine::gemm(target_, tiles_, group_rows, s.key, visible, batch);
            const auto pv = machine::gemm(target_, tiles_, group_rows, visible, s.value, batch);
            // Eager CUDA baddbmm stages the broadcast bias in its destination
            // before GEMM. The softmax then reads logits and writes probabilities.
            const auto normalize = machine::estimate(
                target_,
                {.work = 7. * pairs,
                 .bytes = mask + 4. * pairs * bytes,
                 .launches = 2,
                 .peak_bytes = 0.}
            );
            attention = machine::sequence(machine::sequence(qk, normalize), pv);
            workspace = 2. * pairs * bytes + attention.peak_bytes.value_or(0.);
        } else {
            const double traffic = graph::sdpa_io(
                heads,
                queries,
                visible,
                s.key,
                bytes,
                q + expanded + out,
                std::max(target_.shared_bytes, target_.cache_bytes),
                causal
            );
            attention = machine::estimate(
                target_,
                {.work = (6. + capture) * pairs,
                 .bytes = traffic + mask + workspace,
                 .launches = 1,
                 .peak_bytes = 0.}
            );
            if (target_.peak_flops > 0 && target_.bandwidth > 0)
                attention.us =
                    std::max(attention.us, target_.launch_us + 1e6 * tensor / target_.peak_flops);
            attention.work += tensor;
        }
        const auto copy = [&](double traffic, Size launches) {
            const Cost move = machine::estimate(
                target_,
                {.bytes = traffic, .launches = launches, .peak_bytes = 0.}
            );
            attention = machine::sequence(attention, move);
        };
        if (cache)
            copy(2. * s.kv_bytes(queries, target_), 2);
        // Expand of a singleton KV group is a broadcast view. Flattening
        // multiple replicated groups instead materializes both head arrays.
        if (repeat)
            copy(kv + expanded, 2);
        const bool merge = queries != 1 && s.heads > 1;
        if (merge)
            copy(2. * out, 1);
        result = machine::sequence(result, repeated(attention, s.layers));
        if (capture) {
            // Staging the input, unmasking one column and advancing the
            // device cursor happen once per decode step, outside the layers.
            const double metadata = (2. * s.batch + 3.) * sizeof(std::int64_t) + bytes;
            result = machine::sequence(
                result,
                machine::estimate(target_, {.bytes = metadata, .launches = 3, .peak_bytes = 0.})
            );
        }
        // Matmul workspace dies before SDPA. Each layer's outputs feed
        // the next; only the request's cache persists across all layers.
        const double fresh = cache && !causal ? s.kv_bytes(queries, target_) : kv;
        const double live =
            q + (repeat ? expanded : fresh) + out + std::max(workspace, merge ? out : 0.);
        result.peak_bytes = std::max(peak, live);
        return result;
    }

private:
    const machine::Target& target_;
    const Geometry& shape_;
    const machine::Tiles tiles_;
    const Cost token_;

    [[nodiscard]] Cost
    linear(Size rows) const {
        Cost result;
        for (const auto& [dims, count] : shape_.projections) {
            const auto [in, width] = dims;
            const Cost projection = machine::gemm(target_, tiles_, rows, in, width);
            result = machine::sequence(result, repeated(projection, count));
        }
        return result;
    }
};

} // namespace

std::optional<CostPair>
price(
    const Context& context,
    const Function& attention,
    const Term& sdpa,
    Id raw_key,
    Id raw_value,
    const std::string& window,
    bool grouped
) {
    const auto& link = context.linked;
    if (link.roots.size() != 1 || !context.settings.decode_steps)
        return {};
    const Size steps = *context.settings.decode_steps;
    if (steps < 2)
        return {};
    const auto where =
        std::ranges::find(link.program.functions, attention.symbol, &Function::symbol);
    if (where == link.program.functions.end())
        return {};
    const Term* query = tail::option(*where, sdpa, 0, "query");
    const bool swapped = query && query->op == "transpose" && !query->inputs.empty();
    if (swapped)
        query = lane(*where, tail::get(*where, query->inputs.front()));
    const Term* key = lane(*where, tail::get(*where, raw_key));
    const Term* value = lane(*where, tail::get(*where, raw_value));
    Geometry s{
        axis(query, 0),
        axis(query, swapped ? 1 : 2),
        axis(query, swapped ? 2 : 1),
        axis(key, 2),
        axis(key, 3),
        axis(value, 3),
        visits(context, *where)
    };
    const Size limit = window_size(link.functions.back(), window);
    if (!s.batch
        || !s.prompt
        || !s.heads
        || !s.groups
        || !s.key
        || !s.value
        || !s.layers
        || !limit
        || s.heads % s.groups
        || axis(query, 3) != s.key
        || axis(value, 2) != s.groups
        || axis(key, 1) != s.prompt
        || axis(value, 1) != s.prompt
        || !projections(context, *where, s))
        return {};
    s.prompt = std::min(s.prompt, limit);
    const Size growth = std::min(steps - 1, limit - s.prompt);
    const Size capacity = s.prompt + growth;
    if (capacity > unbounded / s.batch)
        return {};
    const auto& target = tail::hardware(context);
    const Estimate estimate(target, s);
    const auto submit = [&](Cost operation, Size launches) {
        operation.us = std::max(operation.us, target.host_launch_us * launches);
        return operation;
    };
    const auto eager = [&](Cost operation) { return submit(operation, operation.launches); };
    CostPair costs;
    if (!growth) {
        costs.original =
            repeated(eager(estimate.forward(capacity, capacity, Path::Recompute)), steps);
        costs.cached = costs.original;
        return costs;
    }

    // The first generated token is sampled from prefill. The final sampled
    // token is never run through the model, hence T + steps - 1 slots.
    const double store = s.layers * s.kv_bytes(capacity, target);
    costs.original = eager(estimate.forward(s.prompt, s.prompt, Path::Recompute));
    const Cost prefill = estimate.forward(s.prompt, s.prompt, Path::Compact);
    costs.cached = eager(prefill);
    costs.cached.retained_bytes = store;
    *costs.cached.peak_bytes += store;
    for (Size i = 1; i <= growth; ++i) {
        const Size length = s.prompt + i;
        costs.original = machine::sequence(
            costs.original,
            eager(estimate.forward(length, length, Path::Recompute))
        );
        costs.cached =
            machine::sequence(costs.cached, eager(estimate.forward(1, length, Path::Compact)));
    }

    if (growth >= graph_min_growth) {
        // Zero-fill future slots before full-capacity masked graph replay.
        // Capture runs once inside this request, not once per graph launch.
        const double bias = std::ceil(double(capacity) / 8.) * 8. * target.element_bytes;
        // The variable-length graph keeps two cumulative offsets and
        // one growing live length per batch row on device. The shape
        // query assumes CUDA flash support for the requested half type.
        const auto& dtype = context.settings.dtype;
        const bool half = dtype == "fp16" || dtype == "bf16";
        const double offsets = half ? (3. * s.batch + 2.) * sizeof(std::int32_t) : 0.;
        const double state = bias + (double(s.batch) + 1.) * sizeof(std::int64_t) + offsets;
        const Cost initialize = machine::estimate(
            target,
            {.bytes = store + state + double(s.prompt) * target.element_bytes,
             .launches = 2 * s.layers + 3 + (half ? 3 : 0),
             .peak_bytes = 0.}
        );
        Cost graph = eager(machine::sequence(prefill, initialize));
        graph.retained_bytes = store + state;
        *graph.peak_bytes += graph.retained_bytes;
        Cost step = estimate.forward(1, capacity, grouped ? Path::GroupedGraph : Path::Graph);
        if (half)
            step = machine::sequence(
                step,
                machine::estimate(
                    target,
                    {.work = double(s.batch),
                     .bytes = 2. * s.batch * sizeof(std::int32_t),
                     .launches = 1,
                     .peak_bytes = 0.}
                )
            );
        graph = machine::sequence(graph, eager(step));
        // Graph output storage is static. A replay publishes a fresh
        // result to the sampling loop so it can retain earlier logits.
        double logits = 0.;
        for (const auto& term : link.program.functions.back().terms)
            if ((term.target == "torch.nn.Linear.forward" || term.op == "linear")
                && axis(&term, 1) == 1)
                logits = double(s.batch) * axis(&term, 2) * target.element_bytes;
        const auto publish =
            machine::estimate(target, {.bytes = 2. * logits, .launches = 1, .peak_bytes = logits});
        graph = machine::sequence(
            graph,
            repeated(submit(machine::sequence(step, publish), 3), growth - 1)
        );
        costs.calibrated_graph = target.graph_capture_us.has_value() && target.host_launch_us > 0;
        graph.us += target.graph_capture_us.value_or(0.);
        costs.graph = graph;
    }
    // Sliding the input window invalidates all previous causal states.
    // The exporter releases them before returning to the original path.
    if (const Size tail = steps - growth - 1) {
        const Cost rest =
            repeated(eager(estimate.forward(capacity, capacity, Path::Recompute)), tail);
        const auto finish = [&](Cost& cost) {
            const double peak = std::max(*cost.peak_bytes, *rest.peak_bytes);
            cost = machine::sequence(cost, rest);
            cost.peak_bytes = peak;
        };
        finish(costs.original);
        finish(costs.cached);
        if (costs.graph)
            finish(*costs.graph);
    }
    return costs;
}

} // namespace proofline::transformation::deploy::decoding
