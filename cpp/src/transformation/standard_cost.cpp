#include "standard_ops.hpp"

#include "demand_attention_cost.hpp"
#include "demand_rows.hpp"
#include "demand_types.hpp"
#include "deployment_cost.hpp"
#include "deployment_extent.hpp"
#include "graph_fusion_runtime.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

using machine::Cost;
using machine::Target;
using semantics::Function;
using semantics::Term;
using tail::BoundCall;
using Slot = std::size_t;
using Values = std::unordered_map<Id, Slot>;

double
elements(const semantics::ValueType& type) {
    if (!type.shape)
        return 0.;
    double size = 1.;
    for (const auto& dimension : *type.shape)
        size *= extent(dimension);
    return std::isfinite(size) ? size : 0.;
}

struct Buffer {
    double count, bytes;
    Slot birth{}, last{};
    bool saved{};
};

// The matched graph already identifies every tensor boundary. Replay the
// original SSA order, expanding only a recognized helper's result cone.
// Constants, axes and epsilon are host values, and a view keeps its slot.
class Schedule {
public:
    Schedule(const Context& context, const StandardOp& op, const BoundCall& call)
        : ctx_(context),
          target_(tail::hardware(context)),
          op_(op),
          call_(call) {}

    std::optional<std::pair<Cost, Cost>> price(bool device);

private:
    const Context& ctx_;
    const Target& target_;
    const StandardOp& op_;
    const BoundCall& call_;
    std::vector<Buffer> buffers_;
    std::vector<double> workspace_{0.};
    Cost original_;
    std::size_t columns_{};
    bool inverted_{};

    std::optional<Slot> run(const Function&, Values, Id, const std::unordered_set<Id>&);
    std::optional<Cost> attention(const Values&, double);
    void finish(Slot output);
};

std::optional<Slot>
Schedule::run(const Function& fn, Values values, Id output, const std::unordered_set<Id>& active) {
    std::unordered_map<std::string_view, Slot> locals;
    const auto bind = [&](const Term& term, Slot slot) {
        values[term.id] = slot;
        const Node* expr = ctx_.node(term.location);
        const Node* name = expr ? syntax::assigned(ctx_.parent(expr)) : nullptr;
        if (name && name->kind == "Name") {
            const auto [it, fresh] = locals.try_emplace(name->text("id"), slot);
            if (!fresh) {
                buffers_[it->second].last = workspace_.size() - 1;
                it->second = slot;
            }
        }
    };
    for (const Term& t : fn.terms) {
        if (!active.contains(t.id) || values.contains(t.id))
            continue;
        std::vector<Slot> inputs;
        for (const Id id : t.inputs)
            if (const auto it = values.find(id); it != values.end())
                inputs.push_back(it->second);
        if (inputs.empty())
            continue;
        const Slot first = inputs.front();
        const Buffer& x = buffers_[first];
        std::string_view op = t.op;
        if (t.target == "torch.nn.ReLU6.forward")
            op = "relu6";
        else if (t.target == "torch.nn.Sigmoid.forward")
            op = "sigmoid";
        else if (t.target == "torch.nn.Hardsigmoid.forward")
            op = "hardsigmoid";
        else if (op == "call_module" || op == "call_method" || op == "call") {
            const Function* helper = ctx_.function(t.target);
            if (!helper
                || helper->outputs.size() != 1
                || &fn != &call_.fn
                || helper->parameters.size() <= (helper->owner.empty() ? 0u : 1u))
                return {};
            const Id root = helper->outputs.front();
            std::unordered_set<Id> cone{root};
            Values args;
            for (auto it = helper->terms.rbegin(); it != helper->terms.rend(); ++it) {
                if (!cone.contains(it->id))
                    continue;
                cone.insert(it->inputs.begin(), it->inputs.end());
                if (it->op == "argument"
                    && tail::attribute(*it, "name")
                           == helper->parameters[helper->owner.empty() ? 0 : 1])
                    args.emplace(it->id, first);
            }
            const auto result = run(*helper, std::move(args), root, cone);
            if (!result)
                return {};
            bind(t, *result);
            continue;
        }
        if (op == "view"
            || op == "transpose"
            || op == "float"
            || op == "type_as"
            || op == "attribute"
            || op == "getitem") {
            // The cast-bearing match is priced only on its fp32 fast path.
            bind(t, first);
            continue;
        }
        const auto step = workspace_.size();
        const bool product = op == "matmul" || op == "bmm";
        const bool reduction =
            op == "mean" || op == "var" || op == "sum" || op == "amax" || op == "max";
        double count = x.count;
        double traffic{};
        const bool save_inputs =
            product
            || op == "square"
            || op == "pow"
            || op == "relu6"
            || op == "clamp"
            || op == "clip"
            || op == "var"
            || op == "amax"
            || ((op == "mul" || op == "div" || op == "true_divide") && inputs.size() == 2);
        std::unordered_set<Slot> seen;
        for (const Slot index : inputs) {
            if (!seen.insert(index).second)
                continue;
            Buffer& input = buffers_[index];
            input.last = step;
            input.saved |= save_inputs;
            traffic += input.bytes;
            count = std::max(count, input.count);
        }
        if (reduction)
            count = x.count / columns_;
        if (op == "masked_fill")
            inverted_ = true;
        const bool saved = op == "exp"
                           || op == "rsqrt"
                           || op == "sqrt"
                           || op == "softmax"
                           || op == "sigmoid"
                           || op == "amax";
        Cost cost;
        if (product) {
            const auto& type = call_.type(t);
            count = elements(type);
            if (!count || type.shape->size() < 2)
                return {};
            const auto n = extent(type.shape->back());
            const auto m = extent((*type.shape)[type.shape->size() - 2]);
            const auto k =
                t.id == output
                    ? columns_
                    : extent(call_.type(*tail::get(fn, op_.inputs.front())).shape->back());
            cost = machine::gemm(target_, m, k, n, static_cast<std::size_t>(count / m / n));
        } else {
            double work = count;
            if (reduction)
                work = x.count * (op == "var" ? 3. : 1.);
            else if (op == "sigmoid" || op == "hardsigmoid")
                work *= 4.;
            else if (op == "softmax")
                work *= 5.;
            else if (op == "relu6" || op == "clamp" || op == "clip")
                work *= 2.;
            const double indices = op == "max" ? count * sizeof(std::int64_t) : 0.;
            cost = machine::estimate(
                target_,
                {.work = work,
                 .bytes = traffic + count * target_.element_bytes + indices,
                 .launches = 1}
            );
        }
        workspace_.push_back(cost.peak_bytes.value_or(0.));
        original_ = machine::sequence(original_, cost);
        bind(t, buffers_.size());
        buffers_.push_back({count, count * target_.element_bytes, step, step, saved});
        // max(dim) returns an int64 index tensor as well as the values.
        if (op == "max")
            buffers_.push_back({count, count * 8., step, step, true});
    }
    for (const auto& [name, slot] : locals)
        buffers_[slot].last = workspace_.size() - 1;
    const auto result = values.find(output);
    if (result == values.end())
        return {};
    return result->second;
}

void
Schedule::finish(Slot output) {
    // At a launch the last-use inputs coexist with the new destination.
    // Forward saves extend lifetimes, rather than counting a second copy.
    std::vector<double> events(workspace_.size() + 1);
    double tape{};
    for (Slot i = 0; i < buffers_.size(); ++i) {
        const auto& buffer = buffers_[i];
        if (!buffer.birth || i == output)
            continue;
        events[buffer.birth] += buffer.bytes;
        if (buffer.saved && ctx_.settings.training)
            tape += buffer.bytes;
        else
            events[buffer.last + 1] -= buffer.bytes;
    }
    double live{}, peak{};
    for (Slot step = 1; step < workspace_.size(); ++step) {
        live += events[step];
        peak = std::max(peak, live + workspace_[step]);
    }
    original_.peak_bytes = peak;
    if (ctx_.settings.training)
        original_.saved_activation_bytes = tape;
}

std::optional<Cost>
Schedule::attention(const Values& values, double output_bytes) {
    // The prospective call inherits the two contractions' output geometry.
    Term sdpa{.id = op_.root, .op = "scaled_dot_product_attention", .inputs = op_.inputs};
    BoundCall invocation = call_;
    const bool masked = op_.inputs.size() == 4;
    if (masked && inverted_) {
        const auto& mask = *tail::get(call_.fn, op_.inputs.back());
        auto type = call_.type(mask);
        type.dtype = "bool";
        invocation.actuals[mask.id] = std::move(type);
    }
    const auto estimate = tail::price_sdpa(ctx_, invocation, sdpa, 0);
    if (!estimate)
        return {};
    auto cost = estimate->cost;
    if (ctx_.settings.training)
        cost.saved_activation_bytes = estimate->heads * estimate->query_length * sizeof(float);
    if (masked) {
        // Exclusion inversion before SDPA, then the all-masked NaN repair.
        const auto& mask = buffers_[values.at(op_.inputs.back())];
        const auto& dims = *call_.type(*tail::get(call_.fn, op_.inputs.back())).shape;
        const double rows = dims.empty() ? 1. : mask.count / extent(dims.back());
        const auto stage = [&](double work, double bytes, double peak) {
            return machine::estimate(
                target_,
                {.work = work, .bytes = bytes, .launches = 1, .peak_bytes = peak}
            );
        };
        if (inverted_) {
            *cost.peak_bytes += mask.count;
            cost = machine::sequence(stage(mask.count, 2. * mask.count, mask.count), cost);
        } else {
            cost = machine::sequence(
                cost,
                stage(mask.count, mask.bytes + mask.count, output_bytes + mask.count)
            );
        }
        cost = machine::sequence(
            cost,
            stage(
                mask.count,
                mask.count + rows,
                output_bytes + rows + (inverted_ ? 0. : mask.count)
            )
        );
        cost = machine::sequence(
            cost,
            stage(
                output_bytes / target_.element_bytes,
                2. * output_bytes + rows,
                output_bytes + rows
            )
        );
    }
    return cost;
}

std::optional<std::pair<Cost, Cost>>
Schedule::price(bool device) {
    Values inputs;
    double reads{};
    const auto& x = call_.type(*tail::get(call_.fn, op_.inputs.front()));
    if (!x.shape || x.shape->empty() || !elements(x) || !target_.element_bytes)
        return {};
    columns_ = extent(x.shape->back());
    const bool sdpa = op_.op == "scaled_dot_product_attention";
    if (sdpa) {
        const auto& k = call_.type(*tail::get(call_.fn, op_.inputs[1]));
        if (!k.shape || k.shape->size() < 2 || !elements(k))
            return {};
        columns_ = extent((*k.shape)[k.shape->size() - 2]);
    }
    const auto format = semantics::element_name(x.dtype.empty() ? ctx_.settings.dtype : x.dtype);
    if (op_.fp32_only && format != "fp32")
        return {};
    for (std::size_t i = 0; i < op_.inputs.size(); ++i) {
        const Id id = op_.inputs[i];
        const auto& input = call_.type(*tail::get(call_.fn, id));
        const double count = elements(input);
        if (!count || (!sdpa && i && (count != columns_ || input.shape->size() != 1)))
            return {};
        if (!input.dtype.empty() && i != 3 && semantics::element_name(input.dtype) != format)
            return {};
        if (inputs.contains(id))
            continue;
        const bool predicate = i == 3 && std::ranges::any_of(op_.members, [&](Id id) {
                                   return tail::get(call_.fn, id)->op == "masked_fill";
                               });
        const double bytes = count * (predicate ? 1 : target_.element_bytes);
        inputs.emplace(id, buffers_.size());
        buffers_.push_back({count, bytes});
        reads += bytes;
    }
    const auto result = run(call_.fn, inputs, op_.root, {op_.members.begin(), op_.members.end()});
    if (!result || !original_.launches)
        return {};
    finish(*result);
    const Buffer& out = buffers_[*result];
    if (sdpa) {
        auto cost = attention(inputs, out.bytes);
        if (!cost)
            return {};
        return std::pair{original_, *cost};
    }
    // Keep useful arithmetic and physical traffic separate. A fused row
    // reduction still evaluates the normalization but streams the row once.
    const double rows = out.count / columns_;
    const bool rms = op_.op == "rms_norm", layer = op_.op == "layer_norm";
    const double work = rms || layer
                            ? out.count * ((rms ? 3. : 5.) + op_.inputs.size() - 1) + 2. * rows
                            : out.count * (op_.op == "hardsigmoid" ? 4. : 5.);
    // Native PyTorch writes the row statistics even in inference. The
    // inference-only device kernel keeps them on chip. They become private
    // forward tape only when the backward pass needs them.
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1649-L1655
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1772-L1775
    const double statistics =
        !device && (rms || layer) ? rows * (rms ? 1. : 2.) * (format == "fp64" ? 8. : 4.) : 0.;
    Cost named = machine::estimate(
        target_,
        {.work = work,
         .bytes = reads + out.bytes + statistics,
         .launches = 1,
         .peak_bytes = statistics}
    );
    if (ctx_.settings.training)
        named.saved_activation_bytes = statistics;
    return std::pair{original_, named};
}

} // namespace

bool
price_standard(
    const Context& ctx,
    const StandardOp& op,
    const graph_fusion::Kernel* kernel,
    Family& family
) {
    const auto& functions = ctx.linked.program.functions;
    const auto fn = std::ranges::find(functions, op.symbol, &Function::symbol);
    if (fn == functions.end())
        return true;
    InvocationPrice original, named;
    for (const auto& call : tail::bound_calls(ctx, *fn)) {
        if (!call.exact || !call.count)
            return true;
        auto pair = Schedule(ctx, op, call).price(kernel != nullptr);
        if (!pair)
            return true;
        if (kernel) {
            const auto backend = ctx.settings.backend == Backend::Cuda ? kernels::Backend::Cuda
                                                                       : kernels::Backend::Triton;
            kernels::LaunchShape shape;
            for (const auto& dim : *call.type(*tail::get(*fn, op.inputs.front())).shape)
                shape.push_back(extent(dim));
            const auto guard = kernels::plan_kernel(
                kernels::kernel_spec(
                    kernel->program,
                    backend,
                    semantics::element_name(ctx.settings.dtype),
                    graph_fusion::contract(ctx.policy.numerics)
                ),
                shape
            );
            if (!guard.supported)
                return false;
            if (kernel->program.family != kernels::KernelFamily::Pointwise)
                pair->second.scratch = guard.block * sizeof(float);
        }
        original.add(pair->first, call.count);
        named.add(pair->second, call.count);
    }
    if (!original.empty()) {
        family.original = original.mean();
        family.alternatives.front().cost = named.mean();
    }
    return true;
}

} // namespace proofline::transformation::deploy
