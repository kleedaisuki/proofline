#include "demand_cost.hpp"
#include "deployment_cost.hpp"

#include "demand_attention_cost.hpp"
#include "demand_types.hpp"
#include "deployment_extent.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <limits>

namespace proofline::transformation::deploy::tail {
namespace {

using machine::Cost;
using semantics::Term;
using semantics::ValueType;
using Size = std::size_t;

std::optional<Size>
selected(RowRange range, Size length, const BoundCall& site) {
    if (!range.parameter.empty()) {
        const auto it = site.bindings.find(range.parameter);
        if (it == site.bindings.end())
            return {};
        const auto width = extent(it->second);
        if (!width && it->second != "0")
            return {};
        return width ? std::min(length, width) : length;
    }
    if (range.count)
        return std::min(length, static_cast<Size>(*range.count));
    const auto index = [length](std::optional<int> bound, Size fallback) {
        if (!bound)
            return fallback;
        if (*bound < 0)
            return length - std::min(length, static_cast<Size>(-*bound));
        return std::min(length, static_cast<Size>(*bound));
    };
    const Size start = index(range.start, 0), stop = index(range.stop, length);
    return start >= stop ? 0 : 1 + (stop - start - 1) / range.step;
}

Size
dimension(const ValueType& type, Size axis) {
    if (!type.shape || type.shape->size() < axis)
        return 0;
    return extent((*type.shape)[type.shape->size() - axis]);
}

// Collapse only axes before the row axis. A broadcast can change this
// multiplicity, and a linear changes the width, never the number of tokens.
struct Panel {
    Size batch{}, width{};
    Size element{}; // Explicit cast width; zero inherits the deployment format.

    [[nodiscard]] double
    elements(Size rows) const {
        return double(batch) * rows * width;
    }
};

Panel
panel(const ValueType& type, Panel fallback = {}) {
    if (!type.shape || type.shape->size() < 2)
        return fallback;
    Size batch = 1;
    for (Size i = 0; i + 2 < type.shape->size(); ++i) {
        const Size n = extent((*type.shape)[i]);
        if (!n || batch > std::numeric_limits<Size>::max() / n)
            return fallback;
        batch *= n;
    }
    const auto width = dimension(type, 1);
    return {batch, width ? width : fallback.width, fallback.element};
}

struct Value {
    Panel shape;
    Size slot{}; // Zero denotes a borrowed input, not a local allocation.
};

struct Allocation {
    double bytes, workspace;
    Size last;
};

// Track backing allocations rather than tensor names. Inputs survive the
// allocation of their consumer's result. A Python local additionally holds
// its tensor until the next assignment to that name or the end of the call.
class Timeline {
public:
    void
    read(Value value) {
        if (value.slot)
            slots_[value.slot].last = slots_.size() - 1;
    }

    Value
    produce(Cost cost, Panel shape, double bytes, Value x = {}, Value y = {}) {
        const Size id = slots_.size();
        slots_.push_back({bytes, cost.peak_bytes.value_or(0.), id});
        read(x);
        read(y);
        total_ = machine::sequence(total_, cost);
        return {shape, id};
    }

    Cost
    finish(Value output, double common) {
        // A view of the last row can keep the *entire* producer alive.
        // Exclude the logical result, not its backing allocation.
        if (output.slot)
            slots_[output.slot].bytes = std::max(0., slots_[output.slot].bytes - common);
        std::vector<double> release(slots_.size());
        double live = 0., peak = 0.;
        for (Size i = 1; i < slots_.size(); ++i) {
            const auto& allocation = slots_[i];
            live += allocation.bytes;
            peak = std::max(peak, live + allocation.workspace);
            release[allocation.last] += allocation.bytes;
            live -= release[i];
        }
        total_.peak_bytes = peak;
        return total_;
    }

private:
    Cost total_;
    std::vector<Allocation> slots_{{}};
};

std::string_view
operation(std::string_view target) {
    if (target.ends_with(".forward"))
        target.remove_suffix(8);
    return target.substr(target.find_last_of('.') + 1);
}

double
arithmetic(std::string_view op) {
    if (op == "LayerNorm" || op == "layer_norm")
        return 7;
    if (op == "GELU" || op == "gelu")
        return 6;
    if (op == "SiLU"
        || op == "silu"
        || op == "RMSNorm"
        || op == "rms_norm"
        || op == "Softmax"
        || op == "softmax"
        || op == "log_softmax")
        return 5;
    if (op == "Sigmoid" || op == "sigmoid")
        return 4;
    if (op == "clone" || op == "contiguous")
        return 0;
    return 1;
}

// Replay the same inference arm in all alternatives. With slice_pushdown
// the attention block stays full and its output is sliced as a view. Only
// attention_tail shrinks the final query and the block's internal edges.
class Pricing {
public:
    Pricing(
        const Context& context,
        const Region& region,
        Size length,
        Size width,
        std::string_view choice
    )
        : context_(context),
          target_(hardware(context)),
          region_(region),
          full_(length),
          width_(width),
          inner_(choice == "attention_tail" ? width : length),
          outer_(choice == "original" ? length : width),
          original_(choice == "original") {}

    std::optional<Cost>
    run(const BoundCall& site, RowRange range) {
        const auto result = execute(site, range.source, true);
        if (!result)
            return {};
        const double bytes = result->shape.elements(width_) * element(result->shape);
        if (range.gather && (original_ || !range.replace_gather)) {
            const auto copy = machine::estimate(target_, {.bytes = 2 * bytes, .launches = 1});
            const auto output = timeline_.produce(copy, result->shape, bytes, *result);
            return timeline_.finish(output, bytes);
        }
        return timeline_.finish(*result, bytes);
    }

    bool approximate{};

    std::optional<Cost>
    rows(const BoundCall& site, const RowProgram& program, Panel input, bool copy) {
        if (!input.width || !input.batch)
            return {};
        std::optional<Value> value{Value{input}};
        if (program.layers.empty()) {
            value = execute(site, site.fn.outputs.front(), false, value, width_);
        } else {
            for (Size i = 0; i < program.repetitions; ++i) {
                Value argument = *value;
                for (const RowLayer& layer : program.layers) {
                    Panel shape = value->shape;
                    if (layer.width)
                        shape.width = layer.width;
                    value = kernel(layer.op, width_, *value, shape);
                    if (!value)
                        return {};
                    if (layer.end_of_slot) {
                        // In 'x = block(x)' the old binding outlives all
                        // temporaries made by that entire Sequential slot.
                        timeline_.read(argument);
                        argument = *value;
                    }
                }
            }
        }
        if (!value || !value->slot)
            return {};
        const double bytes = value->shape.elements(width_) * element(value->shape);
        Cost cost = timeline_.finish(*value, copy ? 0. : bytes);
        if (copy) {
            // Write directly to the final result's slice. The returned
            // tensor is common; just this panel is transient.
            const auto write =
                machine::estimate(target_, {.bytes = 2 * bytes, .launches = 1, .peak_bytes = 0.});
            cost = machine::sequence(cost, write);
        }
        return cost;
    }

private:
    const Context& context_;
    const machine::Target& target_;
    const Region& region_;
    const Size full_, width_, inner_, outer_;
    const bool original_;
    Timeline timeline_;

    Size
    element(Panel shape) const {
        return shape.element ? shape.element : target_.element_bytes;
    }

    std::optional<Value>
    kernel(
        std::string_view op,
        Size rows,
        Value input,
        Panel output,
        Value rhs = {},
        double broadcast = 0.
    ) {
        if (op == "Identity" || op == "Dropout" || op == "dropout")
            return input;
        if (!output.width || !output.batch)
            return {};
        const auto bytes = element(output);
        const double n = output.elements(rows), result = bytes * n;
        Cost cost{};
        if (op == "Linear" || op == "linear" || op == "matmul" || op == "mm") {
            if (!input.shape.width
                || (rows && output.batch > std::numeric_limits<Size>::max() / rows))
                return {};
            if (bytes != target_.element_bytes)
                return {}; // No GEMM profile was supplied for the explicitly cast type.
            cost = machine::gemm(target_, rows * output.batch, input.shape.width, output.width);
        } else {
            const auto x = input.shape.elements(rows), y = rhs.shape.elements(rows);
            if (!x && rows)
                return {};
            const bool layer = op == "LayerNorm" || op == "layer_norm";
            const bool rms = op == "RMSNorm" || op == "rms_norm";
            const double affine = (layer ? 2. : rms ? 1. : 0.) * output.width;
            const double auxiliary = (layer ? 8. : rms ? 4. : 0.) * output.batch * rows;
            cost = machine::estimate(
                target_,
                {.work = op == "mean" ? x : n * arithmetic(op),
                 .bytes = element(input.shape) * x
                          + element(rhs.shape) * y
                          + bytes * (n + affine + broadcast)
                          + auxiliary,
                 .launches = 1,
                 .peak_bytes = auxiliary}
            );
        }
        return timeline_.produce(cost, output, result, input, rhs);
    }

    std::optional<Value>
    attention(const BoundCall& site, const Term& result, Id id) {
        const auto* call = get(site.fn, id);
        if (!call)
            return {};
        const auto sample = price_sdpa(context_, site, *call, inner_ == full_ ? 0 : inner_);
        if (!sample)
            return {};
        approximate |= sample->approximate;
        Panel output = panel(site.type(result));
        if (!output.batch)
            output.batch = static_cast<Size>(sample->heads);
        if (!output.batch)
            return {};
        if (!output.width)
            output.width = static_cast<Size>(sample->heads * sample->value_width / output.batch);
        Value value = timeline_.produce(sample->cost, output, sample->output_bytes);
        // A single query has no sequence stride to reorder. With several
        // rows the head transpose followed by a merge may need a copy.
        if ((result.op == "view" || result.op == "reshape" || result.op == "flatten")
            && inner_ > 1
            && sample->heads > output.batch) {
            approximate = true;
            return kernel("contiguous", inner_, value, output);
        }
        return value;
    }

    std::optional<Value>
    sequential(const BoundCall& site, const Term& call, Value x, Size rows) {
        const auto slots = site.facts.slots.find(call.id);
        if (slots == site.facts.slots.end() || slots->second.empty())
            return {};
        const std::string prefix(attribute(call, "member"));
        // The linker can expose a known prefix of a Sequential. A prefix is
        // insufficient to assign a complete storage bound to this candidate.
        const auto* container = context_.member(site.fn.owner, prefix);
        if (!container
            || !container->attributes.contains("length")
            || extent(container->attributes.at("length")) != slots->second.size())
            return {};
        for (Size i = 0; i < slots->second.size(); ++i) {
            const auto key = prefix + "[" + std::to_string(i) + "]";
            const auto* member = context_.member(site.fn.owner, key);
            if (!member)
                return {};
            const auto kind = operation(member->target);
            Panel output = panel(slots->second[i].type, {x.shape.batch, 0, x.shape.element});
            if (kind == "Linear") {
                if (const auto w = site.members.find(key + ".weight"); w != site.members.end()) {
                    if (const auto width = dimension(w->second, 2))
                        output.width = width;
                }
            } else if (member->target.starts_with("torch.nn.")) {
                output = x.shape;
            } else {
                return {};
            }
            const auto value = kernel(kind, rows, x, output);
            if (!value)
                return {};
            x = *value;
        }
        return x;
    }

    std::optional<Value> execute(
        const BoundCall&,
        Id result,
        bool root,
        std::optional<Value> argument = {},
        Size inherited_rows = 0
    );
};

std::optional<Value>
Pricing::execute(
    const BoundCall& site,
    Id result,
    bool root,
    std::optional<Value> argument,
    Size inherited_rows
) {
    const auto& fn = site.fn;
    const auto body = region_.inner.find(fn.symbol);
    const auto* inner = body != region_.inner.end() ? &body->second : nullptr;
    std::unordered_map<Id, Value> edges;
    std::unordered_map<std::string_view, Value> locals;
    const auto operand = [&](Id id) -> Value {
        if (const auto found = edges.find(id); found != edges.end())
            return found->second;
        const auto* term = get(fn, id);
        return term ? Value{panel(site.type(*term))} : Value{};
    };
    for (const Term& term : fn.terms) {
        const bool outer = root && region_.outer.contains(term.id);
        const bool traced = inner && inner->active.contains(term.id);
        if (argument) {
            // Inside a row-local helper the argument can feed multiple
            // projections. Keep a single slot for each SSA definition.
            if (term.op == "argument"
                && attribute(term, "name") == fn.parameters[fn.owner.empty() ? 0 : 1])
                edges.emplace(term.id, *argument);
            if (term.inputs.empty()
                || !edges.contains(term.inputs.front())
                || term.op == "return"
                || term.op == "dtype"
                || term.op == "device"
                || term.op == "ndim"
                || term.op == "dim")
                continue;
        } else if (!outer && !traced) {
            continue;
        }
        const Size rows = argument ? inherited_rows : outer ? outer_ : inner_;
        std::optional<Value> output;
        if (traced && inner->attention.contains(term.id)) {
            output = attention(site, term, inner->attention.at(term.id));
        } else if (term.op == "loop_result") {
            const auto* call = get(fn, term.inputs.back());
            if (!call)
                return {};
            const auto child = site.callee(context_, *call);
            if (child && child->fn.outputs.size() == 1)
                output = execute(*child, child->fn.outputs.front(), false);
        } else {
            if (term.inputs.empty())
                return {};
            Value x = operand(term.inputs.front());
            const bool call =
                term.op == "call_module" || term.op == "call_method" || term.op == "call";
            if (call && term.target == "torch.nn.Sequential.forward") {
                output = sequential(site, term, x, rows);
            } else if (call && !term.target.starts_with("torch.nn.")) {
                const auto child = site.callee(context_, term);
                if (!child || child->fn.outputs.size() != 1)
                    return {};
                const bool enters_attention = traced && region_.inner.contains(child->fn.symbol);
                output = execute(
                    *child,
                    child->fn.outputs.front(),
                    false,
                    enters_attention ? std::nullopt : std::optional{x},
                    rows
                );
            } else {
                const std::string_view op =
                    call ? operation(term.target) : std::string_view(term.op);
                const bool affine = op == "Linear" || op == "linear" || op == "matmul";
                Panel shape = panel(
                    site.type(term),
                    {x.shape.batch, affine ? 0 : x.shape.width, x.shape.element}
                );
                if (op == "Linear" && (!shape.width || !x.shape.width)) {
                    const auto w =
                        site.members.find(std::string(attribute(term, "member")) + ".weight");
                    if (w != site.members.end()) {
                        if (!shape.width)
                            shape.width = dimension(w->second, 2);
                        if (!x.shape.width)
                            x.shape.width = dimension(w->second, 1);
                    }
                }
                Value rhs;
                double broadcast = 0.;
                if (row_join(term)) {
                    const auto* other = get(fn, term.inputs[1]);
                    if (edges.contains(term.inputs[1])
                        || (other && dimension(site.type(*other), 2) == full_))
                        rhs = operand(term.inputs[1]);
                    else if (other) {
                        const auto& type = site.type(*other);
                        if (type.shape && type.shape->size() == 1)
                            broadcast = dimension(type, 1);
                        else if (dimension(type, 2) == 1)
                            broadcast = panel(type).elements(1);
                    }
                }
                // Many hand-written RMS normalizations execute reductions
                // in fp32 and cast back. The two edges can have different
                // physical sizes even when they have identical shapes.
                Size cast = 0;
                if (term.op == "type_as" && term.inputs.size() == 2)
                    cast = element(operand(term.inputs[1]).shape);
                else if (term.op == "float")
                    cast = 4;
                else if (term.op == "double")
                    cast = 8;
                else if (term.op == "half" || term.op == "bfloat16")
                    cast = 2;
                if (cast && cast == element(x.shape))
                    output = x;
                else {
                    if (cast)
                        shape.element = cast;
                    output = kernel(op, rows, x, shape, rhs, broadcast);
                }
            }
        }
        if (!output)
            return {};
        edges.emplace(term.id, *output);
        const auto* expression = context_.node(term.location);
        const auto* name = expression ? syntax::assigned(context_.parent(expression)) : nullptr;
        if (name && name->kind == "Name") {
            auto& previous = locals[name->text("id")];
            timeline_.read(previous);
            previous = *output;
        }
    }
    if (argument)
        timeline_.read(*argument);
    for (const auto& [_, value] : locals)
        timeline_.read(value);
    const auto it = edges.find(result);
    if (it == edges.end())
        return {};
    return it->second;
}

bool
model(
    const Context& context,
    const semantics::Function& fn,
    const Region& region,
    RowRange range,
    Family& family
) {
    const auto sites = bound_calls(context, fn);
    if (sites.empty())
        return false;
    const auto* source = get(fn, range.source);
    if (!source)
        return false;
    Size full = 0, width = 0, calls = 0;
    bool approximate = false;
    bool exact = true;
    std::vector<InvocationPrice> samples(1 + family.alternatives.size());
    for (const auto& site : sites) {
        calls += site.count;
        exact &= site.exact;
        full = dimension(site.type(*source), 2);
        if (!full && source->op == "scaled_dot_product_attention") {
            const auto kernel = price_sdpa(context, site, *source, 0);
            if (kernel)
                full = kernel->query_length;
        }
        const auto selected_rows = selected(range, full, site);
        if (!full || !selected_rows)
            return false;
        width = *selected_rows;
        for (Size i = 0; i < samples.size(); ++i) {
            const std::string_view choice =
                i ? std::string_view(family.alternatives[i - 1].name) : "original";
            Pricing pricing(context, region, full, width, choice);
            const auto sample = pricing.run(site, range);
            if (!sample)
                return false;
            samples[i].add(*sample, site.count);
            approximate |= pricing.approximate;
        }
    }
    if (!calls)
        return false;
    family.original = samples.front().mean();
    for (Size i = 0; i < family.alternatives.size(); ++i) {
        auto& implementation = family.alternatives[i];
        implementation.cost = samples[i + 1].mean();
        implementation.reason +=
            approximate ? "; estimated layout or opaque extents" : "; linked extents";
        implementation.reason +=
            calls == 1
                ? "; " + std::to_string(full) + " to " + std::to_string(width) + " rows"
                : "; mean per call and maximum workspace over " + std::to_string(calls) + " calls";
        if (!exact)
            implementation.reason += "; symbolic container multiplicity";
    }
    return true;
}

} // namespace

std::optional<machine::Cost>
price_rows(
    const Context& context,
    const BoundCall& site,
    const RowProgram& program,
    const semantics::ValueType& input,
    std::size_t rows,
    bool copy
) {
    const Region region;
    Pricing pricing(context, region, dimension(input, 2), rows, "original");
    return pricing.rows(site, program, panel(input), copy);
}

void
price(
    const Context& context,
    const semantics::Function& fn,
    const Region& region,
    RowRange range,
    Family& family
) {
    if (!model(context, fn, region, range, family))
        for (auto& alternative : family.alternatives)
            alternative.reason += "; symbolic row domain or incomplete shape facts";
}

} // namespace proofline::transformation::deploy::tail
