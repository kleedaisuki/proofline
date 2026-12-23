#include "demand_attention_cost.hpp"

#include "demand_rows.hpp"
#include "demand_types.hpp"
#include "deployment_extent.hpp"
#include "proofline/graph.hpp"
#include "proofline/operators.hpp"

#include <algorithm>
#include <charconv>

namespace proofline::transformation::deploy::tail {
namespace {

using semantics::Function;
using semantics::TensorFacts;
using semantics::Term;
using semantics::ValueType;

struct Matrix {
    double copies;
    std::size_t rows, width;

    double
    elements() const {
        return copies * rows * width;
    }
};

std::optional<Matrix>
matrix(const ValueType& type) {
    if (!type.shape || type.shape->size() < 2)
        return {};
    const auto& shape = *type.shape;
    const std::size_t rank = shape.size();
    Matrix result{1., extent(shape[rank - 2]), extent(shape.back())};
    for (std::size_t i = 0; i + 2 < rank; ++i)
        result.copies *= extent(shape[i]);
    if (!result.copies || !result.rows || !result.width)
        return {};
    return result;
}

// Keep approximations local to the price. They must never turn into type
// facts, authorize a rewrite, or change which definitions the linker sees.
class Geometry {
public:
    Geometry(const Context& context, const BoundCall& invocation)
        : context_(context),
          fn_(invocation.fn),
          invocation_(invocation) {}

    TensorFacts
    facts(const Term& term) const {
        const auto& linked = invocation_.facts.facts;
        const auto it = linked.find(term.id);
        if (it != linked.end() && (it->second.scalar || it->second.dimensions))
            return it->second;
        if (term.op == "constant")
            return infer_tensor(term, {});
        const auto& type = invocation_.type(term);
        if (matrix(type) || term.inputs.empty())
            return {.type = type};
        if (term.op == "getitem")
            return tuple_result(term);
        if (term.op == "call")
            return expanded(term);
        if (term.op != "transpose" && term.op != "permute" && term.op != "contiguous")
            return {.type = type};
        std::vector<TensorFacts> operands;
        for (const Id id : term.inputs)
            operands.push_back(facts(*get(fn_, id)));
        return infer_tensor(Term{.op = term.op, .attributes = term.attributes}, operands);
    }

private:
    const Context& context_;
    const Function& fn_;
    const BoundCall& invocation_;

    // Paired transforms such as rotary embeddings often return the lanes
    // cast back to the corresponding inputs. A cast is a dtype witness, not
    // a shape proof: use the matching input shape only for this estimate.
    TensorFacts
    tuple_result(const Term& term) const {
        const Term& call = *get(fn_, term.inputs.front());
        const auto index = attribute(term, "index");
        if (call.op != "call" || index.empty())
            return {};
        const std::size_t lane = extent(index);
        const Function* callee = context_.function(call.target);
        if (!callee
            || callee->outputs.size() != 1
            || lane >= callee->parameters.size()
            || (lane == 0 && index != "0"))
            return {};
        const Term& tuple = *get(*callee, callee->outputs.front());
        if (tuple.op != "tuple" || lane >= tuple.inputs.size())
            return {};
        const Term& result = *get(*callee, tuple.inputs[lane]);
        if (result.op != "type_as" || result.inputs.size() != 2)
            return {};
        const Term& carrier = *get(*callee, result.inputs.back());
        const auto& name = callee->parameters[lane];
        if (carrier.op != "argument" || attribute(carrier, "name") != name)
            return {};
        const Term* source = option(fn_, call, lane, name);
        return source ? facts(*source) : TensorFacts{};
    }

    // Recover the logical K/V *after* head replication. Replay the helper's
    // shape arithmetic with actual operands. Its one-copy early return and
    // expand/reshape path agree when the repetition factor equals one.
    TensorFacts
    expanded(const Term& call) const {
        const Function* helper = context_.function(call.target);
        if (!helper || helper->outputs.empty())
            return {};
        const Term& result = *get(*helper, helper->outputs.back());
        if ((result.op != "reshape" && result.op != "view")
            || result.inputs.empty()
            || get(*helper, result.inputs.front())->op != "expand")
            return {};
        std::map<Id, TensorFacts> values;
        std::vector<TensorFacts> inputs;
        std::size_t index = 0;
        for (const Term& term : helper->terms) {
            if (term.op == "argument") {
                const Term* actual = option(fn_, call, index++, attribute(term, "name"));
                if (!actual)
                    return {};
                values[term.id] = facts(*actual);
            } else {
                inputs.clear();
                for (const Id id : term.inputs)
                    inputs.push_back(values.at(id));
                values[term.id] = infer_tensor(term, inputs);
            }
            if (term.id == result.id)
                return values.at(term.id);
        }
        return {};
    }
};

std::optional<bool>
enabled(const Function& fn, const Term* term, const Geometry& geometry) {
    if (!term)
        return false;
    // The deployed suffix is queried for inference. Preserve positive
    // unconditional dropout: the emitted helper consumes all original draws.
    if (term->op == "phi" && term->inputs.size() == 3) {
        const Term& test = *get(fn, term->inputs.front());
        if (test.op == "member" && attribute(test, "name") == "training")
            term = get(fn, term->inputs[2]);
    }
    const auto scalar = geometry.facts(*term).scalar;
    if (!scalar)
        return {};
    if (*scalar == "True" || *scalar == "False")
        return *scalar == "True";
    double value{};
    const auto end = scalar->data() + scalar->size();
    const auto [pos, ec] = std::from_chars(scalar->data(), end, value);
    if (ec != std::errc{} || pos != end)
        return {};
    return value != 0.;
}

} // namespace

double
prefix_workspace(const Context& context) {
    if (context.linked.roots.size() != 1)
        return 0.;
    double peak = 0.;
    for (const Function& fn : context.linked.program.functions) {
        for (const Term& term : fn.terms) {
            if (term.op != "scaled_dot_product_attention")
                continue;
            for (const BoundCall& site : bound_calls(context, fn)) {
                if (site.count < 2)
                    continue;
                const Geometry geometry(context, site);
                std::map<Id, double> buffers;
                const auto charge = [&](const Term* value) {
                    if (!value)
                        return;
                    const auto shape = matrix(geometry.facts(*value).type);
                    if (!shape)
                        return;
                    while (value->alias) {
                        const Term* base = get(fn, *value->alias);
                        if (!base || base->id >= value->id)
                            return;
                        value = base;
                    }
                    if (value->op == "argument"
                        || value->op == "parameter"
                        || value->op == "member")
                        return;
                    const auto physical = matrix(site.type(*value));
                    const double count = physical
                                             ? std::min(shape->elements(), physical->elements())
                                             : shape->elements();
                    auto& bytes = buffers[value->id];
                    bytes = std::max(bytes, count * hardware(context).element_bytes);
                };
                charge(option(fn, term, 0, "query"));
                charge(option(fn, term, 1, "key"));
                charge(option(fn, term, 2, "value"));
                double live = 0.;
                for (const auto& [id, bytes] : buffers)
                    live += bytes;
                peak = std::max(peak, live);
            }
        }
    }
    return peak;
}

std::optional<AttentionCost>
price_sdpa(
    const Context& context,
    const BoundCall& invocation,
    const Term& call,
    std::size_t rows
) {
    const auto& fn = invocation.fn;
    if (call.op != "scaled_dot_product_attention"
        || call.attributes.contains("starred")
        || attribute(call, "keywords").contains("**"))
        return {};
    const Term* query = option(fn, call, 0, "query");
    const Term* key = option(fn, call, 1, "key");
    const Term* value = option(fn, call, 2, "value");
    if (!query || !key || !value)
        return {};
    const Geometry geometry(context, invocation);
    const TensorFacts qf = geometry.facts(*query), kf = geometry.facts(*key),
                      vf = geometry.facts(*value);
    const auto q = matrix(qf.type);
    const auto k = matrix(kf.type);
    const auto v = matrix(vf.type);
    if (!q || !k || !v || q->width != k->width || k->rows != v->rows)
        return {};
    auto output = matrix(invocation.type(call));
    if (!output) {
        // Use the ordinary broadcast and grouped-query rules for the output,
        // while billing each operand at its own physical batch/head extent.
        std::vector<TensorFacts> inputs;
        for (const Id id : call.inputs)
            inputs.push_back(
                id == query->id   ? qf
                : id == key->id   ? kf
                : id == value->id ? vf
                                  : geometry.facts(*get(fn, id))
            );
        output =
            matrix(infer_tensor(Term{.op = call.op, .attributes = call.attributes}, inputs).type);
    }
    if (!output)
        return {};
    const auto causal = enabled(fn, option(fn, call, 5, "is_causal"), geometry);
    const auto dropout = enabled(fn, option(fn, call, 4, "dropout_p"), geometry);
    const Term* mask = option(fn, call, 3, "attn_mask");
    if (mask && mask->op == "constant" && attribute(*mask, "value") == "None")
        mask = nullptr;
    const bool narrow =
        rows && rows < q->rows && !dropout.value_or(true) && causal && !(mask && *causal);
    const std::size_t length = narrow ? rows : q->rows;
    const bool triangular = !narrow && causal.value_or(false);
    const bool generate = narrow && *causal && q->rows - length + 1 < k->rows;
    const auto& target = hardware(context);
    const double bytes = target.element_bytes;
    double mask_elements = generate ? double(length) * k->rows : 0.;
    std::string_view mask_dtype;
    if (mask) {
        const auto& type = invocation.type(*mask);
        if (!type.shape)
            return {};
        mask_dtype = semantics::element_name(type.dtype);
        const auto& shape = *type.shape;
        mask_elements = 1.;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            const auto width = extent(shape[i]);
            if (!width)
                return {};
            mask_elements *= i + 2 == shape.size() ? std::min(length, width) : width;
        }
    }
    const bool boolean = generate || mask_dtype == "bool";
    // PyTorch 2.11 attention.cpp converts boolean masks to additive biases.
    // new_ones + tril_ write once then read/write; the conversion reads the
    // predicate and writes a bias, both live through attention.
    const double bias = mask_elements * (mask_dtype == "fp32" ? 4. : bytes);
    const double temporary = (generate ? mask_elements : 0.) + (boolean ? bias : 0.);
    const double preparation =
        (generate ? 3. * mask_elements : 0.) + (boolean ? mask_elements + bias : 0.);
    const std::size_t launches = (generate ? 2 : 0) + (boolean ? 1 : 0);

    // PyTorch's original causal SDPA is upper-left aligned. The retained
    // suffix uses a dense rectangular kernel even with an explicit bias.
    const double pairs = output->copies
                         * (triangular ? double(operators::band_size(length, k->rows, -1, 0, false))
                                       : double(length) * k->rows);
    // Same units as proofline/config/data/work_models.json: two FLOPs per
    // MAC for QK and PV, plus normalization, mask and optional RNG work.
    const double tensor = pairs * 2. * (q->width + v->width);
    const double scalar = pairs * (6. + (mask || generate) + 2. * dropout.value_or(true));
    const double written = output->copies * length * v->width * bytes;
    const double read = (q->copies * length * q->width + k->elements() + v->elements()) * bytes;
    // Streaming attention keeps score tiles on chip. Model a single-split
    // Flash forward with one fp32 log-sum-exp per output row.
    const double lse = output->copies * length * sizeof(float);
    const double traffic = graph::sdpa_io(
        output->copies,
        length,
        k->rows,
        q->width,
        bytes,
        read + written,
        std::max(target.shared_bytes, target.cache_bytes),
        triangular
    );
    machine::Cost main = machine::estimate(
        target,
        {.work = scalar,
         .bytes = traffic + bias + lse,
         .launches = 1,
         .peak_bytes = temporary + lse}
    );
    if (target.peak_flops > 0 && target.bandwidth > 0)
        main.us = std::max(main.us, target.launch_us + 1e6 * tensor / target.peak_flops);
    main.work += tensor;
    if (launches) {
        const auto build = machine::estimate(
            target,
            {.bytes = preparation, .launches = launches, .peak_bytes = temporary}
        );
        main = machine::sequence(build, main);
    }
    return AttentionCost{
        main,
        written,
        !matrix(invocation.type(*query))
            || !matrix(invocation.type(*key))
            || !matrix(invocation.type(*value))
            || !causal
            || !dropout
            || (mask && mask_dtype.empty()),
        q->rows,
        v->width,
        output->copies
    };
}

} // namespace proofline::transformation::deploy::tail
