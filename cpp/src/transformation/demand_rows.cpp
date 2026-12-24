#include "demand_rows.hpp"
#include "standard_ops.hpp"

#include <algorithm>
#include <charconv>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::tail {
using semantics::Effect;
using semantics::Function;
using semantics::Shape;
using semantics::Term;
using Names = std::unordered_set<std::string_view>;

const machine::Target&
hardware(const Context& context) {
    if (context.target)
        return *context.target;
    // Byte and operation counts remain useful without a timing profile.
    static const machine::Target half{.element_bytes = 2}, single{.element_bytes = 4},
        wide{.element_bytes = 8};
    const auto format = semantics::element_name(context.settings.dtype);
    if (format == "fp64")
        return wide;
    return format == "fp16" || format == "bf16" ? half : single;
}

std::string_view
attribute(const Term& term, std::string_view name) {
    const auto it = term.attributes.find(name);
    return it != term.attributes.end() ? it->second : std::string_view{};
}

const Term*
get(const Function& fn, Id id) {
    if (id >= 0 && static_cast<std::size_t>(id) < fn.terms.size() && fn.terms[id].id == id)
        return &fn.terms[id];
    const auto it = std::ranges::find(fn.terms, id, &Term::id);
    return it == fn.terms.end() ? nullptr : &*it;
}

const Term*
option(const Function& fn, const Term& op, std::size_t index, std::string_view keyword) {
    std::string_view names = attribute(op, "keywords");
    const std::size_t count = names.empty() ? 0 : 1 + std::ranges::count(names, ',');
    if (count > op.inputs.size())
        return nullptr;
    const std::size_t positional = op.inputs.size() - count;
    if (index < positional)
        return get(fn, op.inputs[index]);
    for (std::size_t i = positional; i < op.inputs.size(); ++i) {
        const auto sep = names.find(',');
        if (names.substr(0, sep) == keyword)
            return get(fn, op.inputs[i]);
        if (sep == names.npos)
            break;
        names.remove_prefix(sep + 1);
    }
    return nullptr;
}

namespace {

const Node*
argument(const Node* call, std::size_t position, std::string_view name) {
    if (!call)
        return nullptr;
    if (position < call->children("args").size())
        return call->children("args")[position];
    for (const Node* kw : call->children("keywords"))
        if (kw->text("arg") == name)
            return kw->child("value");
    return nullptr;
}

bool
last(std::string_view value, const Term& input) {
    if (value == "-1")
        return true;
    if (!input.type.shape || input.type.shape->empty() || value.empty())
        return false;
    std::size_t index{};
    const auto end = value.data() + value.size();
    const auto [pos, ec] = std::from_chars(value.data(), end, index);
    return ec == std::errc{} && pos == end && index == input.type.shape->size() - 1;
}

bool
last(const Function& fn, const Term* axis, const Term& input) {
    if (!axis)
        return false;
    if (axis->op == "constant")
        return last(attribute(*axis, "value"), input);
    if (axis->op == "neg" && axis->inputs.size() == 1) {
        const auto* literal = get(fn, axis->inputs.front());
        return literal && literal->op == "constant" && attribute(*literal, "value") == "1";
    }
    if (axis->op == "sub" && axis->inputs.size() == 2) {
        const auto* rank = get(fn, axis->inputs[0]);
        const auto* one = get(fn, axis->inputs[1]);
        return rank
               && (rank->op == "dim" || rank->op == "ndim")
               && rank->inputs.size() == 1
               && rank->inputs.front() == input.id
               && one
               && one->op == "constant"
               && attribute(*one, "value") == "1";
    }
    return false;
}

bool
binary(std::string_view op) {
    return op == "add"
           || op == "sub"
           || op == "mul"
           || op == "div"
           || op == "true_divide"
           || op == "maximum"
           || op == "minimum"
           || op == "pow";
}

// LayerNorm accepts either a width or an arbitrary normalized shape. A shape
// consuming two or more dimensions also normalizes the sequence dimension.
bool
one_feature_axis(
    const Context& context,
    const Function& fn,
    const semantics::Member& field,
    const Node* size
) {
    if (size && (size->kind == "List" || size->kind == "Tuple"))
        return size->children("elts").size() == 1 && size->first("elts")->kind != "Starred";
    const auto width = field.attributes.find("normalized_shape");
    if (width == field.attributes.end())
        return false;
    const auto& symbol = width->second;
    const auto initial = field.attributes.find("default." + symbol);
    const std::string& value = initial == field.attributes.end() ? symbol : initial->second;
    if (!value.empty() && value.find_first_not_of("0123456789_") == std::string::npos)
        return true;
    if (!size || (size->kind != "Name" && size->kind != "Attribute"))
        return false;
    const auto* init = context.function(fn.owner + ".__init__");
    if (init) {
        for (const auto& term : init->terms) {
            if (term.op == "argument"
                && attribute(term, "name") == symbol
                && (attribute(term, "annotation") == "int"
                    || attribute(term, "annotation") == "builtins.int"))
                return true;
            // Widths shared with a Linear constructor are scalar even when
            // the Python argument is an unannotated configuration field.
            if (term.block == 0 && term.target == "torch.nn.Linear")
                for (std::size_t i = 0; i < 2; ++i) {
                    const auto* dim = option(*init, term, i, i ? "out_features" : "in_features");
                    if (dim
                        && (attribute(*dim, "name") == symbol
                            || context.text(dim->location) == symbol))
                        return true;
                }
        }
    }
    return false;
}

// A row-local callee receives a single selected tensor. Inside that function
// multiple branches may independently transform the same rows and then join
// (e.g. SiLU(up(x)) * gate(x)). Outside the call each operand occurrence is
// separate: x*x cannot be narrowed by slicing only its first occurrence.
class Rows {
public:
    explicit Rows(const Context& context)
        : context_(context) {}

    bool
    local(const Function& fn, const Term& op) {
        if (op.inputs.empty()
            || !op.writes.empty()
            || !op.dependencies.empty()
            || op.effect == Effect::Write
            || !attribute(op, "value_kind").empty()
            || op.attributes.contains("starred")
            || op.attributes.contains("unbound_operands"))
            return false;
        const Term* input = get(fn, op.inputs[0]);
        if (!input
            || input->op == "constant"
            || !attribute(*input, "value_kind").empty()
            || (input->type.shape && input->type.shape->size() < 2))
            return false;
        if (op.op == "call_module" || op.op == "call_method" || op.op == "call") {
            if (op.inputs.size() != 1 || op.attributes.contains("indirect"))
                return false;
            if (op.op == "call_module" && op.target.starts_with("torch.nn."))
                return module(fn, op, *input);
            const Function* target = context_.function(op.target);
            return target && summary(*target);
        }
        // A functional call may supply all operands by name, out of order.
        // Only a value with the data operand first can use a first-edge edit.
        if (!op.target.empty() && option(fn, op, 0, "input") != input)
            return false;
        if (op.op == "dropout") {
            const auto* mode = option(fn, op, 2, "training");
            return mode
                   && ((mode->op == "constant" && attribute(*mode, "value") == "False")
                       || (inference()
                           && mode->op == "member"
                           && attribute(*mode, "name") == "training"));
        }
        if (op.effect != Effect::Pure)
            return false;
        if (op.op == "linear") {
            const auto* bias = option(fn, op, 2, "bias");
            return op.inputs.size() >= 2 && (!bias || !shape(fn, *bias) || broadcast(fn, *bias));
        }
        if (op.op == "matmul" && op.inputs.size() == 2) {
            const auto* weight = get(fn, op.inputs[1]);
            const Shape* dims = weight ? shape(fn, *weight) : nullptr;
            if (!dims
                && weight
                && weight->op == "view"
                && weight->inputs.size() == 1
                && (attribute(*weight, "name") == "T" || attribute(*weight, "name") == "mT"))
                if (const auto* base = get(fn, weight->inputs.front()))
                    dims = shape(fn, *base);
            return op.target == "torch.mm" || (dims && dims->size() == 2);
        }
        if (op.op == "softmax" || op.op == "log_softmax")
            return last(fn, option(fn, op, 1, "dim"), *input);
        if (op.op == "layer_norm" || op.op == "rms_norm") {
            const auto* size = option(fn, op, 1, "normalized_shape");
            if (!size || (size->op != "tuple" && size->op != "list") || size->inputs.size() != 1)
                return false;
            const auto* width = get(fn, size->inputs.front());
            return width && width->op != "unpack_args";
        }
        if (binary(op.op) && op.inputs.size() >= 2) {
            const auto* rhs = get(fn, op.inputs[1]);
            return rhs && rhs->id != input->id && broadcast(fn, *rhs);
        }
        static const Names unary{
            "abs",
            "neg",
            "square",
            "sqrt",
            "rsqrt",
            "reciprocal",
            "sin",
            "cos",
            "tan",
            "tanh",
            "sigmoid",
            "exp",
            "exp2",
            "expm1",
            "log",
            "log1p",
            "log2",
            "log10",
            "erf",
            "relu",
            "relu6",
            "leaky_relu",
            "gelu",
            "silu",
            "mish",
            "hardswish",
            "hardsigmoid",
            "softplus",
            "float",
            "half",
            "bfloat16",
            "double",
            "type_as",
            "clone",
            "contiguous"
        };
        return unary.contains(op.op);
    }

private:
    const Context& context_;
    std::unordered_map<const Function*, bool> summaries_;

    bool
    inference() const {
        return context_.settings.inference || context_.settings.frozen;
    }

    const Shape*
    shape(const Function& fn, const Term& term) const {
        if (term.type.shape)
            return &*term.type.shape;
        if (term.op == "member" || term.op == "parameter") {
            const auto* slot = context_.member(fn.owner, attribute(term, "name"));
            if (slot && slot->type.shape)
                return &*slot->type.shape;
        }
        return nullptr;
    }

    bool
    broadcast(const Function& fn, const Term& rhs) const {
        if (rhs.op == "constant" || attribute(rhs, "value_kind") == "scalar")
            return true;
        const auto* dims = shape(fn, rhs);
        return dims && (dims->size() < 2 || (*dims)[dims->size() - 2] == "1");
    }

    bool
    module(const Function& fn, const Term& op, const Term& input) {
        static const Names plain{
            "torch.nn.Linear.forward",
            "torch.nn.Identity.forward",
            "torch.nn.GELU.forward",
            "torch.nn.Sigmoid.forward",
            "torch.nn.Tanh.forward",
            "torch.nn.Softplus.forward",
            "torch.nn.LogSigmoid.forward",
            "torch.nn.Softsign.forward"
        };
        if (plain.contains(op.target))
            return true;
        if (op.target == "torch.nn.Dropout.forward")
            return inference();
        const auto* field = context_.member(fn.owner, attribute(op, "member"));
        if (!field)
            return false;
        if (op.target == "torch.nn.Sequential.forward") {
            const auto length = field->attributes.find("length");
            if (length == field->attributes.end())
                return false;
            std::size_t count{};
            const auto& text = length->second;
            const auto [end, error] =
                std::from_chars(text.data(), text.data() + text.size(), count);
            if (error != std::errc{} || end != text.data() + text.size() || !count)
                return false;
            for (std::size_t i = 0; i < count; ++i) {
                const auto* slot =
                    context_.member(fn.owner, field->name + "[" + std::to_string(i) + "]");
                if (!slot || slot->kind != "module")
                    return false;
                Term child;
                child.op = "call_module";
                child.target = slot->target + ".forward";
                child.inputs = {input.id};
                child.attributes["member"] = slot->name;
                if (!local(fn, child))
                    return false;
            }
            return true;
        }
        const Node* source = context_.node(field->location);
        if (source && (source->kind == "Assign" || source->kind == "AnnAssign"))
            source = source->child("value");
        if (op.target == "torch.nn.LayerNorm.forward" || op.target == "torch.nn.RMSNorm.forward")
            return one_feature_axis(context_, fn, *field, argument(source, 0, "normalized_shape"));
        if (!source || source->kind != "Call")
            return false;
        if (op.target == "torch.nn.Softmax.forward" || op.target == "torch.nn.LogSoftmax.forward") {
            const Node* axis = argument(source, 0, "dim");
            return axis && last(context_.text(axis->location), input);
        }
        static const Names activations{
            "torch.nn.ReLU.forward",
            "torch.nn.ReLU6.forward",
            "torch.nn.SiLU.forward",
            "torch.nn.Mish.forward",
            "torch.nn.Hardswish.forward",
            "torch.nn.Hardsigmoid.forward",
            "torch.nn.LeakyReLU.forward"
        };
        if (!activations.contains(op.target))
            return false;
        const Node* inplace =
            argument(source, op.target == "torch.nn.LeakyReLU.forward" ? 1 : 0, "inplace");
        return !inplace || inplace->text("value") == "False";
    }

public:
    bool
    summary(const Function& fn) {
        // A recursive cycle has no established locality. Memoize that initial
        // answer before descending and replace it once the body is known.
        const auto [it, fresh] = summaries_.emplace(&fn, false);
        if (!fresh)
            return it->second;
        const std::size_t argument = fn.owner.empty() ? 0 : 1;
        if (fn.parameters.size() != argument + 1
            || fn.outputs.size() != 1
            || fn.blocks.size() > 1
            || fn.attributes.contains("decorated")
            || fn.attributes.contains("async"))
            return false;
        std::unordered_set<Id> rows;
        for (const Term& term : fn.terms) {
            if (term.op == "argument") {
                if (attribute(term, "name") == fn.parameters[argument])
                    rows.insert(term.id);
                continue;
            }
            if (term.op == "return")
                continue;
            if (term.op == "member" && attribute(term, "name") == "training")
                continue;
            const auto is_row = [&](Id id) { return rows.contains(id); };
            if (std::ranges::none_of(term.inputs, is_row)) {
                if (term.effect != Effect::Pure)
                    return false;
                continue;
            }
            if (term.op == "dtype" || term.op == "dim" || term.op == "device" || term.op == "ndim")
                continue;
            // A reduction normally mixes rows. Recognize a whole custom
            // last-axis RMS reduction only when its body is free of effects.
            if (term.op == "mean") {
                const bool pure = std::ranges::all_of(fn.terms, [](const Term& t) {
                    return t.op == "return" || t.effect == Effect::Pure;
                });
                const bool norm = pure && is_last_axis_norm(context_.program, fn);
                summaries_[&fn] = norm;
                return norm;
            }
            const bool joined = row_join(term) && std::ranges::all_of(term.inputs, is_row);
            if (!joined
                && (!is_row(term.inputs.front())
                    || !local(fn, term)
                    || (term.op != "type_as"
                        && std::ranges::any_of(std::span(term.inputs).subspan(1), is_row))))
                return false;
            rows.insert(term.id);
        }
        const bool valid = rows.contains(fn.outputs.front());
        summaries_[&fn] = valid;
        return valid;
    }
};
} // namespace

bool
row_join(const Term& term) {
    return binary(term.op) && term.inputs.size() == 2 && term.effect == Effect::Pure;
}

bool
row_local(const Context& context, const Function& fn, const Term& term) {
    return Rows(context).local(fn, term);
}

bool
row_program(const Context& context, const Function& fn) {
    return Rows(context).summary(fn);
}

} // namespace proofline::transformation::deploy::tail
