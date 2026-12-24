#include "standard_ops.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

using semantics::Effect;
using semantics::Function;
using semantics::Program;
using semantics::Term;
using Value = const Term*;
using Functions = std::unordered_map<std::string_view, const Function*>;

std::string
attribute(Value value, std::string_view key) {
    if (value) {
        const auto found = value->attributes.find(key);
        if (found != value->attributes.end())
            return found->second;
    }
    return {};
}

bool
is(Value value, std::string_view op, std::size_t arity) {
    return value
           && value->op == op
           && value->inputs.size() == arity
           && !value->attributes.contains("starred")
           && value->writes.empty()
           && value->effect != Effect::Write;
}

std::optional<double>
number(std::string text) {
    std::erase(text, '_');
    const auto result = decimal::parse(text);
    if (!result || !std::isfinite(*result))
        return {};
    return result;
}

// Pattern matching deals only in dataflow identities. Source spelling and
// statement ownership enter later when a particular alternative is rendered.
class Graph {
public:
    const Function& function;
    const Functions& functions;
    std::unordered_map<Id, std::vector<Id>> users;

    Graph(const Function& fn, const Functions& fs)
        : function(fn),
          functions(fs) {
        definitions_.reserve(fn.terms.size());
        for (const Term& value : fn.terms) {
            definitions_.emplace(value.id, &value);
            for (Id input : value.inputs)
                users[input].push_back(value.id);
        }
    }

    Value
    find(Id id) const {
        const auto it = definitions_.find(id);
        return it == definitions_.end() ? nullptr : it->second;
    }

    Value
    arg(Value op, std::size_t position = 0) const {
        return op && position < op->inputs.size() ? find(op->inputs[position]) : nullptr;
    }

    Value
    option(Value op, std::size_t position, std::string_view name) const {
        const std::string keys = attribute(op, "keywords");
        if (keys.empty())
            return arg(op, position);
        const auto n = static_cast<std::size_t>(std::ranges::count(keys, ',')) + 1;
        if (n > op->inputs.size())
            return nullptr;
        std::size_t slot = op->inputs.size() - n;
        if (position < slot)
            return arg(op, position);
        std::string_view rest(keys);
        while (!rest.empty()) {
            const auto comma = rest.find(',');
            if (rest.substr(0, comma) == name)
                return arg(op, slot);
            if (comma == rest.npos)
                break;
            rest.remove_prefix(comma + 1);
            ++slot;
        }
        return nullptr;
    }

    std::optional<double>
    literal(Value op) const {
        if (is(op, "neg", 1)) {
            if (const auto positive = literal(arg(op)))
                return -*positive;
        } else if (is(op, "constant", 0)) {
            const auto kind = attribute(op, "kind");
            if (kind == "int" || kind == "float")
                return number(attribute(op, "value"));
        }
        return {};
    }

    bool
    last(Value op, bool keep) const {
        if (!op || op->effect != Effect::Pure || option(op, 0, "input") != arg(op))
            return false;
        const bool variance = op->op == "var";
        if (op->inputs.size() != (variance ? 4 : keep ? 3 : 2))
            return false;
        // LayerNorm divides by N. torch.var defaults to a denominator of
        // N - 1, expressed as either 'correction' or the older 'unbiased'.
        if (variance
            && attribute(option(op, 2, "unbiased"), "value") != "False"
            && literal(option(op, 2, "correction")) != 0)
            return false;
        Value dim = option(op, 1, "dim");
        if (keep && (is(dim, "tuple", 1) || is(dim, "list", 1)))
            dim = arg(dim);
        const auto axis = literal(dim);
        if (axis != -1) {
            const Value input = arg(op);
            if (!input
                || !input->type.shape
                || input->type.shape->empty()
                || axis != static_cast<double>(input->type.shape->size() - 1))
                return false;
        }
        return !keep || attribute(option(op, variance ? 3 : 2, "keepdim"), "value") == "True";
    }

    const Function*
    callee(Value call) const {
        if (!call
            || call->attributes.contains("starred")
            || call->attributes.contains("decorated")
            || call->attributes.contains("dynamic"))
            return nullptr;
        const auto found = functions.find(call->target);
        if (found == functions.end())
            return nullptr;
        const Function& fn = *found->second;
        if (fn.blocks.size() > 1
            || fn.outputs.size() != 1
            || fn.attributes.contains("decorated")
            || fn.attributes.contains("async"))
            return nullptr;
        return &fn;
    }

private:
    std::unordered_map<Id, Value> definitions_;
};

struct Pattern {
    std::string op;
    std::vector<Value> inputs;
    Value epsilon{}, scale{};
    std::string inherited_eps;
    bool fp32_only{}, reciprocal{}, invert_mask{};
    Value helper{};
};

// A custom helper is transparent here only if its output expression accounts
// for all its work. A logging call or a write inside the helper stays observable.
bool
transparent(const Function& fn, Value helper = nullptr) {
    for (const Term& term : fn.terms)
        if (&term != helper && term.effect != Effect::Pure && term.op != "return")
            return false;
    return true;
}

Value
square_input(const Graph& g, Value op) {
    if (is(op, "square", 1)
        || (is(op, "pow", 2) && g.literal(g.arg(op, 1)) == 2)
        || (is(op, "mul", 2) && g.arg(op) == g.arg(op, 1)))
        return g.arg(op);
    return nullptr;
}

bool
scalar(const Graph& g, Value value) {
    if (!value)
        return false;
    if (g.literal(value) || attribute(value, "value_kind") == "scalar")
        return true;
    if (value->op == "member")
        return attribute(value, "kind") == "field" || value->effect == Effect::State;
    if (value->op == "argument")
        return !value->type.shape && attribute(value, "annotation") != "torch.Tensor";
    if (is(value, "size", 2) || (is(value, "getitem", 2) && is(g.arg(value), "shape", 1)))
        return true;
    if (value->target == "math.sqrt" && is(value, "call", 1))
        return scalar(g, g.arg(value));
    if (is(value, "pow", 2))
        return scalar(g, g.arg(value)) && g.literal(g.arg(value, 1)).has_value();
    return false;
}

Value
centering_input(const Graph& g, Value op) {
    if (!is(op, "sub", 2))
        return nullptr;
    const Value mean = g.arg(op, 1);
    return is(mean, "mean", 3) && g.last(mean, true) && g.arg(mean) == g.arg(op) ? g.arg(op)
                                                                                 : nullptr;
}

bool
affine_operand(Value value) {
    return value && (value->op == "parameter" || value->op == "argument" || value->op == "member");
}

std::optional<Pattern>
normalization_core(const Graph& g, Value root) {
    // Match both x * rsqrt(mean(square(x)) + eps) and x / sqrt(...).
    if (!is(root, "mul", 2) && !is(root, "div", 2) && !is(root, "true_divide", 2))
        return {};
    const bool mul = root->op == "mul";
    Value input = g.arg(root), inverse = g.arg(root, 1);
    if (mul && is(input, "rsqrt", 1))
        std::swap(input, inverse);
    if (!is(inverse, mul ? "rsqrt" : "sqrt", 1))
        return {};
    const Value add = g.arg(inverse);
    if (!is(add, "add", 2))
        return {};
    Value mean = g.arg(add), eps = g.arg(add, 1);
    if (eps && (eps->op == "mean" || eps->op == "var"))
        std::swap(mean, eps);
    if (!input
        || !mean
        || (mean->op != "mean" && mean->op != "var")
        || !g.last(mean, true)
        || !scalar(g, eps))
        return {};
    const Value squared = mean->op == "mean" ? square_input(g, g.arg(mean)) : nullptr;
    const auto classify = [&](Value numerator) -> std::optional<Pattern> {
        if (!numerator)
            return {};
        const Value x = centering_input(g, numerator);
        if (squared == numerator)
            return Pattern{x ? "layer_norm" : "rms_norm", {x ? x : numerator}, eps};
        if (x && mean->op == "var" && (g.arg(mean) == x || g.arg(mean) == numerator))
            return Pattern{"layer_norm", {x}, eps};
        return {};
    };
    if (auto match = classify(input))
        return match;
    // Multiplication by a learned gain may precede the division.
    if (is(input, "mul", 2)) {
        for (std::size_t i : {0, 1}) {
            const Value weight = g.arg(input, 1 - i);
            if (affine_operand(weight)) {
                if (auto match = classify(g.arg(input, i))) {
                    match->inputs.push_back(weight);
                    return match;
                }
            }
        }
    }
    return {};
}

std::optional<Pattern>
normalized(const Graph& g, Value value) {
    if (!value)
        return {};
    // Karpathy-style modules split the reduction into a method, convert to
    // FP32 before that method and convert back before the learned multiply.
    const bool cast = is(value, "type_as", 2);
    const Value inner = cast ? g.arg(value) : value;
    auto norm = normalization_core(g, inner);
    if (!norm) {
        const Function* fn = g.callee(inner);
        if (!fn || !transparent(*fn) || inner->inputs.empty())
            return {};
        const Graph body(*fn, g.functions);
        norm = normalization_core(body, body.find(fn->outputs.front()));
        if (!norm || norm->inputs.size() != 1)
            return {};
        const std::size_t self = fn->owner.empty() ? 0 : 1;
        if (fn->parameters.size() <= self
            || norm->inputs.front()->op != "argument"
            || attribute(norm->inputs.front(), "name") != fn->parameters[self])
            return {};
        norm->inputs.front() = g.option(inner, 0, fn->parameters[self]);
        if (!norm->inputs.front())
            return {};
        norm->helper = inner;
        const Value eps = norm->epsilon;
        if (eps->op == "member" && !inner->receiver.empty()) {
            norm->inherited_eps = inner->receiver + "." + attribute(eps, "name");
        } else if (body.literal(eps)) {
            if (eps->op != "constant")
                return {};
            norm->inherited_eps = attribute(eps, "value");
        } else if (
            eps->op == "argument"
            && fn->parameters.size() == self + 2
            && fn->parameters.back() == attribute(eps, "name")
        ) {
            if (inner->inputs.size() == 2) {
                norm->epsilon = g.option(inner, 1, fn->parameters.back());
                if (!scalar(g, norm->epsilon))
                    return {};
            } else if (number(attribute(eps, "default"))) {
                norm->inherited_eps = attribute(eps, "default");
            } else {
                return {};
            }
        } else {
            return {};
        }
        if (!norm->inherited_eps.empty())
            norm->epsilon = nullptr;
        if (inner->inputs.size() != (norm->epsilon ? 2 : 1))
            return {};
    }
    if (cast) {
        const Value up = norm->inputs.front();
        if (norm->inputs.size() != 1 || !is(up, "float", 1) || g.arg(up) != g.arg(value, 1))
            return {};
        norm->inputs.front() = g.arg(up);
        norm->fp32_only = true;
    }
    return norm;
}

std::optional<Pattern>
scaled_norm(const Graph& g, Value op) {
    if (is(op, "mul", 2)) {
        for (std::size_t i : {0, 1}) {
            const Value weight = g.arg(op, 1 - i);
            if (!affine_operand(weight))
                continue;
            if (auto p = normalized(g, g.arg(op, i)); p && p->inputs.size() == 1) {
                p->inputs.push_back(weight);
                return p;
            }
        }
    }
    return normalized(g, op);
}

std::optional<Pattern>
normalization(const Graph& g, Value op) {
    if (!is(op, "add", 2))
        return scaled_norm(g, op);
    for (std::size_t i : {0, 1}) {
        const Value bias = g.arg(op, 1 - i);
        if (!affine_operand(bias))
            continue;
        auto p = scaled_norm(g, g.arg(op, i));
        if (p && p->op == "layer_norm" && p->inputs.size() == 2) {
            p->inputs.push_back(bias);
            return p;
        }
    }
    return {};
}

Value
clip_six(const Graph& g, Value op) {
    if ((is(op, "call_module", 1) && op->target == "torch.nn.ReLU6.forward")
        || is(op, "relu6", 1)
        || (op
            && op->op == "relu6"
            && op->inputs.size() == 2
            && attribute(g.arg(op, 1), "kind") == "bool"
            && (attribute(op, "keywords").empty() || attribute(op, "keywords") == "inplace")))
        return g.arg(op);
    if ((is(op, "clamp", 3) || is(op, "clip", 3))
        && g.literal(g.option(op, 1, "min")) == 0
        && g.literal(g.option(op, 2, "max")) == 6)
        return g.arg(op);
    return nullptr;
}

Value
ramp(const Graph& g, Value op) {
    const Value up = clip_six(g, op);
    if (!is(up, "add", 2))
        return nullptr;
    for (std::size_t i : {0, 1})
        if (g.literal(g.arg(up, i)) == 3)
            return g.arg(up, 1 - i);
    return nullptr;
}

Value
hard_gate(const Graph& g, Value op, bool follow = true) {
    if (is(op, "hardsigmoid", 1))
        return g.arg(op);
    if ((is(op, "div", 2) || is(op, "true_divide", 2)) && g.literal(g.arg(op, 1)) == 6)
        return ramp(g, g.arg(op));
    if (!follow || !op || op->inputs.size() != 1)
        return nullptr;
    if (op->target == "torch.nn.Hardsigmoid.forward")
        return g.arg(op);
    const Function* fn = g.callee(op);
    if (!fn)
        return nullptr;
    const Graph body(*fn, g.functions);
    const Value output = body.find(fn->outputs.front());
    const Value x = hard_gate(body, output, false);
    const Value clip = body.arg(output);
    if (!x
        || x->op != "argument"
        || !transparent(*fn, clip && clip->target == "torch.nn.ReLU6.forward" ? clip : nullptr))
        return nullptr;
    const std::size_t self = fn->owner.empty() ? 0 : 1;
    return fn->parameters.size() == self + 1 && attribute(x, "name") == fn->parameters.back()
               ? g.arg(op)
               : nullptr;
}

std::optional<Pattern>
activation(const Graph& g, Value op) {
    if (is(op, "mul", 2)) {
        for (std::size_t i : {0, 1}) {
            const Value x = g.arg(op, i), gate = g.arg(op, 1 - i);
            if (!x || !gate)
                continue;
            if ((is(gate, "sigmoid", 1) || gate->target == "torch.nn.Sigmoid.forward")
                && g.arg(gate) == x)
                return Pattern{"silu", {x}};
            if (hard_gate(g, gate) == x)
                return Pattern{"hardswish", {x}};
        }
    }
    if ((is(op, "div", 2) || is(op, "true_divide", 2)) && g.literal(g.arg(op, 1)) == 6) {
        const Value numerator = g.arg(op);
        if (is(numerator, "mul", 2))
            for (std::size_t i : {0, 1}) {
                const Value x = g.arg(numerator, i);
                if (x && ramp(g, g.arg(numerator, 1 - i)) == x)
                    return Pattern{"hardswish", {x}};
            }
        if (const Value x = ramp(g, numerator))
            return Pattern{"hardsigmoid", {x}};
    }
    return {};
}

Value
probability_input(const Graph& g, Value op, bool numerical) {
    if (op && op->op == "softmax" && g.last(op, false))
        return g.arg(op);
    if (!is(op, "div", 2) && !is(op, "true_divide", 2))
        return nullptr;
    const Value numerator = g.arg(op), denominator = g.arg(op, 1);
    if (!is(numerator, "exp", 1) || !is(denominator, "sum", 3) || !g.last(denominator, true))
        return nullptr;
    const Value other = g.arg(denominator);
    if (!is(other, "exp", 1) || g.arg(other) != g.arg(numerator))
        return nullptr;
    const Value shifted = g.arg(numerator);
    if (is(shifted, "sub", 2)) {
        Value reduction = g.arg(shifted, 1);
        if (is(reduction, "attribute", 1) && attribute(reduction, "name") == "values")
            reduction = g.arg(reduction);
        else if (is(reduction, "getitem", 2) && g.literal(g.arg(reduction, 1)) == 0)
            reduction = g.arg(reduction);
        if ((is(reduction, "amax", 3) || is(reduction, "max", 3))
            && g.arg(reduction) == g.arg(shifted)
            && g.last(reduction, true))
            return g.arg(shifted);
    }
    // Stabilizing an unshifted exponential also changes overflow behavior.
    return numerical ? shifted : nullptr;
}

Value
transposed_key(const Graph& g, Value transpose) {
    const Value key = g.arg(transpose);
    if (!key)
        return nullptr;
    const auto& shape = key->type.shape;
    if (is(transpose, "view", 1)) {
        const auto attr = attribute(transpose, "name");
        if (attr == "mT" || (attr == "T" && shape && shape->size() == 2))
            return key;
    }
    if (!is(transpose, "transpose", 3))
        return nullptr;
    const auto axis = [&](std::size_t i) {
        auto dim = g.literal(g.arg(transpose, i));
        if (dim && *dim >= 0 && shape)
            *dim -= static_cast<double>(shape->size());
        return dim;
    };
    const auto a = axis(1), b = axis(2);
    return ((a == -1 && b == -2) || (a == -2 && b == -1)) ? key : nullptr;
}

bool
negative_infinity(const Graph& g, Value term) {
    if (is(term, "neg", 1))
        return g.arg(term)
               && (g.arg(term)->target == "torch.inf" || g.arg(term)->target == "math.inf");
    if (!is(term, "call", 1)
        || (attribute(term, "callee") != "float" && term->target != "builtins.float"))
        return false;
    const auto value = attribute(g.arg(term), "value");
    return value == "'-inf'" || value == "\"-inf\"";
}

std::optional<Pattern>
attention(const Graph& g, Value output, bool numerical) {
    if (!is(output, "matmul", 2) && !is(output, "bmm", 2))
        return {};
    Value score = probability_input(g, g.arg(output), numerical);
    if (!score)
        return {};
    Pattern pattern{"scaled_dot_product_attention"};
    Value mask{};
    if (is(score, "add", 2)) {
        mask = g.arg(score, 1);
        score = g.arg(score);
    } else if (is(score, "masked_fill", 3) && negative_infinity(g, g.arg(score, 2))) {
        // masked_fill excludes true entries; SDPA includes true entries.
        mask = g.arg(score, 1);
        pattern.invert_mask = true;
        score = g.arg(score);
    }
    if (is(score, "mul", 2) || is(score, "div", 2) || is(score, "true_divide", 2)) {
        pattern.reciprocal = score->op != "mul";
        pattern.scale = g.arg(score, 1);
        score = g.arg(score);
        if (!pattern.reciprocal && scalar(g, score))
            std::swap(score, pattern.scale);
        if (!scalar(g, pattern.scale) || (pattern.reciprocal && g.literal(pattern.scale) == 0))
            return {};
    }
    if (!is(score, "matmul", 2) && !is(score, "bmm", 2))
        return {};
    const Value q = g.arg(score), k = transposed_key(g, g.arg(score, 1)), v = g.arg(output, 1);
    if (!q || !k || !v)
        return {};
    pattern.inputs = {q, k, v};
    if (mask)
        pattern.inputs.push_back(mask);
    return pattern;
}

Functions
definitions(const Program& program) {
    Functions result;
    for (const auto& fn : program.functions)
        result.emplace(fn.symbol, &fn);
    return result;
}

using namespace syntax;

const Node*
statement(const Context& ctx, const Node* current) {
    while (current && !assigned(current) && current->kind != "Return" && current->kind != "Expr")
        current = ctx.parent(current);
    return current;
}

// An operand uses the caller's spelling, not necessarily its definition's.
// Only private, contiguous, consumed assignments can disappear. Expansion
// supplies an expression for runtime domains retaining the original math.
class Cut {
public:
    Cut(const Context& ctx, const Graph& graph, Value root, const Pattern& pattern)
        : ctx_(ctx),
          graph_(graph),
          root_(root),
          pattern_(pattern) {}

    std::optional<StandardOp> render();

private:
    const Context& ctx_;
    const Graph& graph_;
    Value root_;
    const Pattern& pattern_;
    std::unordered_map<Value, std::string> leaves_;
    std::unordered_set<Id> matched_;
    std::vector<const Node*> assignments_;
    std::unordered_set<const Node*> shared_;
    std::vector<std::string> guards_;

    bool walk(Value term, const Node* use);
    bool private_suite() const;
    std::string fallback(const Node* node) const;
    std::string call(StandardOp& result);
};

bool
Cut::walk(Value term, const Node* use) {
    if (!term || !use)
        return false;
    if (term == pattern_.epsilon
        || term == pattern_.scale
        || std::ranges::find(pattern_.inputs, term) != pattern_.inputs.end()) {
        // A named op can inspect shape/dtype in addition to passing tensors.
        // Re-evaluating an upstream producer for each such use changes work.
        const bool inspect = pattern_.op == "rms_norm"
                             || pattern_.op == "layer_norm"
                             || pattern_.op == "scaled_dot_product_attention";
        if (inspect && term != pattern_.scale && term != pattern_.epsilon && use->dotted().empty())
            return false;
        const auto text = expression(ctx_, use);
        const auto [it, fresh] = leaves_.emplace(term, text);
        return !text.empty() && (fresh || it->second == text);
    }
    if (term->op == "constant" || graph_.literal(term) || negative_infinity(graph_, term))
        return true;
    if (!matched_.insert(term->id).second)
        return true;
    if (term->block != root_->block || !term->dependencies.empty() || !term->writes.empty())
        return false;
    const Node* expr = ctx_.node(term->location);
    if (!expr)
        return false;
    if (use->kind == "Name" && term->location != use->location) {
        const Node* owner = ctx_.parent(expr);
        const Node* name = assigned(owner);
        if (!name
            || owner->child("value") != expr
            || name->kind != "Name"
            || name->text("id") != use->text("id"))
            return false;
        assignments_.push_back(owner);
        if (graph_.users.at(term->id).size() > 1)
            shared_.insert(owner);
    }
    // Effects of a known gate/helper were inspected in the matcher. ReLU6's
    // in-place update, if any, touches only the private offset addition.
    const bool module = term->op == "call_module";
    if (term->effect != Effect::Pure
        && !module
        && term->op != "call_method"
        && term->op != "relu6"
        && term->op != "call"
        && term->op != "attribute")
        return false;
    const Function* helper = graph_.callee(term);
    const auto clamp = [](const Term& t) { return t.op == "clamp" || t.op == "clip"; };
    if ((clamp(*term) || (helper && std::ranges::any_of(helper->terms, clamp)))
        && !ctx_.settings.inference
        && !ctx_.settings.frozen) {
        // clamp propagates a different derivative at the two saturation
        // boundaries than ReLU6. Preserve it when gradients are observed.
        if (ctx_.settings.training)
            return false;
        guards_.push_back("not " + ctx_.torch_alias(term->location.file) + ".is_grad_enabled()");
    }
    if (module && term->target == "torch.nn.Hardsigmoid.forward") {
        // An in-place gate mutates the other input of the multiplication.
        if (term->receiver.empty())
            return false;
        guards_.push_back("not " + term->receiver + ".inplace");
    }
    if (module && !ctx_.settings.inference && !ctx_.settings.frozen) {
        const std::string& site = term->receiver;
        if (site.empty())
            return false;
        const auto preserve_hooks = [&](const std::string& receiver) {
            guards_.push_back(
                "not ("
                + receiver
                + "._forward_hooks or "
                + receiver
                + "._forward_pre_hooks or "
                + receiver
                + "._backward_hooks or "
                + receiver
                + "._backward_pre_hooks)"
            );
        };
        preserve_hooks(site);
        if (helper && !helper->parameters.empty()) {
            const std::string& self = helper->parameters.front();
            for (const auto& inner : helper->terms)
                if (inner.op == "call_module" && inner.receiver.starts_with(self + "."))
                    preserve_hooks(site + inner.receiver.substr(self.size()));
        }
    }
    const auto uses = operands(expr, *term);
    if (uses.size() != term->inputs.size())
        return false;
    for (std::size_t i = 0; i < uses.size(); ++i)
        if (!walk(graph_.arg(term, i), uses[i]))
            return false;
    return true;
}

bool
Cut::private_suite() const {
    for (const Id id : matched_) {
        if (id == root_->id)
            continue;
        if (const auto it = graph_.users.find(id); it != graph_.users.end())
            for (Id user : it->second)
                if (!matched_.contains(user))
                    return false;
        if (std::ranges::find(graph_.function.outputs, id) != graph_.function.outputs.end())
            return false;
    }
    if (assignments_.empty())
        return true;
    // Folding a private temporary moves work into the consumer. Its earlier
    // operands can still mutate the inputs even for adjacent statements.
    const auto first = assignments_.front()->location.begin;
    for (Value t = root_; t != graph_.function.terms.data();) {
        --t;
        if (t->location.known() && t->location.end <= first)
            break;
        if (t->effect != Effect::Pure
            && t->effect != Effect::State
            && !matched_.contains(t->id)
            && !leaves_.contains(t)
            && !negative_infinity(graph_, t))
            return false;
    }
    const Node* consumer = statement(ctx_, ctx_.node(root_->location));
    const Node* suite = ctx_.parent(consumer);
    if (!suite)
        return false;
    for (const auto& field : suite->fields) {
        const auto children = field.children();
        const auto it = std::ranges::find(children, consumer);
        if (it != children.end()
            && static_cast<std::size_t>(it - children.begin()) >= assignments_.size()
            && std::equal(
                assignments_.rbegin(),
                assignments_.rend(),
                std::make_reverse_iterator(it)
            ))
            return true;
    }
    return false;
}

std::string
Cut::fallback(const Node* root) const {
    if (assignments_.empty())
        return std::string(ctx_.text(root->location));
    // Keep each shared temporary single-evaluation even in the expression
    // fallback. Inlining x.float() three times in a mixed-precision RMSNorm
    // would otherwise allocate and convert three full activations.
    std::unordered_set<const Node*> bound;
    const auto expand = [&](auto& recurse, const Node* rhs, std::size_t before) -> std::string {
        std::vector<const Node*> uses;
        std::vector<const Node*> stack{rhs};
        while (!stack.empty()) {
            const auto* node = stack.back();
            stack.pop_back();
            if (node->kind == "Name") {
                uses.push_back(node);
            } else {
                for (const auto& field : node->fields)
                    for (const auto* child : field.children())
                        if (child)
                            stack.push_back(child);
            }
        }
        std::ranges::sort(uses, {}, [](const Node* node) { return node->location.begin; });
        std::vector<TextEdit> edits;
        for (const Node* use : uses)
            for (std::size_t i = before; i > 0; --i) {
                const Node* stmt = assignments_[i - 1];
                if (assigned(stmt)->text("id") != use->text("id"))
                    continue;
                std::string binding;
                if (shared_.contains(stmt)) {
                    // A device alternative may place the fallback in a
                    // lambda. A fresh name keeps such locals distinct from
                    // closed-over arguments even if the source rebound one.
                    auto name = ctx_.prefix(root->location.file) + "value_" + std::to_string(i);
                    if (!bound.insert(stmt).second) {
                        edits.push_back({use->location, std::move(name)});
                        break;
                    }
                    binding = name + " := ";
                }
                edits.push_back(
                    {use->location,
                     "(" + binding + recurse(recurse, stmt->child("value"), i - 1) + ")"}
                );
                break;
            }
        return splice(ctx_, rhs->location, std::move(edits));
    };
    return expand(expand, root, assignments_.size());
}

std::string
Cut::call(StandardOp& result) {
    const auto torch = ctx_.torch_alias(root_->location.file);
    const auto& args = result.operands;
    const auto& x = args.front();
    const std::string indent = ctx_.indent(root_->location);
    std::string code = torch + ".nn.functional." + result.op + "(";
    if (result.op != "scaled_dot_product_attention")
        code += x;
    std::string empty_rows;
    if (result.op == "rms_norm" || result.op == "layer_norm") {
        const bool layer = result.op == "layer_norm";
        const std::string weight = args.size() >= 2 ? args[1] : "None";
        result.epsilon_expression =
            pattern_.epsilon ? leaves_.at(pattern_.epsilon) : pattern_.inherited_eps;
        result.epsilon = number(result.epsilon_expression);
        result.fp32_only = pattern_.fp32_only;
        // The helper computes the reduction in float32 and rounds *before*
        // scaling. A mixed-dtype native RMSNorm can instead change output dtype.
        if (!layer)
            guards_.push_back("hasattr(" + torch + ".nn.functional, 'rms_norm')");
        if (!result.epsilon)
            guards_.push_back("isinstance(" + result.epsilon_expression + ", (int, float))");
        if (pattern_.fp32_only)
            guards_.push_back(x + ".dtype == " + torch + ".float32");
        for (std::size_t i = 1; i < args.size(); ++i) {
            if (i == 2 && args[1] == args[2])
                continue;
            if (pattern_.inputs[i]->op != "parameter")
                guards_.push_back("isinstance(" + args[i] + ", " + torch + ".Tensor)");
            guards_.push_back(args[i] + ".dtype == " + x + ".dtype");
            guards_.push_back(args[i] + ".shape == " + x + ".shape[-1:]");
        }
        code += ", " + x + ".shape[-1:], " + weight;
        if (layer && args.size() == 3)
            code += ", " + args[2];
        code += ", eps=" + result.epsilon_expression;
    } else if (result.op == "softmax") {
        code += ", dim=-1";
    } else if (result.op == "scaled_dot_product_attention") {
        std::string mask_arg;
        if (args.size() == 4) {
            if (!ctx_.settings.inference && !ctx_.settings.frozen)
                guards_.push_back("not " + torch + ".is_grad_enabled()");
            // A score bias or exclusion vector broadcasts over all queries.
            // Fused SDPA kernels address both trailing mask dimensions.
            const std::string mask = torch + ".atleast_2d(" + args[3] + ")";
            if (pattern_.invert_mask) {
                mask_arg = "~" + mask;
                empty_rows = args[3];
            } else {
                guards_.push_back("isinstance(" + args[3] + ", " + torch + ".Tensor)");
                guards_.push_back(args[3] + ".dtype == " + x + ".dtype");
                mask_arg = mask;
                empty_rows = torch + ".isneginf(" + args[3] + ")";
            }
        }
        // SDPA's omitted scale is 1/sqrt(d); an unscaled author expression
        // therefore requires an explicit 1.0.
        std::string scale = "1.0";
        if (pattern_.scale) {
            scale = leaves_.at(pattern_.scale);
            if (pattern_.scale->op == "argument" || pattern_.scale->op == "member")
                guards_.push_back("isinstance(" + scale + ", (int, float))");
            if (pattern_.reciprocal) {
                if (!graph_.literal(pattern_.scale))
                    guards_.push_back(scale + " != 0");
                scale = "1.0 / (" + scale + ")";
            }
        }
        const auto close = "\n" + indent + (guards_.empty() ? "" : "    ");
        const auto next = close + "    ";
        const bool multiline = !mask_arg.empty() || pattern_.scale;
        if (multiline)
            code += next;
        code += x + ", " + args[1] + ", " + args[2] + ",";
        if (!mask_arg.empty())
            code += next + "attn_mask=" + mask_arg + ",";
        code += (multiline ? next : " ") + "dropout_p=0.0, scale=" + scale;
        if (multiline)
            code += "," + close;
        // Explicit softmax of a fully excluded row yields NaN; SDPA itself
        // returns zeros. For a zero-length key the original contraction
        // is an empty sum, also zero. Neither case needs a host sync.
        if (!empty_rows.empty())
            code += ").masked_fill("
                    + next
                    + empty_rows
                    + ".all(dim=-1, keepdim=True), "
                    + torch
                    + ".nan if "
                    + args[1]
                    + ".shape[-2] else 0.0"
                    + close;
    }
    code += ")";
    if (guards_.empty())
        return code;
    const std::string newline = "\n" + indent + "    ";
    code = "(" + newline + code + newline + "if (";
    for (std::size_t i = 0; i < guards_.size(); ++i)
        code += newline + (i ? "    and " : "    ") + guards_[i];
    return code + newline + ")" + newline + "else " + result.reference + "\n" + indent + ")";
}

std::optional<StandardOp>
Cut::render() {
    if (!root_->location.known()
        || root_->location.file >= ctx_.files.size()
        || !walk(root_, ctx_.node(root_->location)))
        return {};
    std::ranges::sort(assignments_, {}, [](const Node* node) { return node->location.begin; });
    if (!private_suite())
        return {};
    StandardOp result{pattern_.op, graph_.function.symbol, root_->id, root_->location};
    const auto dtype = semantics::element_name(pattern_.inputs.front()->type.dtype);
    if (!dtype.empty() && dtype != "fp16" && dtype != "bf16" && dtype != "fp32" && dtype != "fp64")
        return {};
    for (const auto* input : pattern_.inputs) {
        if (!leaves_.contains(input))
            return {};
        result.operands.push_back(leaves_.at(input));
        result.inputs.push_back(input->id);
    }
    result.members.assign(matched_.begin(), matched_.end());
    std::ranges::sort(result.members);
    for (const Id id : result.members)
        if (graph_.callee(graph_.find(id)))
            result.absorbed_calls.push_back(id);
    for (const Node* assignment : assignments_)
        result.consumed.push_back(syntax::remove(ctx_, *assignment));
    result.requires_module_dispatch = !guards_.empty();
    result.reference = fallback(ctx_.node(root_->location));
    result.expression = call(result);
    return result;
}

} // namespace

bool
is_last_axis_norm(const Program& program, const Function& function) {
    if (function.outputs.size() != 1
        || function.blocks.size() > 1
        || function.attributes.contains("decorated"))
        return false;
    const auto functions = definitions(program);
    const Graph g(function, functions);
    const Value output = g.find(function.outputs.front());
    const auto norm = normalization(g, output);
    if (!norm || !transparent(function, norm->helper))
        return false;
    const Value input = norm->inputs.front();
    if (norm->epsilon && norm->epsilon->op != "member" && !g.literal(norm->epsilon))
        return false;
    for (std::size_t i = 1; i < norm->inputs.size(); ++i) {
        const Value weight = norm->inputs[i];
        if (weight->op != "parameter")
            return false;
        const auto model =
            std::ranges::find(program.models, function.owner, &semantics::Model::symbol);
        if (model == program.models.end())
            return false;
        const auto member =
            std::ranges::find(model->members, attribute(weight, "name"), &semantics::Member::name);
        if (member == model->members.end()
            || !member->type.shape
            || member->type.shape->size() != 1)
            return false;
    }
    const std::size_t x = function.owner.empty() ? 0 : 1;
    return input
           && input->op == "argument"
           && x < function.parameters.size()
           && attribute(input, "name") == function.parameters[x];
}

std::vector<StandardOp>
recognize_standard(const Context& ctx) {
    std::vector<StandardOp> result;
    if (ctx.policy.numerics == rewrites::Numerics::Exact)
        return result;
    const bool numerical = ctx.policy.numerics == rewrites::Numerics::Numerical;
    auto functions = definitions(ctx.program);
    for (const auto& fn : ctx.linked.program.functions)
        functions[fn.symbol] = &fn;
    for (const Function& fn : ctx.program.functions) {
        if (!ctx.reachable(fn.symbol)
            || fn.symbol.ends_with(".__init__")
            || fn.attributes.contains("kernel"))
            continue;
        const Graph graph(*functions.at(fn.symbol), functions);
        for (const auto& term : graph.function.terms) {
            const Value root = &term;
            std::optional<Pattern> pattern;
            if (term.op == "mul"
                || term.op == "div"
                || term.op == "true_divide"
                || term.op == "add") {
                pattern = activation(graph, root);
                if (!pattern)
                    pattern = normalization(graph, root);
                if (!pattern)
                    if (const Value x = probability_input(graph, root, numerical))
                        pattern = Pattern{"softmax", {x}};
            } else if (ctx.policy.manual_sdpa && (term.op == "matmul" || term.op == "bmm")) {
                pattern = attention(graph, root, numerical);
            }
            // Mask repair changes backward on fully excluded rows. The
            // grad-enabled implementation keeps the original contraction.
            if (pattern
                && ctx.settings.training
                && pattern->op == "scaled_dot_product_attention"
                && pattern->inputs.size() == 4)
                continue;
            if (pattern)
                if (auto match = Cut(ctx, graph, root, *pattern).render())
                    result.push_back(std::move(*match));
        }
    }
    return result;
}

Family
library_family(const Context& ctx, const StandardOp& op, const graph_fusion::Kernel* kernel) {
    Alternative named;
    named.name = "torch." + op.op;
    named.edits.push_back({op.location, op.expression});
    named.edits.insert(named.edits.end(), op.consumed.begin(), op.consumed.end());
    // Include the scale and the two contractions when comparing nested
    // cuts; otherwise a smaller reduction can overshadow its parent.
    named.gain = op.op == "silu"                           ? 1
                 : op.op == "hardsigmoid"                  ? 2
                 : op.op == "rms_norm"                     ? (op.operands.size() == 2 ? 5 : 4)
                 : op.op == "layer_norm"                   ? (5 + op.operands.size())
                 : op.op == "softmax"                      ? 4
                 : op.op == "scaled_dot_product_attention" ? 6
                                                           : 3;
    named.reason = "Expose " + op.op + " to PyTorch and downstream graph fusion";
    named.absorbed_calls = op.absorbed_calls;
    Family family{op.op, op.symbol, op.location, {std::move(named)}, {}, op.members};
    if (!price_standard(ctx, op, kernel, family))
        family.alternatives.clear();
    return family;
}

Families
standard_ops(const Context& ctx) {
    Families result;
    for (const auto& op : recognize_standard(ctx))
        result.push_back(library_family(ctx, op));
    return result;
}

} // namespace proofline::transformation::deploy
