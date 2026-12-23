#include "train_retention.hpp"
#include "proofline/semantics/dimension.hpp"

#include <algorithm>
#include <charconv>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {
namespace {

using namespace semantics;
using deploy::Context;
using python::Node;
using std::string_view;

bool
one_of(string_view value, std::initializer_list<string_view> options) {
    return std::ranges::find(options, value) != options.end();
}

std::string
attr(const Attributes& attrs, string_view key) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::string{} : it->second;
}

std::optional<double>
literal(string_view text) {
    double value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error == std::errc{} && end == text.data() + text.size())
        return value;
    return {};
}

double
number(string_view text) {
    return literal(text).value_or(0.);
}

double
elements(const ValueType& type) {
    if (!type.shape)
        return 0.;
    double result = 1.;
    for (const std::string& extent : *type.shape)
        result *= number(extent);
    return result;
}

double
width(string_view dtype) {
    dtype = element_name(dtype);
    if (one_of(dtype, {"fp64", "int64", "complex64"}))
        return 8;
    if (one_of(dtype, {"fp16", "bf16", "int16", "uint16"}))
        return 2;
    if (one_of(dtype, {"bool", "int8", "uint8"}) || dtype.starts_with("float8"))
        return 1;
    return 4;
}

const Node*
constructor(const Context& ctx, const Member& member) {
    const Node* node = ctx.node(member.location);
    if (node && (node->kind == "Assign" || node->kind == "AnnAssign"))
        node = node->child("value");
    return node && node->kind == "Call" ? node : nullptr;
}

const Node*
argument(const Node& call, std::size_t index, string_view name) {
    const auto args = call.children("args");
    if (index < args.size())
        return args[index];
    for (const Node* kw : call.children("keywords"))
        if (kw->text("arg") == name)
            return kw->child("value");
    return nullptr;
}

std::string
option(
    const Context& ctx,
    const Node& call,
    std::size_t index,
    string_view name,
    const Attributes& bindings
) {
    const Node* value = argument(call, index, name);
    return value ? workload::substitute(ctx.text(value->location), bindings) : std::string{};
}

// Distinguish the capability check used by PyTorch models from a data-dependent
// branch. The non-reentrant checkpoint runtime already provides SDPA.
bool
checks_sdpa(const Context& ctx, const Member& member) {
    const Node* call = constructor(ctx, member);
    if (!call || call->child("func")->dotted() != "hasattr")
        return false;
    const auto args = call->children("args");
    return args.size() == 2
           && args[1]->text("value") == "scaled_dot_product_attention"
           && ctx.index.resolve(call->location.file, *args[0]) == "torch.nn.functional";
}

// Shape assertions and comprehensions can be opaque to tensor lowering.
// Only structural expressions and reads of static tensor metadata are inert.
bool
structural(const Node& node) {
    if (node.kind == "Call" && !one_of(node.child("func")->dotted(), {"enumerate", "range", "len"}))
        return false;
    if (one_of(node.kind, {"NamedExpr", "Yield", "Await", "YieldFrom"}))
        return false;
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child && !structural(*child))
                return false;
    return true;
}

struct Value {
    TensorFacts facts;
    std::optional<std::size_t> storage; // No slot for weights or extra resident reads.
    std::vector<Value> items;
    bool expanded{};
    bool differentiable{};
    std::optional<std::pair<int, int>> permutation;

    const ValueType&
    type() const {
        return facts.type;
    }
};

using Inputs = std::span<const Value>;

struct Storage {
    double bytes;
    std::size_t birth, last_read;
    bool saved;
};

// A single allocation timeline spans nested calls. A tuple, a view and a
// callee returning its input all forward storage identities; autograd may
// save the same allocation through several aliases, but keeps it only once.
class Tape {
public:
    Tape(const Context& context, const ValueType& type)
        : ctx(context) {
        input.facts.type = type;
        input.differentiable = true;
        // A zero-size sentinel keeps the chain input's storage identity
        // through nested calls/views. The inter-block planner owns its bytes.
        input.storage = 0;
        allocations.push_back({});
        block.input_bytes = bytes(type);
    }

    Value input;

    std::optional<Summary>
    finish(const Value& output) {
        if (output.items.empty() && elements(output.type()) <= 0)
            return {};
        block.saves_input = allocations.front().saved;
        block.aliases_input = output.storage == input.storage;
        release(output);
        if (!(block.input_bytes > 0))
            return {};
        std::vector<double> events(step + 2);
        for (const Storage& s : allocations) {
            events[s.birth] += s.bytes;
            if (s.saved)
                block.saved_bytes += s.bytes;
            else
                events[s.last_read + 1] -= s.bytes;
        }
        double live{};
        for (double delta : events) {
            live += delta;
            block.workspace_bytes = std::max(block.workspace_bytes, live);
        }
        return Summary{block, output.type()};
    }

    Value function(
        const Function& fn,
        Inputs args,
        std::span<const Id> members = {},
        const FunctionFacts* local = nullptr
    );
    Value module(const Member& field, const Value& x, const FunctionFacts& frame);
    Value construct(const Node& call, const Value& x, const Attributes& bindings);

    const FunctionFacts&
    facts(string_view symbol) const {
        const auto& functions = ctx.linked.functions;
        const auto it = std::ranges::find(functions, symbol, &FunctionFacts::symbol);
        static const FunctionFacts empty;
        return it == functions.end() ? empty : *it;
    }

private:
    const Context& ctx;
    Block block;
    std::size_t step{};
    std::vector<Storage> allocations;
    std::unordered_set<string_view> active;

    double
    bytes(const ValueType& type) const {
        return elements(type) * width(type.dtype.empty() ? ctx.settings.dtype : type.dtype);
    }

    void
    release(const Value& value) {
        if (value.storage) {
            Storage& slot = allocations[*value.storage];
            block.saves_output |= slot.saved;
            slot.bytes = 0;
        }
        for (const Value& item : value.items)
            release(item);
    }

    void
    read(const Value& value, bool save = false) {
        if (value.storage) {
            Storage& slot = allocations[*value.storage];
            slot.last_read = step;
            slot.saved |= save;
        }
        for (const Value& item : value.items)
            read(item, save);
    }

    Value operation(string_view op, TensorFacts result, Inputs args, bool inplace = false);
    Value encoder(const Node& call, const Value& x, Attributes bindings);
    Value evaluate(const Function& fn, const FunctionFacts& frame, const Term& term, Inputs args);
};

Value
Tape::operation(string_view op, TensorFacts result, Inputs args, bool inplace) {
    const Value& x = args.front();
    const double n = elements(result.type);
    if (!(n > 0))
        return {std::move(result)};
    ++step;
    const double output = bytes(result.type);
    const auto& dims = *result.type.shape;
    const double columns = dims.empty() ? 1. : number(dims.back());
    machine::Cost cost{};
    cost.work = number(simplify_dimension(result.flops));
    cost.bytes = output;
    cost.launches = 1;
    for (const Value& arg : args) {
        read(arg);
        cost.bytes += bytes(arg.type());
        for (const Value& item : arg.items)
            cost.bytes += bytes(item.type());
    }

    // PyTorch derivatives.yaml distinguishes input-dependent backwards
    // (GELU/SiLU), output-dependent ones (ReLU/sigmoid) and masks/statistics.
    bool save_output = one_of(
        op,
        {"ReLU",
         "relu",
         "Sigmoid",
         "sigmoid",
         "Tanh",
         "tanh",
         "Softmax",
         "softmax",
         "log_softmax",
         "exp",
         "rsqrt",
         "sqrt"}
    );
    double auxiliary{};
    if (op.starts_with("Dropout") || op.starts_with("dropout")) {
        auxiliary = n; // native_dropout's byte mask; RNG state is per checkpoint.
        if (op.size() == 9 && op.ends_with('d')) {
            const auto spatial = static_cast<std::size_t>(op[7] - '0');
            if (spatial < dims.size())
                for (std::size_t i = dims.size() - spatial; i < dims.size(); ++i)
                    auxiliary /= number(dims[i]);
        }
    } else if (
        one_of(op, {"LayerNorm", "RMSNorm", "layer_norm", "rms_norm", "GroupNorm", "group_norm"})
    ) {
        read(x, true);
        auxiliary = (one_of(op, {"RMSNorm", "rms_norm"}) ? 4. : 8.) * (n / columns);
        cost.work = 7 * n;
    } else if (op.starts_with("BatchNorm") || op == "batch_norm" || op == "SyncBatchNorm") {
        block.eligible = false; // Replaying the forward updates running statistics twice.
        read(x, true);
        if (dims.size() > 1)
            auxiliary = 8 * number(dims[1]);
    } else if (op == "scaled_dot_product_attention") {
        for (const Value& arg : args)
            read(arg, true);
        save_output = true;
        auxiliary = 4 * (n / columns); // Fused SDPA retains row LSE, not the Q x K matrix.
        if (cost.work <= 0 && args.size() > 1 && args[1].type().shape) {
            const auto& key = *args[1].type().shape;
            if (key.size() >= 2)
                cost.work = 4 * n * number(key[key.size() - 2]); // QKᵀ and PV.
        }
    } else if ((op == "mul" || op == "div") && args.size() == 2) {
        // d(x*c)/dx needs c, not x. Multiplication by a fixed rotary
        // frequency table must not pin the projection behind every view.
        read(x, args[1].differentiable);
        read(args[1], x.differentiable || (op == "div" && args[1].differentiable));
    } else if (one_of(op, {"matmul", "mm", "bmm", "einsum", "addmm", "linear"})) {
        for (const Value& arg : args)
            read(arg, true);
    } else if (op == "Linear" || op.starts_with("Conv")) {
        read(x, true);
        if (op == "Linear" && x.type().shape && !x.type().shape->empty()) {
            const double k = number(x.type().shape->back());
            cost.work = 2 * n * k;
            cost.bytes += k * columns * output / n;
        }
    } else if (
        one_of(
            op,
            {"GELU",
             "gelu",
             "SiLU",
             "silu",
             "LeakyReLU",
             "leaky_relu",
             "Hardswish",
             "Hardsigmoid",
             "ReLU6",
             "pow",
             "square",
             "abs",
             "log",
             "sin",
             "cos",
             "elu"}
        )
    ) {
        read(x, true);
    }
    cost.bytes += auxiliary;
    if (cost.work <= 0)
        cost.work = n;
    // A dense projection replays as GEMM, not a scalar ALU loop. Let the
    // same occupancy and tile model used by graph fusion price it.
    if (ctx.target
        && ctx.target->peak_flops > 0
        && one_of(op, {"Linear", "linear"})
        && x.type().shape
        && !x.type().shape->empty()
        && number(x.type().shape->back()) > 0) {
        cost = machine::gemm(
            *ctx.target,
            static_cast<std::size_t>(n / columns),
            static_cast<std::size_t>(number(x.type().shape->back())),
            static_cast<std::size_t>(columns)
        );
    } else if (ctx.target)
        cost = machine::estimate(*ctx.target, cost);
    // Non-reentrant PyTorch can exit at the final saved-tensor hook,
    // before dispatching mm/addmm. A later output/mask save moves the
    // stop past that kernel; an ordinary residual add has no tensor save.
    // See docs/train-programs.md for the CUDA launch counterfactual.
    if (one_of(op, {"Linear", "linear", "mm", "matmul", "addmm", "bmm"}))
        block.replay_prefix = block.cost;
    else if (!one_of(op, {"add", "sub", "contiguous", "clone"}))
        block.replay_prefix.reset();
    block.cost = machine::sequence(block.cost, cost);
    if (auxiliary > 0)
        allocations.push_back({auxiliary, step, step, true});
    if (inplace) {
        read(x, save_output);
        return x;
    }
    allocations.push_back({output, step, step, save_output});
    Value value{std::move(result), allocations.size() - 1};
    value.differentiable = true;
    // Fused SDPA preserves the query layout. A transpose back to B,T,H,D
    // followed by contiguous() can therefore reuse its saved output.
    if (op == "scaled_dot_product_attention")
        value.permutation = x.permutation;
    return value;
}

// PyTorch's built-in TransformerEncoderLayer has no project-local body.
// Expand its training path on the same tape as source-defined blocks.
// The emitted source still calls the original layer and its parameters.
Value
Tape::encoder(const Node& call, const Value& x, Attributes bindings) {
    if (!x.type().shape || !elements(x.type()))
        return {};
    const Shape& dims = *x.type().shape;
    if (dims.size() != 2 && dims.size() != 3)
        return {};
    const auto get = [&](std::size_t index, string_view key) {
        return option(ctx, call, index, key, bindings);
    };
    // d_model is also the feature dimension of the incoming activation.
    // Reuse it for dim_feedforward=4*width even when width was implicit.
    const std::string input_width = get(0, "d_model");
    if (!input_width.empty() && !number(input_width))
        bindings.try_emplace(input_width, dims.back());
    const std::string heads = get(1, "nhead");
    const auto count = static_cast<std::size_t>(number(heads));
    const auto features = static_cast<std::size_t>(number(dims.back()));
    std::string hidden = get(2, "dim_feedforward");
    if (hidden.empty())
        hidden = "2048";
    if (!count || features % count || number(hidden) <= 0.)
        return {};
    const Node* activation = argument(call, 4, "activation");
    const std::string symbol = activation ? ctx.index.resolve(call.location.file, *activation) : "";
    const std::string spelling = get(4, "activation");
    const bool gelu =
        symbol == "torch.nn.functional.gelu" || one_of(spelling, {"'gelu'", "\"gelu\""});
    if (!gelu
        && symbol != "torch.nn.functional.relu"
        && !one_of(spelling, {"", "'relu'", "\"relu\""}))
        return {}; // Arbitrary activation callables carry their own effects.
    const bool batch_first = dims.size() == 3 && get(6, "batch_first") == "True";
    const bool pre = get(7, "norm_first") == "True";
    const bool dropout = literal(get(3, "dropout")) != 0.;

    const auto unary = [&](string_view op, const Value& arg) {
        return operation(op, TensorFacts{.type = arg.type()}, {&arg, 1});
    };
    const auto linear = [&](const Value& arg, const std::string& width) {
        ValueType out = arg.type();
        out.shape->back() = width;
        return operation("Linear", TensorFacts{.type = std::move(out)}, {&arg, 1});
    };
    const auto drop = [&](const Value& arg) { return dropout ? unary("Dropout", arg) : arg; };
    const auto residual = [&](const Value& input, const Value& delta) {
        const Value pair[] = {input, drop(delta)};
        Value sum = operation("add", TensorFacts{.type = input.type()}, pair);
        return pre ? sum : unary("LayerNorm", sum);
    };

    Value src = pre ? unary("LayerNorm", x) : x;
    // Batch-first MHA transposes to sequence-major before its packed linear.
    if (batch_first && dims[0] != "1" && dims[1] != "1")
        src = unary("contiguous", src);
    Value packed = unary("contiguous", linear(src, std::to_string(3 * features)));
    packed.facts.type.shape = Shape{
        dims.size() == 2 ? "1" : dims[batch_first ? 0 : 1],
        heads,
        dims[batch_first ? 1 : 0],
        std::to_string(features / count)
    };
    // The three head views refer to one packed backing allocation.
    const Value qkv[] = {packed, packed, packed};
    Value attended = operation("scaled_dot_product_attention", packed.facts, qkv);
    attended.facts.type = x.type();
    const Value state = residual(x, linear(attended, dims.back()));
    const Value feed = pre ? unary("LayerNorm", state) : state;
    const Value expanded = unary(gelu ? "GELU" : "ReLU", linear(feed, hidden));
    return residual(state, linear(drop(expanded), dims.back()));
}

Value
Tape::construct(const Node& call, const Value& x, const Attributes& bindings) {
    if (call.kind != "Call")
        return {};
    Member member{};
    member.target = ctx.index.resolve(call.location.file, *call.child("func"));
    member.location = call.location;
    if (member.target == "torch.nn.Sequential") {
        Value result = x;
        for (const Node* arg : call.children("args")) {
            result = construct(*arg, result, bindings);
            if (!result.type().shape)
                break;
        }
        return result;
    }
    const auto configure = [&](std::initializer_list<string_view> names) {
        std::size_t index{};
        for (string_view key : names) {
            auto value = option(ctx, call, index++, key, bindings);
            if (!value.empty())
                member.attributes.emplace(key, std::move(value));
        }
    };
    if (member.target == "torch.nn.Linear")
        configure({"in_features", "out_features"});
    else if (member.target.starts_with("torch.nn.Conv"))
        configure(
            {"in_channels",
             "out_channels",
             "kernel_size",
             "stride",
             "padding",
             "dilation",
             "groups"}
        );
    else if (member.target == "torch.nn.Embedding")
        configure({"num_embeddings", "embedding_dim"});
    return module(member, x, FunctionFacts{.bindings = bindings});
}

Value
Tape::module(const Member& field, const Value& x, const FunctionFacts& frame) {
    const Node* call = constructor(ctx, field);
    if (const Function* fn = ctx.function(field.target + ".forward")) {
        // A custom layer nested inside a Sequential constructor has no
        // explicit forward call edge. Bind its declared constructor arguments
        // here, while keeping a single function body for the entire project.
        if (call && facts(fn->symbol).symbol.empty()) {
            FunctionFacts local{.bindings = frame.bindings};
            if (const Function* init = ctx.function(field.target + ".__init__"))
                for (std::size_t i = 1; i < init->parameters.size(); ++i) {
                    const auto& key = init->parameters[i];
                    auto actual = option(ctx, *call, i - 1, key, frame.bindings);
                    if (!actual.empty())
                        local.bindings[key] = std::move(actual);
                }
            return function(*fn, {&x, 1}, {}, &local);
        }
        return function(*fn, {&x, 1});
    }
    if (!field.target.starts_with("torch.nn."))
        return {};
    const string_view name = string_view(field.target).substr(9);
    if (name == "Sequential")
        return call ? construct(*call, x, frame.bindings) : Value{};
    if (name == "TransformerEncoderLayer" && call)
        return encoder(*call, x, frame.bindings);
    if (name == "Identity")
        return x;
    bool mutates = false;
    if (call) {
        if (name.starts_with("Dropout")) {
            const std::string p = option(ctx, *call, 0, "p", frame.bindings);
            if (literal(p) == 0.)
                return x;
        }
        const std::size_t index = (name.starts_with("Dropout") || name == "LeakyReLU") ? 1 : 0;
        if (name.starts_with("Dropout")
            || one_of(name, {"ReLU", "ReLU6", "SiLU", "LeakyReLU", "Hardswish", "Hardsigmoid"})) {
            const auto inplace = option(ctx, *call, index, "inplace", frame.bindings);
            if (!inplace.empty() && inplace != "False") {
                block.eligible = false;
                mutates = inplace == "True";
            }
        }
    }
    const Member bound = workload::instantiate(field, frame.bindings, frame.members);
    TensorFacts result = infer_tensor(Term{.op = "call_module"}, {&x.facts, 1}, &bound);
    if (name.starts_with("Dropout") || name == "SyncBatchNorm")
        result.type = x.type();
    if (name == "Embedding" && result.type.dtype.empty())
        result.type.dtype = ctx.settings.dtype;
    return operation(name, std::move(result), {&x, 1}, mutates);
}

Value
Tape::evaluate(const Function& fn, const FunctionFacts& frame, const Term& t, Inputs args) {
    const std::string& op = t.op;
    const auto linked = frame.facts.find(t.id);
    const TensorFacts fallback =
        linked == frame.facts.end() ? TensorFacts{.type = t.type} : linked->second;
    if (t.effect == Effect::Write || !t.writes.empty())
        block.eligible = false;
    if (one_of(op, {"member", "parameter", "buffer"})) {
        const auto key = attr(t.attributes, "name");
        if (key == "training")
            return {TensorFacts{.scalar = "True"}};
        if (const Member* field = ctx.member(fn.owner, key); field && checks_sdpa(ctx, *field))
            return {TensorFacts{.scalar = "True"}};
        return {.facts = fallback, .differentiable = op == "parameter"};
    }
    if (op == "opaque") {
        const Node* node = ctx.node(t.location);
        if (!node
            || !one_of(node->kind, {"Assert", "ListComp", "Tuple", "GeneratorExp"})
            || !structural(*node))
            block.eligible = false;
        return {fallback};
    }
    if (op == "call_module" || op == "call_method" || op == "call") {
        if (op == "call_module" && args.size() == 1) {
            if (const Member* member = ctx.member(fn.owner, attr(t.attributes, "member"))) {
                Value result = module(*member, args.front(), frame);
                if (result.type().shape || !result.items.empty())
                    return result;
            }
        } else if (const Function* callee = ctx.function(t.target))
            return function(*callee, args);
        block.eligible = false;
        return {fallback};
    }
    if (op == "branch" || op == "unbound")
        return {};
    if (t.effect != Effect::Pure
        && !(
            t.effect == Effect::Random
            && (op.starts_with("dropout") || op == "scaled_dot_product_attention")
        ))
        block.eligible = false;
    if (op == "phi" && args.size() == 3) {
        const auto& choice = args.front().facts.scalar;
        if (choice == "True")
            return args[1];
        if (choice == "False")
            return args[2];
        block.eligible = false;
        return args[1].type().shape ? args[1] : args[2];
    }
    std::vector<TensorFacts> operands;
    for (const Value& arg : args)
        operands.push_back(arg.facts);
    TensorFacts result = infer_tensor(t, operands);
    if (!elements(result.type) && elements(fallback.type))
        result = fallback;
    if (!result.scalar && fallback.scalar)
        result.scalar = fallback.scalar;
    if (!result.dimensions && fallback.dimensions)
        result.dimensions = fallback.dimensions;
    if (op == "tuple" || op == "list")
        return {std::move(result), {}, {args.begin(), args.end()}};
    if (args.empty())
        return {std::move(result)};
    const Value& x = args.front();
    if (op.starts_with("dropout")) {
        if (const Node* call = ctx.node(t.location, "Call")) {
            const auto p = option(ctx, *call, 1, "p", frame.bindings);
            if (literal(p) == 0. || option(ctx, *call, 2, "training", frame.bindings) == "False")
                return x;
        }
        result.type = x.type();
    }
    if (t.effect == Effect::Write && t.alias == t.inputs.front()) {
        string_view name = op;
        if (name.ends_with('_'))
            name.remove_suffix(1);
        result.type = x.type();
        return operation(name, std::move(result), args, true);
    }
    if (op == "eq" && args.size() == 2 && x.facts.scalar && args[1].facts.scalar)
        result.scalar = x.facts.scalar == args[1].facts.scalar ? "True" : "False";
    if (op == "getitem" && !x.items.empty() && args.size() == 2 && args[1].facts.scalar) {
        const auto i = static_cast<std::ptrdiff_t>(number(*args[1].facts.scalar));
        const auto offset = i < 0 ? i + static_cast<std::ptrdiff_t>(x.items.size()) : i;
        if (offset >= 0 && static_cast<std::size_t>(offset) < x.items.size())
            return x.items[offset];
    }
    if ((op == "stack" || op == "cat") && !x.items.empty() && x.items.front().type().shape) {
        result.type = x.items.front().type();
        auto& dims = *result.type.shape;
        const int axis = args.size() > 1 && args[1].facts.scalar
                             ? static_cast<int>(number(*args[1].facts.scalar))
                             : 0;
        const int size = static_cast<int>(dims.size()) + (op == "stack");
        const int position = axis < 0 ? size + axis : axis;
        if (position < 0 || position >= size)
            return {};
        if (op == "stack")
            dims.insert(dims.begin() + position, std::to_string(x.items.size()));
        else {
            double length{};
            for (const Value& item : x.items) {
                if (!item.type().shape || item.type().shape->size() != dims.size())
                    return {};
                length += number((*item.type().shape)[position]);
            }
            dims[position] = std::to_string(static_cast<std::size_t>(length));
        }
    }
    // A broadcast-only operand can be a read-only runtime buffer with no
    // declared shape (e.g. rotary frequencies). The other tensor carries the
    // iteration domain; its view still points at its original allocation.
    if (!result.type.shape && one_of(op, {"mul", "add", "sub", "div"}) && args.size() == 2)
        result.type = x.type().shape ? x.type() : args[1].type();
    if (op == "scaled_dot_product_attention" && !result.type.shape)
        result.type = x.type();
    if (t.alias) {
        const bool conversion =
            one_of(op, {"float", "half", "double", "type_as", "to", "bfloat16"});
        const auto dtype = [&](const ValueType& type) {
            return element_name(type.dtype.empty() ? ctx.settings.dtype : type.dtype);
        };
        const bool copy =
            (op == "contiguous" && (x.permutation || x.expanded || x.type().layout == "strided"))
            || (op == "reshape" && x.expanded)
            || (conversion && dtype(x.type()) != dtype(result.type));
        if (!copy) {
            Value view{
                std::move(result),
                x.storage,
                {},
                x.expanded || op == "expand",
                x.differentiable,
                x.permutation
            };
            if (op == "transpose"
                && args.size() == 3
                && args[1].facts.scalar
                && args[2].facts.scalar) {
                const int i = static_cast<int>(number(*args[1].facts.scalar));
                const int j = static_cast<int>(number(*args[2].facts.scalar));
                const std::pair<int, int> permutation = std::minmax(i, j);
                if (view.permutation == permutation) {
                    view.permutation.reset();
                    view.facts.type.layout = "contiguous";
                } else {
                    view.permutation = permutation;
                }
            }
            return view;
        }
    }
    if (!result.type.shape)
        return {std::move(result)};
    return operation(op, std::move(result), args);
}

Value
Tape::function(
    const Function& fn,
    Inputs args,
    std::span<const Id> members,
    const FunctionFacts* local
) {
    if (!active.insert(fn.symbol).second) {
        block.eligible = false;
        return {};
    }
    const FunctionFacts& frame = local ? *local : facts(fn.symbol);
    const std::unordered_set<Id> selected(members.begin(), members.end());
    std::unordered_map<Id, Value> values;
    std::size_t position{};
    Value result;
    bool bound_input = false;
    for (const Term& t : fn.terms) {
        if (!members.empty() && !selected.contains(t.id))
            continue;
        if (t.block && members.empty()) {
            const auto scope = std::ranges::find(fn.blocks, t.block, &semantics::Block::id);
            if (scope != fn.blocks.end() && scope->condition) {
                const auto& condition = values[*scope->condition].facts.scalar;
                if ((scope->kind == "else" && condition == "True")
                    || (scope->kind == "then" && condition == "False"))
                    continue;
                if (!condition || (*condition != "True" && *condition != "False"))
                    block.eligible = false;
            }
        }
        if (t.op == "argument") {
            if (!fn.owner.empty()
                && !fn.parameters.empty()
                && attr(t.attributes, "name") == fn.parameters.front()) {
                values[t.id] = {};
                continue;
            }
            if (position < args.size())
                values[t.id] = args[position++];
            else if (frame.facts.contains(t.id))
                values[t.id].facts = frame.facts.at(t.id);
            continue;
        }
        std::vector<Value> operands;
        for (Id id : t.inputs) {
            auto [it, inserted] = values.try_emplace(id);
            if (inserted && !members.empty()) {
                if (frame.facts.contains(id))
                    it->second.facts = frame.facts.at(id);
                const auto external = std::ranges::find(fn.terms, id, &Term::id);
                if (external != fn.terms.end()
                    && !one_of(external->op, {"member", "parameter", "buffer", "constant"})
                    && !bound_input
                    && !args.empty()
                    && (it->second.type().shape
                        || external->op == "loop_arg"
                        || (external->op == "argument"
                            && (fn.owner.empty()
                                || fn.parameters.empty()
                                || attr(external->attributes, "name") != fn.parameters.front())))) {
                    it->second = args.front();
                    bound_input = true;
                }
            }
            operands.push_back(it->second);
        }
        if (t.op == "return") {
            if (!operands.empty())
                result = operands.front();
            break;
        }
        Value& value = values[t.id];
        value = evaluate(fn, frame, t, operands);
        if (value.type().shape || !value.items.empty())
            result = value;
    }
    active.erase(fn.symbol);
    return result;
}

} // namespace

std::optional<Summary>
summarize(const Context& ctx, const Function& fn, const ValueType& input) {
    return summarize(ctx, fn, {}, input);
}

std::optional<Summary>
summarize(
    const Context& ctx,
    const Function& fn,
    std::span<const Id> members,
    const ValueType& input
) {
    Tape tape(ctx, input);
    const Function* original = ctx.function(fn.symbol);
    return tape.finish(tape.function(original ? *original : fn, {&tape.input, 1}, members));
}

std::optional<Summary>
summarize(const Context& ctx, const Member& member, const ValueType& input) {
    Tape tape(ctx, input);
    for (const Model& model : ctx.program.models)
        for (const Member& field : model.members)
            if (&field == &member
                || (field.name == member.name && field.location == member.location))
                return tape.finish(
                    tape.module(member, tape.input, tape.facts(model.symbol + ".forward"))
                );
    return tape.finish(tape.module(member, tape.input, {}));
}

std::optional<Summary>
summarize(
    const Context& ctx,
    const Node& call,
    const ValueType& input,
    const Attributes& bindings
) {
    Tape tape(ctx, input);
    return tape.finish(tape.construct(call, tape.input, bindings));
}

} // namespace proofline::transformation::train_memory
