#include "cuda_capture.hpp"
#include "decode_cost.hpp"
#include "decode_graph.hpp"
#include "decode_loop.hpp"
#include "decode_prefix.hpp"
#include "decode_runtime.hpp"
#include "demand_rows.hpp"
#include "source_syntax.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {

using semantics::Function;
using semantics::Term;
using tail::attribute;
using tail::get;
using tail::integer;

const Function*
linked(const Context& ctx, std::string_view name) {
    const auto& functions = ctx.linked.program.functions;
    const auto it = std::ranges::find(functions, name, &Function::symbol);
    return it == functions.end() ? nullptr : &*it;
}

std::string
binding(const Context& ctx, const Function& fn) {
    return ctx.prefix(fn.location.file) + "kv";
}

// Extend the final original argument rather than inserting at ')'. The
// terminal row-demand pass can independently add a keyword at that delimiter.
bool
parameter(const Context& ctx, const Node* node, const std::string& field, Alternative& plan) {
    if (!node)
        return false;
    const bool formal = node->kind == "FunctionDef";
    const Node* args = formal ? node->child("args") : node;
    if (!args || args->child("vararg") || args->child("kwarg"))
        return false;
    const Node* last = nullptr;
    for (const auto key : {"args", "defaults", "keywords", "kwonlyargs", "kw_defaults"})
        for (const Node* arg : args->children(key))
            if (arg && (!last || arg->location.end > last->location.end))
                last = arg;
    if (!last || !last->location.known() || last->kind == "Starred")
        return false;
    const auto& source = ctx.files[last->location.file].text;
    const auto token = source.find_first_not_of(" \t\r\n", last->location.end);
    if (token == source.npos || (source[token] != ',' && source[token] != ')'))
        return false;
    plan.edits.push_back({last->location, std::string(ctx.text(last->location)) + ", " + field});
    return true;
}

bool
connect(
    const Context& ctx,
    const Function& owner,
    const Term& call,
    const Function& child,
    Alternative& plan
) {
    const std::string variable = binding(ctx, child);
    return parameter(ctx, ctx.node(child.location, "FunctionDef"), variable + "=None", plan)
           && parameter(
               ctx,
               ctx.node(call.location, "Call"),
               variable + "=" + binding(ctx, owner),
               plan
           );
}

// A rotary table lives in absolute token coordinates. Indexing [:1] at
// each decode step would silently rotate every new key at position zero.
bool
positions(const Context& ctx, const Function& root, const Term& call, Alternative& plan) {
    const auto state = binding(ctx, root);
    for (const Id id : std::span(call.inputs).subspan(1)) {
        const auto* read = get(root, id);
        if (!read || read->op != "getitem" || read->inputs.size() != 2)
            return false;
        const Term* table = get(root, read->inputs.front());
        const Node* sub = ctx.node(read->location, "Subscript");
        const Node* slice = sub ? sub->child("slice") : nullptr;
        if (!table
            || table->op != "member"
            || !slice
            || slice->kind != "Slice"
            || slice->child("lower")
            || slice->child("step")
            || !slice->child("upper"))
            return false;
        const std::string expression = syntax::expression(ctx, sub->child("value"));
        const std::string length = syntax::expression(ctx, slice->child("upper"));
        const std::string replacement = "("
                                        + std::string(ctx.text(sub->location))
                                        + " if "
                                        + state
                                        + " is None else "
                                        + state
                                        + ".offset("
                                        + expression
                                        + ", "
                                        + length
                                        + "))";
        plan.edits.push_back({read->location, replacement});
    }
    return true;
}

struct Lane {
    const Term* raw;
    const Node* statement;
    std::string name;
    const Function* replication;
};

// Identify the [B,T,G,D] producer before the head expansion and transpose.
// G can be one (MQA), the full head count (MHA), or an intermediate group.
std::optional<Lane>
lane(const Context& ctx, const Function& fn, const Term& transposed) {
    if (transposed.op != "transpose" || transposed.inputs.size() != 3)
        return {};
    auto axis = [&](Id id) {
        const auto n = integer(ctx.node(get(fn, id)->location));
        return n ? (*n < 0 ? 4 + *n : *n) : -1;
    };
    const int first = axis(transposed.inputs[1]), second = axis(transposed.inputs[2]);
    if (std::min(first, second) != 1 || std::max(first, second) != 2)
        return {};
    const Term* use = &transposed;
    const Term* producer = get(fn, use->inputs.front());
    const Function* replication = nullptr;
    if (producer->op == "call") {
        const Function* helper = ctx.function(producer->target);
        if (!helper || helper->outputs.empty() || producer->inputs.empty())
            return {};
        const auto* out = get(*helper, helper->outputs.back());
        if (!out
            || (out->op != "reshape" && out->op != "view")
            || out->inputs.empty()
            || get(*helper, out->inputs.front())->op != "expand")
            return {};
        replication = helper;
        use = producer;
        producer = get(fn, use->inputs.front());
    }
    const Node* call = ctx.node(use->location, "Call");
    const Node* assignment = call ? ctx.parent(call) : nullptr;
    const auto args = syntax::operands(call, *use);
    if (!syntax::assigned(assignment)
        || args.empty()
        || args.front()->kind != "Name"
        || !producer
        || use->block != 0)
        return {};
    return Lane{producer, assignment, args.front()->dotted(), replication};
}

// The grouped decode kernel assumes neighboring query heads share one
// compact head. Expanding [B,T,G,1,D] then flattening G,repeat establishes
// that order. A singleton inserted *before* G would instead tile the heads.
bool
adjacent_groups(const Context& ctx, const Function& helper) {
    const Term& result = *get(helper, helper.outputs.back());
    const Term& expand = *get(helper, result.inputs.front());
    if (expand.inputs.empty())
        return false;
    const Term& source = *get(helper, expand.inputs.front());
    const Node* node = ctx.node(source.location);
    if (source.op == "unsqueeze" && source.inputs.size() == 2) {
        const auto axis = integer(ctx.node(get(helper, source.inputs[1])->location));
        return axis == 3 || axis == -2;
    }
    if (!node || node->kind != "Subscript")
        return false;
    const auto axes = node->child("slice")->children("elts");
    if (axes.size() != 5 || axes[3]->text("value_type") != "NoneType")
        return false;
    for (const Node* axis : axes)
        if (axis != axes[3]
            && (axis->kind != "Slice"
                || axis->child("lower")
                || axis->child("upper")
                || axis->child("step")))
            return false;
    return true;
}

bool
grouped(const Context& ctx, const Function& fn, const Term& sdpa, Alternative& plan) {
    const auto* key = tail::option(fn, sdpa, 1, "key");
    const auto* value = tail::option(fn, sdpa, 2, "value");
    const auto k = lane(ctx, fn, *key), v = lane(ctx, fn, *value);
    if (!k
        || !v
        || !k->replication
        || k->replication != v->replication
        || !adjacent_groups(ctx, *k->replication)
        || tail::option(fn, sdpa, 6, "scale"))
        return false;
    const auto* call = ctx.node(sdpa.location, "Call");
    if (!call)
        return false;
    const auto args = call->children("args");
    if (args.size() < 3
        || args[0]->kind != "Name"
        || args[1]->kind != "Name"
        || args[2]->kind != "Name")
        return false;
    const std::string kv = binding(ctx, fn);
    const std::string active = kv + " is not None and " + kv + ".fast";
    for (const auto* input : {&*k, &*v}) {
        const auto span = input->statement->child("value")->location;
        plan.edits.push_back(
            {span,
             "(" + input->name + " if " + active + " else " + std::string(ctx.text(span)) + ")"}
        );
    }
    // Keep both boundaries outside the original SDPA expression. Other
    // alternatives can still modify its causal flag or narrow its queries.
    const auto where = sdpa.location;
    const std::string values =
        args[0]->dotted() + ", " + args[1]->dotted() + ", " + args[2]->dotted();
    plan.edits.push_back(
        {{where.file, where.begin, where.begin},
         "(" + kv + ".attend(" + values + ") if " + active + " else "}
    );
    plan.edits.push_back({{where.file, where.end, where.end}, ")"});
    return true;
}

bool
constant(const Term* term, std::string_view value) {
    return term && term->op == "constant" && attribute(*term, "value") == value;
}

bool
inference_dropout(const Function& fn, const Term* probability) {
    if (!probability)
        return true;
    if (probability->op == "phi" && probability->inputs.size() == 3) {
        const auto* test = get(fn, probability->inputs.front());
        if (test->op != "member" || attribute(*test, "name") != "training")
            return false;
        probability = get(fn, probability->inputs.back());
    }
    return constant(probability, "0.0") || constant(probability, "0");
}

// A constant term can be bound once and shared by unrelated calls. Edit
// the use at this SDPA site, never the assignment that supplied the value.
const Node*
argument(const Node& call, std::size_t position, std::string_view name) {
    const auto args = call.children("args");
    if (position < args.size())
        return args[position];
    for (const Node* keyword : call.children("keywords"))
        if (keyword->text("arg") == name)
            return keyword->child("value");
    return nullptr;
}

struct Boundary {
    const Term *sdpa, *key, *value;
    std::string predicate;
};

std::optional<Boundary>
attention(const Context& ctx, const Function& fn, Alternative& plan) {
    const Term* sdpa = nullptr;
    for (const Term& term : fn.terms)
        if (term.op == "scaled_dot_product_attention") {
            if (sdpa)
                return {};
            sdpa = &term;
        }
    if (!sdpa || sdpa->inputs.size() < 3)
        return {};
    const Node* call = ctx.node(sdpa->location, "Call");
    if (!call)
        return {};
    const Node* causal = argument(*call, 5, "is_causal");
    const Node* mask = argument(*call, 3, "attn_mask");
    if (!causal
        || !constant(tail::option(fn, *sdpa, 5, "is_causal"), "True")
        || (mask && !constant(tail::option(fn, *sdpa, 3, "attn_mask"), "None"))
        || !inference_dropout(fn, tail::option(fn, *sdpa, 4, "dropout_p")))
        return {};
    std::string predicate;
    if (sdpa->block) {
        const auto& arm = fn.blocks.at(sdpa->block);
        if (arm.kind != "then" || arm.parent || !arm.condition)
            return {};
        const auto* test = get(fn, *arm.condition);
        if (test->op != "member")
            return {};
        predicate = attribute(*test, "name");
    }
    const auto* q = tail::option(fn, *sdpa, 0, "query");
    const auto* k = tail::option(fn, *sdpa, 1, "key");
    const auto* v = tail::option(fn, *sdpa, 2, "value");
    if (!q || !k || !v)
        return {};
    const auto query = lane(ctx, fn, *q), key = lane(ctx, fn, *k), value = lane(ctx, fn, *v);
    if (!query
        || !key
        || !value
        || query->replication
        || key->replication != value->replication
        || key->name == value->name
        || !decoding::attention_local(ctx, fn, *sdpa, *query->raw, *key->raw, *value->raw))
        return {};
    const auto& insert = key->statement->location.begin < value->statement->location.begin
                             ? *key->statement
                             : *value->statement;
    if (key->raw->location.end > insert.location.begin
        || value->raw->location.end > insert.location.begin)
        return {};
    const std::string state = binding(ctx, fn);
    const std::string names = key->name + ", " + value->name;
    const std::string indent = ctx.indent(insert.location);
    const SourceSpan at{insert.location.file, insert.location.begin, insert.location.begin};
    plan.edits.push_back(
        {at,
         "if "
             + state
             + " is not None:\n"
             + indent
             + "    "
             + names
             + " = "
             + state
             + ".append("
             + names
             + ")\n"
             + indent}
    );
    // A one-row prefix query may attend to every populated key. The
    // request supplies a mask only for a fixed-size graph replay.
    std::string replace = "(" + state + " is None or " + state + ".causal)";
    const std::string selected = "(None if " + state + " is None else " + state + ".mask)";
    if (mask)
        plan.edits.push_back({mask->location, selected});
    else {
        causal = ctx.parent(causal);
        if (!causal || causal->kind != "keyword")
            return {};
        replace = "is_causal=" + replace + ", attn_mask=" + selected;
    }
    plan.edits.push_back({causal->location, std::move(replace)});
    return Boundary{sdpa, key->raw, value->raw, std::move(predicate)};
}

// The graph must not allocate a CPU index while recording the last-token
// projection. Use the same view as row demand so their edits coalesce.
void
last_token(const Context& ctx, const Function& fn, Alternative& plan) {
    const tail::Uses uses(fn);
    for (const Term& term : fn.terms) {
        if (term.op != "getitem" || term.inputs.size() != 2)
            continue;
        const auto users = uses.users(term.id);
        if (users.size() != 1
            || (users.front()->target != "torch.nn.Linear.forward"
                && users.front()->op != "linear"
                && users.front()->op != "matmul"))
            continue;
        const auto* sub = ctx.node(term.location, "Subscript");
        if (!sub)
            continue;
        const auto axes = sub->child("slice")->children("elts");
        if (axes.size() != 3
            || axes[1]->kind != "List"
            || axes[1]->children("elts").size() != 1
            || integer(axes[1]->child("elts")) != -1)
            continue;
        const auto full = [](const Node& n) {
            return n.kind == "Slice" && !n.child("lower") && !n.child("upper") && !n.child("step");
        };
        if (!full(*axes[0]) || !full(*axes[2]))
            continue;
        const SourceSpan suffix{
            term.location.file,
            sub->child("value")->location.end,
            term.location.end
        };
        plan.edits.push_back({suffix, ".select(1, -1).unsqueeze(1)"});
    }
}

void
emit(
    const Context& ctx,
    const Function& fn,
    const decoding::Generation& loop,
    const std::string& condition,
    bool graph,
    Alternative& plan
) {
    const auto file = fn.location.file;
    const std::string prefix = ctx.prefix(file);
    const std::string state = prefix + "request";
    const auto callee = loop.call->child("func")->dotted();
    const auto receiver = callee.substr(0, callee.find('.'));
    const auto window = loop.window.empty() ? "None" : loop.window;
    const std::string indent = ctx.indent(loop.loop->location);
    std::string creation = state
                           + " = "
                           + prefix
                           + (graph ? "GraphDecode(" : "Decode(")
                           + receiver
                           + ", "
                           + loop.sequence
                           + ", "
                           + loop.steps
                           + ", "
                           + window
                           + ")\n"
                           + indent;
    if (!condition.empty())
        creation += state + ".active = " + state + ".active and " + condition + "\n" + indent;
    SourceSpan at = loop.loop->location;
    at.end = at.begin;
    plan.edits.push_back({at, std::move(creation)});
    plan.edits.push_back(
        {loop.call->location,
         state + ".step(" + callee + ", " + syntax::expression(ctx, loop.tokens) + ")"}
    );
    std::string code = decoding::runtime(prefix);
    if (graph) {
        plan.helpers.push_back(detail::capture_helper(ctx, file));
        code += "\n" + decoding::graph_runtime(prefix, ctx.settings.dtype);
        last_token(ctx, fn, plan);
    }
    plan.helpers.push_back({file, prefix + "decode", std::move(code)});
}

std::optional<Family>
offer(
    const Context& ctx,
    const Function& fn,
    const Term& layer,
    const Function& block,
    const Term& invoke,
    const Function& mixer,
    const decoding::Generation& loop
) {
    Alternative compact{"compact_kv"};
    if (!parameter(ctx, ctx.node(fn.location, "FunctionDef"), binding(ctx, fn) + "=None", compact)
        || !positions(ctx, fn, layer, compact)
        || !connect(ctx, fn, layer, block, compact)
        || !connect(ctx, block, invoke, mixer, compact))
        return {};
    const auto cut = attention(ctx, mixer, compact);
    if (!cut || !decoding::prefix_local(ctx, fn, layer, block, invoke, loop.selects_last))
        return {};
    std::string condition;
    if (!cut->predicate.empty()) {
        const auto field = attribute(invoke, "member");
        const auto list = attribute(layer, "member");
        if (field.empty() || !list.ends_with("[*]"))
            return {};
        const auto callee = loop.call->child("func")->dotted();
        const auto receiver = callee.substr(0, callee.find('.'));
        const std::string item = ctx.prefix(fn.location.file) + "layer";
        condition = "all("
                    + item
                    + "."
                    + std::string(field)
                    + "."
                    + cut->predicate
                    + " for "
                    + item
                    + " in "
                    + receiver
                    + "."
                    + std::string(list.substr(0, list.size() - 3))
                    + ")";
    }
    Family result{"decode_cache", fn.symbol, loop.call->location, {}, {}, {layer.id}};
    Alternative graph = compact;
    const bool native_groups = ctx.policy.numerics == rewrites::Numerics::Numerical
                               && grouped(ctx, mixer, *cut->sdpa, graph);
    const auto costs = decoding::price(
        ctx,
        mixer,
        *cut->sdpa,
        cut->key->id,
        cut->value->id,
        loop.window,
        native_groups
    );
    compact.reason = "Prefill once; retain compact rotated K/V per layer for append-only decoding";
    compact.retention = Retention::Request;
    if (costs) {
        result.original = costs->original;
        compact.cost = costs->cached;
    }
    emit(ctx, fn, loop, condition, false, compact);
    result.alternatives.push_back(std::move(compact));
    const auto& settings = ctx.settings;
    // A portable auto export can select CUDA at the request boundary. Keep
    // the compact implementation for CPU, short requests and external capture.
    if (settings.allows_cuda_graphs()
        && (!settings.decode_steps || *settings.decode_steps > decoding::graph_min_growth)
        && (!costs || costs->graph)) {
        graph.name = "graph_kv";
        graph.reason =
            "Request-local CUDA graph with fixed K/V slots, device cursor and causal mask";
        // The graph path covers both prefix reuse and the repeated host
        // traversal. This ordinal is used only without comparable prices.
        graph.gain = 2.;
        graph.retention = Retention::Request;
        if (costs && costs->graph) {
            graph.cost = costs->graph;
            // Device-only quotes omit the very work replay removes. Keep the
            // footprints and device costs, but compare complete requests only
            // with host and capture prices or paired observations.
            result.time_unknown = graph.time_unknown = !costs->calibrated_graph;
        }
        if (!costs || result.time_unknown)
            graph.reason += "; default replay for repeated increments; compact K/V otherwise";
        emit(ctx, fn, loop, condition, true, graph);
        result.alternatives.push_back(std::move(graph));
    }
    return result;
}

} // namespace

Families
decode(const Context& ctx) {
    if ((ctx.settings.decode_steps && *ctx.settings.decode_steps <= 1)
        || (!ctx.settings.inference && !ctx.settings.frozen)
        || ctx.policy.numerics == rewrites::Numerics::Exact
        || ctx.linked.roots.size() != 1)
        return {};
    const auto* root = linked(ctx, ctx.linked.roots.front());
    if (!root || !root->symbol.ends_with(".forward"))
        return {};
    const auto generation = decoding::generation(ctx, *root);
    if (!generation)
        return {};
    for (const auto& layer : root->terms) {
        if (layer.op != "call_module"
            || !layer.attributes.contains("binding")
            || layer.inputs.empty()
            || get(*root, layer.inputs.front())->op != "loop_arg")
            continue;
        const auto* block = linked(ctx, layer.target);
        if (!block)
            continue;
        for (const auto& invoke : block->terms) {
            if (invoke.op != "call_module" || invoke.inputs.empty() || invoke.block)
                continue;
            const auto* mixer = linked(ctx, invoke.target);
            if (!mixer)
                continue;
            if (auto result = offer(ctx, *root, layer, *block, invoke, *mixer, *generation))
                return {std::move(*result)};
        }
    }
    return {};
}

} // namespace proofline::transformation::deploy
