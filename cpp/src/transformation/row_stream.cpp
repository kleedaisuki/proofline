#include "demand_cost.hpp"
#include "demand_types.hpp"
#include "deployment_cost.hpp"
#include "deployment_extent.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <set>

namespace proofline::transformation::deploy {
namespace {
using semantics::Function;
using semantics::Term;
using semantics::ValueType;
using tail::BoundCall;
using tail::RowProgram;
using Size = std::size_t;
using machine::Cost;

// A Python list of panel outputs followed by cat keeps all the outputs
// and a second copy alive. Install each panel in its final location, then
// release it before the next projection begins.
constexpr std::string_view runtime = R"PY(def @P@rows(owner, apply, x, rows, ranks):
    # A positive-axis softmax can change from feature to row reduction
    # if an extra batch dimension moves the penultimate axis.
    if (owner.training or @P@torch.is_grad_enabled() or x.ndim not in ranks
            or x.size(-2) <= rows):
        return apply(x)
    registry = @P@torch.nn.modules.module
    if (registry._global_forward_hooks or registry._global_forward_pre_hooks
            or any(m.training or m._forward_hooks or m._forward_pre_hooks
                   or 'forward' in vars(m) for m in owner.modules())):
        return apply(x)
    result = None
    length = x.size(-2)
    for start in range(0, length, rows):
        width = min(rows, length - start)
        panel = apply(x.narrow(-2, start, width))
        if result is None:
            result = panel.new_empty((*panel.shape[:-2], length, panel.size(-1)))
        result.narrow(-2, start, width).copy_(panel)
        del panel
    return result
)PY";

std::string
helper(const std::string& prefix) {
    std::string text(runtime);
    for (Size i = 0; (i = text.find("@P@", i)) != text.npos; i += prefix.size())
        text.replace(i, 3, prefix);
    return text;
}

const Node*
argument(const Node* call, Size index, std::string_view name) {
    if (index < call->children("args").size())
        return call->children("args")[index];
    for (const Node* kw : call->children("keywords"))
        if (kw->text("arg") == name)
            return kw->child("value");
    return nullptr;
}

// A generator of Sequential blocks has one constructor in the index
// and no materialized child slots. Read only the row-independent operators
// from that constructor. Named forward graphs use row_program instead.
bool
layers(
    const Context& ctx,
    const Node* call,
    const semantics::Attributes& bindings,
    RowProgram& plan
) {
    if (!call || call->kind != "Call")
        return false;
    const auto name = ctx.index.resolve(call->location.file, *call->child("func"));
    if (name == "torch.nn.Sequential") {
        for (const Node* child : call->children("args"))
            if (!layers(ctx, child, bindings, plan))
                return false;
        return true;
    }
    const auto parameter = [&](Size position, std::string_view key) {
        const Node* value = argument(call, position, key);
        return value ? semantics::workload::substitute(ctx.text(value->location), bindings)
                     : std::string{};
    };
    if (name == "torch.nn.Linear") {
        const Size columns = extent(parameter(1, "out_features"));
        if (!columns)
            return false;
        plan.layers.push_back({"Linear", columns});
        return true;
    }
    if (!name.starts_with("torch.nn."))
        return false;
    const std::string kind = name.substr(9);
    if (kind == "Identity" || kind == "Dropout")
        return true;
    if (kind == "ReLU" || kind == "SiLU" || kind == "ReLU6") {
        const std::string inplace = parameter(0, "inplace");
        if (!inplace.empty() && inplace != "False")
            return false;
    } else if (kind != "GELU" && kind != "Sigmoid" && kind != "Tanh" && kind != "Softplus")
        return false;
    plan.layers.push_back({kind});
    return true;
}

std::optional<RowProgram>
loop_program(const Context& ctx, const BoundCall& site, std::span<const Node* const> body) {
    const auto& fn = site.fn;
    const auto& state = fn.parameters[1];
    if (body.size() != 2
        || body.front()->kind != "For"
        || body.back()->kind != "Return"
        || !body.back()->child("value")
        || body.back()->child("value")->dotted() != state)
        return {};
    const Node& loop = *body.front();
    const Node* iter = loop.child("iter");
    const Node* binder = loop.child("target");
    if (loop.children("body").size() != 1
        || loop.child("orelse")
        || binder->kind != "Name"
        || iter->kind != "Attribute"
        || iter->child("value")->dotted() != fn.parameters.front())
        return {};
    const Node* statement = loop.child("body");
    const Node* target = syntax::assigned(statement);
    const Node* call = statement->child("value");
    if (!target
        || target->dotted() != state
        || !call
        || call->kind != "Call"
        || call->child("func")->dotted() != binder->dotted()
        || call->child("keywords")
        || call->children("args").size() != 1
        || call->child("args")->dotted() != state)
        return {};
    const auto* container = ctx.member(fn.owner, iter->text("attr"));
    if (!container
        || !container->attributes.contains("length")
        || (container->target != "torch.nn.ModuleList"
            && container->target != "torch.nn.Sequential"))
        return {};
    const Size count =
        extent(semantics::workload::substitute(container->attributes.at("length"), site.bindings));
    if (!count)
        return {};
    RowProgram plan;
    const std::string prefix = container->name + "[";
    const auto* repeated = ctx.member(fn.owner, prefix + "*]");
    const Size slots = repeated ? 1 : count;
    plan.repetitions = repeated ? count : 1;
    for (Size i = 0; i < slots; ++i) {
        const auto* item =
            repeated ? repeated : ctx.member(fn.owner, prefix + std::to_string(i) + "]");
        if (!item || !layers(ctx, ctx.node(item->location, "Call"), site.bindings, plan))
            return {};
        if (!plan.layers.empty())
            plan.layers.back().end_of_slot = true;
    }
    if (plan.layers.empty())
        return {};
    return plan;
}

struct Workload {
    const BoundCall* site;
    RowProgram program;
    ValueType input;
    Size rows;
    Cost direct;
};

// Cost one full panel and the residual panel for each shape. Repeating
// the former multiplies traffic and launches, never live buffers.
std::optional<Cost>
tiled(const Context& context, const Workload& run, Size size) {
    if (size >= run.rows)
        return run.direct;
    const auto sample = [&](Size count) {
        return tail::price_rows(context, *run.site, run.program, run.input, count, true);
    };
    auto full = sample(size);
    if (!full)
        return {};
    const Size times = run.rows / size;
    full->work *= times;
    full->bytes *= times;
    full->launches *= times;
    full->us *= times;
    if (const Size left = run.rows % size) {
        const auto other = sample(left);
        if (!other)
            return {};
        *full = machine::sequence(*full, *other);
    }
    return full;
}

std::string
render(
    const Context& ctx,
    const Function& fn,
    SourceSpan span,
    Size rows,
    const std::string& ranks
) {
    const std::string prefix = ctx.prefix(span.file);
    const std::string input = fn.parameters[1];
    const std::string invoke = prefix + "rows(" + fn.parameters[0] + ", ";
    const std::string suffix = ", " + input + ", " + std::to_string(rows) + ", " + ranks + ")";
    const auto* stmt = ctx.node(span, "Return");
    if (stmt)
        return "return "
               + invoke
               + "lambda "
               + input
               + ": ("
               + std::string(ctx.text(stmt->child("value")->location))
               + ")"
               + suffix;
    const std::string indent = ctx.indent(span);
    const std::string pad = indent.ends_with('\t') ? "\t" : "    ";
    std::string text = "def " + prefix + "panel(" + input + "):\n" + indent + pad;
    for (const char c : ctx.text(span)) {
        text += c;
        if (c == '\n')
            text += pad;
    }
    return text + "\n" + indent + "return " + invoke + prefix + "panel" + suffix;
}

std::optional<Family>
offer(const Context& ctx, const Function& fn) {
    if (fn.owner.empty()
        || !fn.symbol.ends_with(".forward")
        || fn.parameters.size() != 2
        || fn.outputs.size() != 1
        || fn.attributes.contains("decorated")
        || fn.attributes.contains("async"))
        return {};
    const auto* def = ctx.node(fn.location, "FunctionDef");
    if (!def)
        return {};
    auto body = def->children("body");
    if (!body.empty()
        && body.front()->kind == "Expr"
        && body.front()->child("value")->kind == "Constant")
        body = body.subspan(1);
    if (body.empty() || body.back()->kind != "Return" || !body.back()->child("value"))
        return {};
    const bool loop = body.front()->kind == "For";
    if (!loop) {
        bool projection = false;
        for (const Term& term : fn.terms)
            projection |= term.target == "torch.nn.Linear.forward"
                          || term.target == "torch.nn.Sequential.forward"
                          || term.op == "linear";
        if (!projection || !tail::row_program(ctx, fn))
            return {};
        for (const Node* stmt : body) {
            if (stmt->kind == "Return")
                continue;
            const auto* lhs = syntax::assigned(stmt);
            if (!lhs || lhs->kind != "Name" || stmt->kind != "Assign")
                return {};
        }
    }

    const auto edges = tail::bound_calls(ctx, fn);
    std::vector<Workload> workloads;
    InvocationPrice base;
    std::set<Size> ranks;
    Size maximum = 0;
    const auto arg = std::ranges::find_if(fn.terms, [&](const Term& value) {
        return value.op == "argument" && tail::attribute(value, "name") == fn.parameters[1];
    });
    if (arg == fn.terms.end())
        return {};
    for (const auto& site : edges) {
        const auto& input = site.type(*arg);
        if (!input.shape || input.shape->size() < 2)
            return {};
        ranks.insert(input.shape->size());
        const Size rows = extent((*input.shape)[input.shape->size() - 2]);
        if (!rows)
            return {};
        auto program = loop ? loop_program(ctx, site, body) : std::optional{RowProgram{}};
        if (!program)
            return {};
        auto sample = tail::price_rows(ctx, site, *program, input, rows, false);
        if (!sample || !sample->peak_bytes || !*sample->peak_bytes)
            return {};
        maximum = std::max(maximum, rows);
        base.add(*sample, site.count);
        workloads.push_back({&site, std::move(*program), input, rows, *sample});
    }
    if (maximum < 2)
        return {};
    const SourceSpan span{
        fn.location.file,
        body.front()->location.begin,
        body.back()->location.end
    };
    // The conflict anchor is the value producer, not the surrounding
    // return statement. A fused implementation of that same producer
    // retires this region's original allocation, and vice versa.
    const Term* root = tail::get(fn, fn.outputs.front());
    while (root
           && root->inputs.size() == 1
           && (root->target == "torch.nn.Dropout.forward"
               || root->target == "torch.nn.Identity.forward"))
        root = tail::get(fn, root->inputs.front());
    const SourceSpan cut =
        body.size() == 1 && root && syntax::contains(span, root->location) ? root->location : span;
    Family family{"row_stream", fn.symbol, cut, {}, base.mean(), {fn.outputs[0]}};
    std::string supported{"("};
    for (Size rank : ranks)
        supported += std::to_string(rank) + ",";
    supported += ")";
    const Helper kernel{span.file, "rows.stream", helper(ctx.prefix(span.file))};
    std::set<Size> sizes;
    for (Size n = maximum; n > 1; n = n / 2 + n % 2)
        sizes.insert(n / 2 + n % 2);
    for (const Size rows : sizes) {
        InvocationPrice unit;
        for (const auto& workload : workloads) {
            const auto value = tiled(ctx, workload, rows);
            if (!value)
                return {};
            unit.add(*value, workload.site->count);
        }
        Cost cost = unit.mean();
        if (!cost.peak_bytes || *cost.peak_bytes >= *family.original->peak_bytes)
            continue;
        Alternative alternative{"rows_" + std::to_string(rows)};
        alternative.cost = cost;
        alternative.gain = 0.;
        alternative.reason = "Stream independent feature rows directly into the returned tensor";
        alternative.helpers.push_back(kernel);
        alternative.edits.push_back({span, render(ctx, fn, span, rows, supported)});
        family.alternatives.push_back(std::move(alternative));
    }
    if (family.alternatives.empty())
        return {};
    return family;
}

} // namespace

Families
row_stream(const Context& context) {
    if (!context.settings.inference || context.policy.numerics == rewrites::Numerics::Exact)
        return {};
    Families result;
    for (const Function& fn : context.linked.program.functions)
        if (auto candidate = offer(context, fn))
            result.push_back(std::move(*candidate));
    return result;
}

} // namespace proofline::transformation::deploy
