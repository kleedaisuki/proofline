#include "decode_prefix.hpp"
#include "demand_rows.hpp"

#include <algorithm>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using semantics::Function;
using semantics::Term;
using tail::attribute;
using tail::get;
using tail::integer;

} // namespace

bool
last_row(const Context& ctx, const Term& term) {
    const auto* read = ctx.node(term.location, "Subscript");
    if (term.op != "getitem" || !read)
        return false;
    const auto axes = read->child("slice")->children("elts");
    if (axes.size() < 2
        || axes.size() > 3
        || (axes[0]->text("value_type") == "ellipsis" && axes.size() != 3))
        return false;
    const auto* row = axes[1];
    if (row->kind == "List" && row->children("elts").size() == 1)
        row = row->child("elts");
    if (row->kind == "Slice" && !row->child("upper") && !row->child("step"))
        row = row->child("lower");
    return integer(row) == -1;
}

namespace {

bool
inference_branch(const Function& fn, const Term& op) {
    for (Id id = op.block; id; id = fn.blocks.at(id).parent) {
        const auto& block = fn.blocks.at(id);
        if (!block.condition)
            continue;
        const Term* test = get(fn, *block.condition);
        if (!test || test->inputs.size() != 2 || (test->op != "is" && test->op != "is_not"))
            continue;
        const Term* arg = get(fn, test->inputs[0]);
        const Term* none = get(fn, test->inputs[1]);
        if (none->op == "argument")
            std::swap(none, arg);
        if (arg->op == "argument"
            && attribute(*arg, "default") == "None"
            && none->op == "constant"
            && attribute(*none, "value") == "None"
            && ((block.kind == "then" && test->op == "is_not")
                || (block.kind == "else" && test->op == "is")))
            return false;
    }
    return true;
}

// Reuse the same row transfer functions as final-query narrowing. The
// transformed call is the only exceptional operation allowed to read old
// rows. Activation dimensions and symbol identity remain unchanged.
bool
suffix(
    const Context& ctx,
    const Function& fn,
    Id source,
    const Term* attention,
    bool require_last = false
) {
    std::unordered_set<Id> rows{source};
    std::unordered_set<Id> final;
    const auto row = [&](Id id) { return rows.contains(id); };
    for (const Term& term : fn.terms) {
        if (term.id <= source || term.op == "return" || !inference_branch(fn, term))
            continue;
        if (std::ranges::none_of(term.inputs, row)) {
            if (term.effect == semantics::Effect::Write && term.op != "setattr")
                return false;
            continue;
        }
        if (term.op == "phi" && !attention) {
            rows.insert(term.id);
            if (std::ranges::all_of(term.inputs, [&](Id id) {
                    return !row(id) || final.contains(id);
                }))
                final.insert(term.id);
            continue;
        }
        if (!row(term.inputs.front()))
            return false;
        const bool cropped = !attention && last_row(ctx, term);
        if (&term == attention
            || (tail::row_join(term) && std::ranges::all_of(term.inputs, row))
            || tail::row_local(ctx, fn, term)
            || cropped) {
            rows.insert(term.id);
            if (cropped || std::ranges::all_of(term.inputs, [&](Id id) {
                    return !row(id) || final.contains(id);
                }))
                final.insert(term.id);
            continue;
        }
        return false;
    }
    return fn.outputs.size() == 1
           && row(fn.outputs.front())
           && (!require_last || final.contains(fn.outputs.front()));
}

// Queries, keys and values are still row-local up to the attention itself.
// Recognize the head split and a possible tuple of projected tensors. With
// a packed projection, splitting the final feature axis has the same role.
bool
projection(const Context& ctx, const Function& fn, const Term& lane) {
    if ((lane.op != "view" && lane.op != "reshape") || lane.inputs.empty())
        return false;
    const Term* x = get(fn, lane.inputs.front());
    if (x->op == "getitem" && !x->inputs.empty()) {
        const auto* tuple = get(fn, x->inputs.front());
        if (tuple->op == "tuple" || tuple->op == "list") {
            const auto idx = integer(ctx.node(get(fn, x->inputs.back())->location));
            const auto position = attribute(*x, "index");
            if (position == "0" || position == "1" || position == "2") {
                const auto index = static_cast<std::size_t>(position.front() - '0');
                if (index >= tuple->inputs.size())
                    return false;
                x = get(fn, tuple->inputs[index]);
            } else if (idx && *idx >= 0 && static_cast<std::size_t>(*idx) < tuple->inputs.size()) {
                x = get(fn, tuple->inputs[*idx]);
            }
        } else if (tuple->op == "split" || tuple->op == "chunk") {
            const auto* axis = tail::option(fn, *tuple, 2, "dim");
            if (!axis || integer(ctx.node(axis->location)) != -1)
                return false;
            x = get(fn, tuple->inputs.front());
        }
    }
    while (tail::row_local(ctx, fn, *x))
        x = get(fn, x->inputs.front());
    return x->op == "argument"
           && fn.parameters.size() >= 2
           && attribute(*x, "name") == fn.parameters[1];
}

// A paired rotary helper can use shape arithmetic and broadcast tables.
// A reduction, scan or row permutation introduces a new temporal dependency
// which compact K/V alone cannot reproduce.
bool
rotates(const Context& ctx, const Function& fn) {
    static const std::unordered_set<std::string_view> local{
        "argument",
        "constant",
        "shape",
        "size",
        "ndim",
        "neg",
        "slice",
        "tuple",
        "list",
        "add",
        "sub",
        "mul",
        "div",
        "float",
        "half",
        "type_as",
        "view",
        "reshape",
        "unbind",
        "stack",
        "flatten",
        "contiguous",
        "unsqueeze",
        "sin",
        "cos",
        "return"
    };
    for (const auto& t : fn.terms) {
        if (local.contains(t.op))
            continue;
        if (t.op == "getitem" && !t.inputs.empty()) {
            const auto& base = *get(fn, t.inputs.front());
            if (base.op == "shape" || base.op == "unbind" || base.op == "tuple")
                continue;
            const auto* read = ctx.node(t.location, "Subscript");
            if (read) {
                const auto axes = read->child("slice")->children("elts");
                if (!axes.empty() && axes.front()->text("value_type") == "ellipsis")
                    continue;
            }
        }
        if (t.op == "call") {
            const auto* callee = ctx.function(t.target);
            if (!callee || callee->outputs.size() != 1)
                return false;
            const auto* view = get(*callee, callee->outputs.front());
            if ((view->op == "view" || view->op == "reshape")
                && !view->inputs.empty()
                && get(*callee, view->inputs.front())->op == "argument")
                continue;
        }
        return false;
    }
    return true;
}

} // namespace

bool
attention_local(
    const Context& ctx,
    const Function& fn,
    const Term& sdpa,
    const Term& query,
    const Term& key,
    const Term& value
) {
    if (!projection(ctx, fn, value) || fn.outputs.size() != 1)
        return false;
    if (query.op == "getitem"
        && key.op == "getitem"
        && !query.inputs.empty()
        && !key.inputs.empty()
        && query.inputs.front() == key.inputs.front()) {
        const auto* pair = get(fn, query.inputs.front());
        const Function* rotation = ctx.function(pair->target);
        if (!rotation
            || pair->inputs.size() < 2
            || !rotates(ctx, *rotation)
            || !projection(ctx, fn, *get(fn, pair->inputs[0]))
            || !projection(ctx, fn, *get(fn, pair->inputs[1])))
            return false;
    } else if (!projection(ctx, fn, query) || !projection(ctx, fn, key))
        return false;
    const Term* out = get(fn, fn.outputs.front());
    while (tail::row_local(ctx, fn, *out))
        out = get(fn, out->inputs.front());
    if (out->op != "view" && out->op != "reshape" && out->op != "flatten")
        return false;
    const Term* merge = get(fn, out->inputs.front());
    if (merge->op == "contiguous")
        merge = get(fn, merge->inputs.front());
    if (merge->op != "transpose" && merge->op != "permute")
        return false;
    const auto* heads = get(fn, merge->inputs.front());
    return heads == &sdpa
           || (heads->op == "phi" && heads->inputs.size() == 3 && heads->inputs[1] == sdpa.id);
}

bool
prefix_local(
    const Context& ctx,
    const Function& decoder,
    const Term& layer,
    const Function& block,
    const Term& attention,
    bool caller_selects_last
) {
    const auto* carried = get(decoder, layer.inputs.front());
    if (!carried || carried->inputs.size() != 2 || block.parameters.size() < 2)
        return false;
    const auto* initial = get(decoder, carried->inputs[1]);
    while (initial && tail::row_local(ctx, decoder, *initial))
        initial = get(decoder, initial->inputs.front());
    if (!initial || initial->target != "torch.nn.Embedding.forward" || initial->inputs.size() != 1)
        return false;
    const auto* tokens = get(decoder, initial->inputs.front());
    if (!tokens
        || tokens->op != "argument"
        || decoder.parameters.size() < 2
        || attribute(*tokens, "name") != decoder.parameters[1])
        return false;
    const auto result = std::ranges::find_if(decoder.terms, [&](const Term& term) {
        return term.op == "loop_result"
               && term.inputs.size() == 3
               && term.inputs.back() == layer.id
               && term.inputs.front() == carried->inputs.front();
    });
    if (result == decoder.terms.end()
        || !suffix(ctx, decoder, result->id, nullptr, !caller_selects_last))
        return false;
    const auto input = std::ranges::find_if(block.terms, [&](const Term& term) {
        return term.op == "argument" && attribute(term, "name") == block.parameters[1];
    });
    return input != block.terms.end() && suffix(ctx, block, input->id, &attention);
}

} // namespace proofline::transformation::deploy::decoding
