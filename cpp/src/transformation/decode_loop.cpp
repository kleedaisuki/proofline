#include "decode_loop.hpp"
#include "decode_prefix.hpp"
#include "demand_rows.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using semantics::Effect;
using semantics::Function;
using semantics::Term;
using tail::attribute;
using tail::integer;

const Node*
extent(const Node& loop) {
    const Node* iter = loop.child("iter");
    if (!iter
        || iter->kind != "Call"
        || iter->child("func")->dotted() != "range"
        || iter->child("keywords"))
        return nullptr;
    const auto args = iter->children("args");
    if (args.empty() || args.size() > 2 || (args.size() == 2 && integer(args.front()) != 0))
        return nullptr;
    const Node* end = args.back();
    return !end->dotted().empty() || integer(end).value_or(0) > 1 ? end : nullptr;
}

// The request allocates its cache before entering the loop. A width bound
// inside the loop is usable there only through its invariant producer.
std::optional<std::string>
window(const Context& ctx, const Function& fn, const Node& negative, Id loop) {
    const Node* width = negative.child("operand");
    const auto spelling = width->dotted();
    const auto root = std::string_view(spelling).substr(0, spelling.find('.'));
    if (std::ranges::any_of(fn.terms, [&](const Term& term) {
            return term.op == "loop_result"
                   && term.inputs.front() == loop
                   && attribute(term, "name") == root;
        })) {
        const auto neg = std::ranges::find(fn.terms, negative.location, &Term::location);
        if (neg == fn.terms.end() || neg->op != "neg" || neg->inputs.empty())
            return {};
        const Term* bound = tail::get(fn, neg->inputs.front());
        width = bound ? ctx.node(bound->location) : nullptr;
        if (!width
            || (!width->dotted().starts_with(fn.parameters.front() + ".")
                && integer(width).value_or(0) <= 0))
            return {};
    }
    if (width->dotted().empty() && integer(width).value_or(0) <= 0)
        return {};
    return syntax::expression(ctx, width);
}

// A crop may rebase every token position even when its size is unchanged.
// The caller needs both the complete history and the actual decoder input.
std::optional<std::string>
crop(const Context& ctx, const Function& fn, const Term& input, const Term& history) {
    if (input.id == history.id)
        return std::string{};
    const Term* value = &input;
    if (input.op == "phi" && input.inputs.size() == 3) {
        if (input.inputs[1] == history.id)
            value = tail::get(fn, input.inputs[2]);
        else if (input.inputs[2] == history.id)
            value = tail::get(fn, input.inputs[1]);
    }
    if (!value || value->op != "getitem" || value->inputs.front() != history.id)
        return {};
    const Node* sub = ctx.node(value->location, "Subscript");
    if (!sub)
        return {};
    const auto axes = sub->child("slice")->children("elts");
    if (axes.size() != 2)
        return {};
    const Node& batch = *axes.front();
    const Node& tokens = *axes.back();
    const Node* start = tokens.child("lower");
    if (!(batch.text("value_type") == "ellipsis"
          || (batch.kind == "Slice"
              && !batch.child("lower")
              && !batch.child("upper")
              && !batch.child("step")))
        || tokens.kind != "Slice"
        || tokens.child("upper")
        || (tokens.child("step") && integer(tokens.child("step")) != 1)
        || !start
        || start->kind != "UnaryOp"
        || start->child("op")->kind != "USub")
        return {};
    return window(ctx, fn, *start, history.inputs.front());
}

// Follow the storage of the carried argument through views and branches.
// In-place sampling on logits is independent of writes to the prefix.
bool
append_only(const Function& fn, const Node& loop, Id history, Id call, Id cat, Id token) {
    std::unordered_set<Id> aliases{history, cat}, sampled{call};
    for (const Term& term : fn.terms) {
        if (!syntax::contains(loop.location, term.location))
            continue;
        if (std::ranges::any_of(term.inputs, [&](Id id) { return sampled.contains(id); }))
            sampled.insert(term.id);
        const auto live = [&](Id id) { return aliases.contains(id); };
        if (std::ranges::any_of(term.writes, live))
            return false;
        if (term.alias && live(*term.alias)) {
            if (term.effect == Effect::Write)
                return false;
            aliases.insert(term.id);
        }
        if (term.id == call || term.id == cat || !std::ranges::any_of(term.inputs, live))
            continue;
        if (term.op == "phi" || term.op == "tuple" || term.op == "list")
            aliases.insert(term.id);
        if (term.effect == Effect::Opaque)
            return false;
    }
    return sampled.contains(token);
}

std::optional<Generation>
match(const Context& ctx, const Function& fn, const Term& result) {
    // The loop back edge must be the concatenation of the exact carried
    // tensor and a value derived from this iteration's decoder output.
    const Term* cat = tail::get(fn, result.inputs.back());
    if (!cat
        || cat->inputs.size() != 2
        || (cat->target != "torch.cat"
            && cat->target != "torch.concat"
            && cat->target != "torch.concatenate"))
        return {};
    const Term* list = tail::option(fn, *cat, 0, "tensors");
    const Term* dim = tail::option(fn, *cat, 1, "dim");
    if (!dim)
        dim = tail::option(fn, *cat, 1, "axis");
    if (!list || (list->op != "tuple" && list->op != "list") || list->inputs.size() != 2 || !dim)
        return {};
    const auto axis = integer(ctx.node(dim->location));
    if (axis != 1 && axis != -1)
        return {};
    const Term* history = tail::get(fn, list->inputs.front());
    const Term* edge = tail::get(fn, result.inputs.front());
    if (!history
        || history->op != "loop_arg"
        || !edge
        || edge->op != "loop"
        || history->inputs.front() != edge->id
        || history->block != cat->block
        || attribute(*history, "name") != attribute(result, "name"))
        return {};
    const Node* loop = ctx.node(edge->location, "For");
    const Node* steps = loop ? extent(*loop) : nullptr;
    if (!steps || ctx.parent(loop) != ctx.node(fn.location, "FunctionDef"))
        return {};
    const std::string& receiver = fn.parameters.front();
    for (const Term& term : fn.terms) {
        if (term.block != history->block
            || (term.op != "call" && term.op != "call_method")
            || term.inputs.empty())
            continue;
        const Node* call = ctx.node(term.location, "Call");
        if (!call || call->children("args").size() != 1 || call->child("keywords"))
            continue;
        const auto callee = call->child("func")->dotted();
        if (callee != receiver && callee != receiver + ".forward")
            continue;
        const Term* input = tail::get(fn, term.inputs.back());
        if (!input)
            continue;
        const auto limit = crop(ctx, fn, *input, *history);
        if (limit && append_only(fn, *loop, history->id, term.id, cat->id, list->inputs.back())) {
            const tail::Uses uses(fn);
            const bool selects_last =
                std::ranges::all_of(uses.users(term.id), [&](const auto* user) {
                    return last_row(ctx, *user)
                           || (user->op == "loop_result" && uses.users(user->id).empty());
                });
            return Generation{
                loop,
                call,
                call->child("args"),
                std::string(attribute(result, "name")),
                syntax::expression(ctx, steps),
                *limit,
                selects_last
            };
        }
    }
    return {};
}

} // namespace

std::optional<Generation>
generation(const Context& ctx, const Function& decoder) {
    // generate() is a caller of the linked forward entry, so it remains
    // in the source program even when outside the entry's callee closure.
    for (const auto& fn : ctx.program.functions) {
        if (fn.owner != decoder.owner || fn.symbol == decoder.symbol || fn.parameters.empty())
            continue;
        for (const Term& term : fn.terms)
            if (term.op == "loop_result" && term.inputs.size() == 3)
                if (auto result = match(ctx, fn, term))
                    return result;
    }
    return {};
}

} // namespace proofline::transformation::deploy::decoding
