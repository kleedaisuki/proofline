#include "graph_fusion_source.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Context;
using deploy::Node;
using deploy::TextEdit;
using semantics::Effect;
using semantics::Id;
using semantics::SourceSpan;
using semantics::Term;
namespace syntax = deploy::syntax;

using Ids = std::unordered_set<Id>;
using Nodes = std::unordered_set<const Node*>;

struct Cut {
    std::map<std::size_t, std::pair<Id, const Node*>> removed;
    Ids covered;
    Ids repeated;
    using Bindings = std::map<std::size_t, std::pair<std::string, std::string>>;
    std::unordered_map<Id, Bindings> kept;
    Nodes reads;
    std::vector<TextEdit> edits;

    // Only the producer *inside* the cut is repeated. For example, when
    // h = relu((x @ w) + b) feeds two launches, the expensive x @ w is an
    // incoming edge. Keep its evaluation at h's original statement.
    bool
    retain(const Node* operand, const std::string& name, const std::string& value) {
        auto it = removed.upper_bound(operand->location.begin);
        if (it == removed.begin())
            return false;
        const auto& [id, statement] = std::prev(it)->second;
        if (!repeated.contains(id) || !syntax::contains(statement->location, operand->location))
            return false;
        kept[id].try_emplace(operand->location.begin, name, value);
        return true;
    }

    void
    remove(const Context& ctx, Id id, const Node& statement) {
        const auto found = kept.find(id);
        if (found == kept.end()) {
            edits.push_back(syntax::remove(ctx, statement));
            return;
        }
        std::string names, values;
        for (const auto& [unused, binding] : found->second) {
            if (!names.empty()) {
                names += ", ";
                values += ", ";
            }
            names += binding.first;
            values += binding.second;
        }
        edits.push_back({statement.location, names + " = " + values});
    }

    // A materialized boundary may itself be a kernel embedded directly in
    // this operand. Compose from the leaves up, so the outer reference uses
    // the already evaluated child, not a second copy of its Python source.
    std::string
    capture(const Context& ctx, const Node* operand) {
        std::vector<TextEdit> nested;
        std::erase_if(edits, [&](const TextEdit& edit) {
            if (!syntax::contains(operand->location, edit.span))
                return false;
            nested.push_back(edit);
            return true;
        });
        if (nested.empty())
            return syntax::expression(ctx, operand);
        const auto text = syntax::splice(ctx, operand->location, std::move(nested));
        return text.empty() ? std::string{} : "(" + text + ")";
    }
};

struct Fragment {
    const Term* value;
    std::vector<TextEdit> substitutions;
    std::vector<std::pair<SourceSpan, const Fragment*>> locals;
    std::size_t uses{};
    std::string spelling;
};

struct Capture {
    const Node* operand;
    std::string name;
    const std::string* replacement{};
};

// Keep the evaluation order of the Python operands, even if a kernel
// consumes them in a different order. A nontrivial boundary such as
// self.proj(x) must execute once before either implementation can use it.
struct Call {
    std::map<std::size_t, Fragment> fragments;
    std::unordered_map<Id, std::string> arguments;
    std::vector<Capture> captures;
    Nodes bindings;

    void
    capture(
        Fragment& fragment,
        Id id,
        const Node* use,
        const std::string& prefix,
        const std::string* replacement = nullptr
    ) {
        auto [it, fresh] = arguments.try_emplace(id, prefix + "operand_" + std::to_string(id));
        if (fresh)
            captures.push_back({use, it->second, replacement});
        fragment.substitutions.push_back({use->location, it->second});
    }
};

bool
load(const Node& name) {
    const auto* context = name.child("ctx");
    return context && context->kind == "Load";
}

template <typename Visitor>
void
walk(const Node& node, const Visitor& visit, bool nested = false) {
    visit(node, nested);
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child)
                walk(
                    *child,
                    visit,
                    nested
                        || child->kind == "FunctionDef"
                        || child->kind == "AsyncFunctionDef"
                        || child->kind == "Lambda"
                        || child->kind == "GeneratorExp"
                );
}

} // namespace

struct Source::Index {
    const Context& ctx;
    std::string prefix;
    std::unordered_map<Id, const Term*> original;
    std::unordered_map<Id, Id> aliases, inlined;
    std::unordered_map<Id, std::vector<Id>> users;
    std::unordered_map<std::string_view, std::vector<const Node*>> names;
    std::unordered_set<std::string_view> external;
    std::vector<SourceSpan> effects;
    LocalBindings locals;

    Index(const Context& context, const semantics::Function& fn, const tensor_ir::Function& ssa)
        : ctx(context),
          prefix(ctx.prefix(fn.location.file)) {
        for (const auto& site : ssa.inlines)
            for (const auto& [unused, id] : site.results)
                inlined.emplace(id, site.call);
        for (const auto& edit : ssa.edits)
            if (edit.action == tensor_ir::Action::Reuse)
                for (Id id : edit.before)
                    aliases[id] = edit.after.front();
        for (const Term& term : fn.terms) {
            original.emplace(term.id, &term);
            if (const Node* value = ctx.node(term.location)) {
                const Node* statement = ctx.parent(value);
                const Node* name = syntax::assigned(statement);
                if (name && name->kind == "Name" && statement->child("value") == value)
                    locals.emplace(term.id, name->text("id"));
            }
            for (const Id input : term.inputs)
                users[input].push_back(term.id);
            if (term.effect != Effect::Pure && !inlined.contains(term.id))
                effects.push_back(term.location);
        }
        std::ranges::sort(effects, {}, &SourceSpan::begin);
        if (const Node* body = ctx.node(fn.location)) {
            walk(*body, [&](const Node& n, bool nested) {
                if (n.kind == "Name") {
                    names[n.text("id")].push_back(&n);
                    // A closure declared before the assignment can read
                    // its value well after the statement has executed.
                    if (nested && load(n))
                        external.insert(n.text("id"));
                } else if (n.kind == "Global" || n.kind == "Nonlocal")
                    for (const auto& name : n.strings("names"))
                        external.insert(name);
            });
            for (auto& [unused, occurrences] : names)
                std::ranges::sort(occurrences, {}, [](const Node* n) { return n->location.begin; });
        }
    }

    Id
    canonical(Id id) const {
        const auto it = aliases.find(id);
        return it == aliases.end() ? id : it->second;
    }

    // An AST alias such as "other = hidden" produces no separate SSA term.
    // Account for those reads too, before eliminating a producer shared by
    // two or more launches. A later simple assignment starts a new binding.
    bool
    private_to_cut(Id id, const Node& statement, const Cut& cut) const {
        // A join or loop-carried edge may read this binding without an
        // explicit Name token at the semantic use.
        if (const auto it = users.find(id); it != users.end())
            for (Id user : it->second)
                if (!cut.covered.contains(user))
                    return false;
        const auto name = syntax::assigned(&statement)->text("id");
        const auto it = names.find(name);
        if (it == names.end() || external.contains(name))
            return false;
        const Node* suite = ctx.parent(&statement);
        auto stop = std::string_view::npos;
        auto use =
            std::ranges::lower_bound(it->second, statement.location.end, {}, [](const Node* n) {
                return n->location.begin;
            });
        for (; use != it->second.end() && (*use)->location.begin < stop; ++use) {
            const Node* n = *use;
            if (load(*n)) {
                if (!cut.reads.contains(n))
                    return false;
                continue;
            }
            const auto* owner = ctx.parent(n);
            if (owner && (owner->kind == "AugAssign" || owner->kind == "Delete"))
                return false;
            if (syntax::assigned(owner) == n && ctx.parent(owner) == suite)
                stop = std::min(stop, owner->location.end);
        }
        return true;
    }

    // Moving a definition into a later expression must keep its inputs
    // bound to the same values. Assignment to another local has no effect
    // token in SSA, so inspect the lexical stores as well as the fences.
    bool
    movable(const Node& root, const Call& call) const {
        const auto begin = call.fragments.begin()->first, end = root.location.begin;
        auto effect = std::ranges::lower_bound(effects, begin, {}, &SourceSpan::begin);
        for (; effect != effects.end() && effect->begin < end; ++effect)
            if (!syntax::contains(*effect, root.location))
                return false;
        // Check each name once at its earliest moved use. Long chains
        // frequently rebind a single local at every step.
        std::unordered_set<std::string_view> checked;
        for (const auto& [offset, fragment] : call.fragments) {
            if (offset >= end)
                break;
            const Node* value = ctx.node(fragment.value->location);
            bool stable = true;
            walk(*value, [&](const Node& n, bool) {
                if (n.kind == "NamedExpr")
                    stable = false;
                if (n.kind != "Name" || !load(n) || !checked.insert(n.text("id")).second)
                    return;
                const auto occurrences = names.find(n.text("id"));
                if (occurrences == names.end()) {
                    stable = false;
                    return;
                }
                for (const Node* use : occurrences->second) {
                    if (use->location.begin < value->location.end
                        || use->location.begin >= end
                        || load(*use)
                        || call.bindings.contains(use))
                        continue;
                    const Node* assignment = ctx.parent(use);
                    if (!assignment || !syntax::contains(assignment->location, root.location))
                        stable = false;
                }
            });
            if (!stable)
                return false;
        }
        return true;
    }

    // Traverse the original call syntax at use sites. Inlined operations
    // still name their helper file; projecting the cut back to the caller
    // preserves the original Python call in the reference implementation.
    bool
    collect(const Invocation& request, const Term& root, Call& call, Cut& cut) const {
        const Ids inputs(request.inputs.begin(), request.inputs.end());
        Ids members;
        for (Id id : request.members) {
            const auto it = inlined.find(id);
            members.insert(it == inlined.end() ? id : it->second);
        }

        struct Visit {
            const Term* term;
            Fragment* fragment;
        };

        auto& first = call.fragments[root.location.begin];
        first.value = &root;
        std::vector<Visit> pending{{&root, &first}};
        Ids visited;
        while (!pending.empty()) {
            const auto [term, fragment] = pending.back();
            pending.pop_back();
            if (!visited.insert(term->id).second)
                continue;
            cut.covered.insert(term->id);
            if (term->block != root.block
                || (term->effect != Effect::Pure && !inlined.contains(term->id)))
                return false;
            const auto operands = syntax::operands(ctx.node(term->location), *term);
            if (operands.size() != term->inputs.size())
                return false;
            // Reassociation rewires these edges in SSA. Keep the original
            // spelling of the matrix operator and its epilogue, but evaluate
            // the new operands once for both the launch and its fallback.
            if (request.product && request.product->root == term->id) {
                if (operands.size() != 2 || request.inputs.size() < 2)
                    return false;
                for (std::size_t i = 0; i < 2; ++i) {
                    const auto& text = i == 0 ? request.product->left : request.product->right;
                    if (!operands[i] || text.empty())
                        return false;
                    call.capture(*fragment, request.inputs[i], operands[i], prefix, &text);
                }
                continue;
            }
            for (std::size_t i = 0; i < operands.size(); ++i) {
                const Node* use = operands[i];
                const Id id = canonical(term->inputs[i]);
                if (!use || !use->location.known())
                    return false;
                if (inputs.contains(id)) {
                    if (use->kind == "Name") {
                        call.arguments.try_emplace(id, ctx.text(use->location));
                    } else
                        call.capture(*fragment, id, use, prefix);
                    continue;
                }
                const auto found = original.find(term->inputs[i]);
                if (found == original.end())
                    return false;
                const Term* child = found->second;
                if (use->kind == "Name") {
                    if (!members.contains(id))
                        continue;
                    const Node* value = ctx.node(child->location);
                    const Node* statement = value ? ctx.parent(value) : nullptr;
                    const Node* target = syntax::assigned(statement);
                    if (!target
                        || target->kind != "Name"
                        || statement->child("value") != value
                        || target->text("id") != use->text("id")
                        || statement->location.end > root.location.begin)
                        return false;
                    cut.removed.try_emplace(statement->location.begin, child->id, statement);
                    cut.reads.insert(use);
                    call.bindings.insert(target);
                    auto& moved = call.fragments[child->location.begin];
                    moved.value = child;
                    ++moved.uses;
                    fragment->locals.emplace_back(use->location, &moved);
                    pending.push_back({child, &moved});
                } else if (child->op != "constant") {
                    // This includes transparent views (e.g. W.T) and
                    // last-axis metadata (e.g. (x.shape[-1],)).
                    if (child->location != use->location)
                        return false;
                    pending.push_back({child, fragment});
                }
            }
        }
        return !request.product || visited.contains(request.product->root);
    }

    bool
    emit(const Invocation& request, Cut& cut) const {
        const auto found = original.find(request.root);
        if (found == original.end())
            return false;
        const Term& root = *found->second;
        const Node* expression = ctx.node(root.location);
        if (!expression)
            return false;
        Call call;
        if (!collect(request, root, call, cut) || !movable(*expression, call))
            return false;

        // Inline single-use locals. Bind a repeated use once to keep a
        // diamond linear, and sink long chains in batches to leave room
        // for the original caller in CPython's nesting limit.
        std::string reference;
        for (auto& [unused, fragment] : call.fragments) {
            const Term& term = *fragment.value;
            for (const auto& [span, dependency] : fragment.locals)
                fragment.substitutions.push_back({span, dependency->spelling});
            const auto source =
                syntax::splice(ctx, term.location, std::move(fragment.substitutions));
            if (source.empty())
                return false;
            if (term.id == root.id) {
                if (reference.empty())
                    reference = "(" + source + ")";
                else
                    reference = "(" + reference + "(" + source + "))[-1]";
                break;
            }
            const auto openings = std::ranges::count_if(source, [](char c) {
                return c == '(' || c == '[' || c == '{';
            });
            if (fragment.uses == 1 && openings < 64) {
                fragment.spelling = "(" + source + ")";
            } else {
                fragment.spelling = prefix + "local_" + std::to_string(term.id);
                reference += "(" + fragment.spelling + " := (" + source + ")), ";
            }
        }
        auto& site = *request.site;
        site.span = root.location;
        site.reference = std::move(reference);
        for (const Id input : request.inputs) {
            const auto it = call.arguments.find(input);
            if (it == call.arguments.end())
                return false;
            site.arguments.push_back(it->second);
        }
        if (!call.captures.empty()) {
            std::ranges::sort(call.captures, {}, [](const Capture& item) {
                return item.operand->location.begin;
            });
            for (const auto& [operand, name, replacement] : call.captures) {
                const auto captured =
                    replacement ? "(" + *replacement + ")" : cut.capture(ctx, operand);
                if (captured.empty())
                    return false;
                if (!replacement && cut.retain(operand, name, captured))
                    continue;
                site.bindings.emplace_back(name, captured);
            }
        }
        // A direct call has just one use of each port. Preserve Python
        // evaluation order even when the kernel ABI permutes keyword inputs.
        if (ctx.settings.dispatch == deploy::Dispatch::Static && !site.bindings.empty()) {
            std::vector<std::string> args = site.arguments;
            auto next = args.begin();
            for (const auto& [name, expr] : site.bindings) {
                next = std::find(next, args.end(), name);
                if (next == args.end())
                    break;
                *next++ = expr;
            }
            if (std::ranges::none_of(site.bindings, [&](const auto& item) {
                    return std::ranges::find(args, item.first) != args.end();
                })) {
                site.arguments = std::move(args);
                site.bindings.clear();
            }
        }
        std::string code = site.expression(ctx);
        if (!site.bindings.empty()) {
            std::vector<std::string> names, values;
            for (const auto& [name, expr] : site.bindings) {
                names.push_back(name);
                values.push_back(expr);
            }
            // Nested expressions have no statement boundary to hoist to.
            // At a full statement the final region linker emits assignments.
            code = "(lambda " + join(names) + ": " + code + ")(" + join(values) + ")";
        }
        cut.edits.push_back({root.location, std::move(code)});
        return true;
    }
};

Source::Source(
    const Context& ctx,
    const semantics::Function& original,
    const tensor_ir::Function& ssa
)
    : index_(std::make_shared<Index>(ctx, original, ssa)) {}

const LocalBindings&
Source::locals() const {
    return index_->locals;
}

std::optional<std::vector<TextEdit>>
Source::render(std::span<const Invocation> calls, std::vector<Id>& absorbed_calls) const {
    Cut cut;
    Ids seen;
    std::vector<const Invocation*> order;
    for (const auto& call : calls) {
        if (!index_->original.contains(call.root))
            return {};
        for (Id member : call.members)
            if (!seen.insert(member).second)
                cut.repeated.insert(member);
        order.push_back(&call);
    }
    // Definitions precede uses in the original term vector, even when a
    // larger nested expression feeds a much shorter statement downstream.
    std::ranges::sort(order, {}, [&](const Invocation* call) {
        return index_->original.at(call->root);
    });
    for (const auto* call : order)
        if (!index_->emit(*call, cut))
            return {};
    for (const auto& [unused, binding] : cut.removed) {
        const auto [id, statement] = binding;
        if (!index_->private_to_cut(id, *statement, cut))
            return {};
        cut.remove(index_->ctx, id, *statement);
    }
    std::ranges::sort(cut.edits, {}, [](const TextEdit& edit) { return edit.span.begin; });
    for (std::size_t i = 1; i < cut.edits.size(); ++i)
        if (cut.edits[i - 1].span.end > cut.edits[i].span.begin)
            return {};
    // A materialized boundary is still evaluated by the caller. Only the
    // expanded terms visited inside the selected launches are consumed.
    for (const Id id : cut.covered)
        if (const auto it = index_->inlined.find(id); it != index_->inlined.end())
            absorbed_calls.push_back(it->second);
    return std::move(cut.edits);
}

} // namespace proofline::transformation::graph_fusion
