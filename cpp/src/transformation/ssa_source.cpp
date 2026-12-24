#include "deployment_cost.hpp"
#include "machine_chain.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace proofline::transformation::deploy {
namespace {

using semantics::Effect;
using semantics::Term;
using tensor_ir::Action;
using tensor_ir::Edit;
using tensor_ir::InlineSite;
using Ids = std::vector<Id>;

using syntax::assigned;
using syntax::contains;
using syntax::expression;
using syntax::operands;
using syntax::splice;

bool
product(const Term& t) {
    return (t.op == "matmul" || t.op == "mm" || t.op == "bmm")
           && t.inputs.size() == 2
           && t.effect == Effect::Pure
           && !t.alias
           && t.dependencies.empty();
}

bool
tensor_expression(const Term& term) {
    // Sharing a folded literal such as -1 in several slices adds host work
    // without removing a single tensor operation.
    const auto kind = term.attributes.find("value_kind");
    return (kind == term.attributes.end() || kind->second != "scalar")
           && tensor_ir::classify(term.op) != tensor_ir::Operator::Other;
}

// A location on an expanded operation still belongs to the helper. Anchor
// its replacement at the caller; a second user can keep the original helper.
struct Definition {
    const Term* term{};
    const InlineSite* site{};
    std::vector<Id> inputs;
    std::vector<const Node*> uses;
};

struct Leaf {
    Id id;
    std::string spelling;
    Id user;
};

using Leaves = std::vector<Leaf>;

// A joined signature can hide several fully priced shapes. Keep only the
// shapes selecting the alternate tree: the original is also the miss path.
struct ChainOrders {
    std::optional<bool> common;
    std::set<std::string> alternatives;
};

// Cost evidence belongs to a deployment offer, not the identity of the
// defining function. A shared definition can save work on several edges.
struct Saving {
    double before{}, after{};
    std::optional<double> saved_us{0.};
    double observations{};
    bool requested{};
    InvocationPrice reference, replacement;

    static void
    observe(InvocationPrice& price, const machine::Variant& variant, std::size_t visits) {
        machine::Cost cost = variant.cost;
        cost.peak_bytes = machine::peak(variant);
        // Leave cost.us unpriced: the IR decision already paired observations,
        // dispatch and hardware estimates. Publish the difference once
        // instead of charging overhead again during joint selection.
        cost.us = 0.;
        price.add(cost, visits);
    }

    void
    publish(Family& family) const {
        auto& alternative = family.alternatives.back();
        if (saved_us && observations)
            alternative.saving_us = *saved_us / observations;
        alternative.requested = requested;
        const auto baseline = reference.mean(), selected = replacement.mean();
        if (baseline.peak_bytes && selected.peak_bytes) {
            family.original = baseline;
            alternative.cost = selected;
        }
    }

    void
    observe(const machine::Decision& decision, std::size_t index, std::size_t calls = 1) {
        const auto& base = decision.variants.front();
        const auto& candidate = decision.variants[index];
        requested |= decision.requested;
        observe(reference, base, calls);
        observe(replacement, candidate, calls);
        observations += calls;
        if (saved_us && base.score_us && candidate.score_us)
            *saved_us += (*base.score_us - *candidate.score_us) * calls;
        else
            saved_us.reset();
    }

    void
    add(const tensor_ir::Function& body, const Edit& edit, std::size_t calls = 1) {
        before += edit.original_work * calls;
        after += edit.replacement_work * calls;
        const auto key = body.symbol + ":" + std::to_string(edit.before.front());
        for (const auto& decision : body.decisions) {
            if (!decision.selected
                || (decision.site != key && !decision.site.starts_with(key + "@")))
                continue;
            observe(decision, decision.selected, calls);
            return;
        }
        // A partially priced definition has no comparable total. Every
        // subsequent call still contributes its work and live storage.
        saved_us.reset();
    }

    double
    gain(const machine::Target* target) const {
        const auto baseline = reference.mean(), selected = replacement.mean();
        if (target
            && (target->objective == machine::Objective::Memory || target->memory_budget)
            && baseline.peak_bytes
            && selected.peak_bytes
            && *baseline.peak_bytes > *selected.peak_bytes)
            return 1 + std::log2((1 + *baseline.peak_bytes) / (1 + *selected.peak_bytes));
        if (saved_us && *saved_us > 0 && observations)
            return *saved_us
                   / observations
                   / (target && target->launch_us > 0 ? target->launch_us : 1.);
        // In the absence of a machine price, retain one unit for the
        // structural edit plus one for each halving of arithmetic work.
        // This keeps an epilogue-only offer from burying a much bigger win.
        return before > after && after > 0 ? 1 + std::log2(before / after) : 1;
    }
};

void
index_names(const Node& n, std::map<std::string_view, std::vector<const Node*>>& names) {
    if (n.kind == "Name")
        names[n.text("id")].push_back(&n);
    for (const auto& field : n.fields)
        for (const auto* child : field.children())
            if (child)
                index_names(*child, names);
}

class Body {
public:
    Body(
        const Context& ctx,
        const semantics::Function& source,
        const tensor_ir::Function& ssa,
        const semantics::FunctionFacts* facts
    )
        : ctx_(ctx),
          source_(source),
          ssa_(ssa),
          facts_(facts),
          prefix_(ctx.prefix(source.location.file)) {
        for (const Term& term : source.terms) {
            original_.emplace(term.id, &term);
            definitions_.emplace(term.id, Definition{&term, nullptr, term.inputs, {}});
        }
        for (const auto& site : ssa.inlines)
            expand(site);
        for (const auto& [id, def] : definitions_)
            for (Id input : def.inputs)
                ++uses_[input];
    }

    void propose(Families& out);

private:
    const Context& ctx_;
    const semantics::Function& source_;
    const tensor_ir::Function& ssa_;
    const semantics::FunctionFacts* facts_;
    const std::string prefix_;
    std::unordered_map<Id, const Term*> original_;
    std::unordered_map<Id, Definition> definitions_;
    std::unordered_map<Id, std::size_t> uses_;
    std::map<std::string_view, std::vector<const Node*>> names_;
    std::unordered_set<Id> occupied_;

    void expand(const InlineSite& site);
    const Node* occurrence(Id parent, std::size_t index);
    const Node* anchor(Id id) const;
    bool stable(const Node& name, std::size_t begin, std::size_t end);
    bool single_load(
        const Node& name,
        const Node* expected,
        const std::unordered_set<const Node*>& removed = {}
    );
    void erase(const Edit& change, Families& out);
    void reuse(Id target, const Ids& duplicates, Families& out);
    void inline_call(const InlineSite& site, Families& out);

    struct Substitution {
        std::unordered_map<Id, std::string> replacements;
        std::unordered_map<Id, std::string> capture;
        std::unordered_map<const Node*, std::string> parameters;
        std::unordered_map<Id, std::string> bindings;
    };

    void bind(const InlineSite& site, Substitution& values, std::span<const Id> consumed = {});
    std::string render(Id id, Substitution& values);
    std::string operand(Id id, std::size_t index, Substitution& values);
    bool
    collect(Id id, const Ids& members, Leaves& leaves, Alternative& result, Substitution& values);
    void reassociate(
        const Ids& members,
        Families& out,
        const Edit* selected,
        const rewrites::ProductOrders* orders
    );
    bool matrix(const Term& term) const;
    ChainOrders edge_choice(Id root, Id child, const Leaves& leaves, Saving& saving) const;
    void dynamic(Families& out);
};

void
Body::expand(const InlineSite& site) {
    const auto* call = ctx_.node(original_.at(site.call)->location, "Call");
    if (!call)
        return;
    const auto args = call->children("args");
    std::unordered_map<Id, Id> values;
    std::unordered_map<Id, const Node*> formal;
    for (std::size_t i = 0; i < site.arguments.size(); ++i) {
        const auto [parameter, operand] = site.arguments[i];
        values[parameter] = operand;
        formal[parameter] = args[i];
    }
    for (const auto& [old, id] : site.results)
        values[old] = id;
    for (const Term& term : ctx_.function(site.target)->terms) {
        if (term.op == "argument" || term.op == "return")
            continue;
        Definition def{&term, &site, {}, operands(ctx_.node(term.location), term)};
        for (Id input : term.inputs) {
            if (formal.contains(input) && def.inputs.size() < def.uses.size())
                def.uses[def.inputs.size()] = formal.at(input);
            def.inputs.push_back(values.at(input));
        }
        definitions_.insert_or_assign(values.at(term.id), std::move(def));
    }
}

const Node*
Body::occurrence(Id parent, std::size_t index) {
    Definition& def = definitions_.at(parent);
    if (def.uses.empty())
        def.uses = operands(ctx_.node(def.term->location), *def.term);
    return index < def.uses.size() ? def.uses[index] : nullptr;
}

const Node*
Body::anchor(Id id) const {
    const Definition& def = definitions_.at(id);
    return ctx_.node(def.site ? original_.at(def.site->call)->location : def.term->location);
}

bool
Body::stable(const Node& name, std::size_t begin, std::size_t end) {
    if (names_.empty())
        if (const Node* fn = ctx_.node(source_.location))
            index_names(*fn, names_);
    for (const Node* use : names_[name.text("id")]) {
        if (use->child("ctx")->kind == "Load")
            continue;
        // In x = x @ weight the Store occurs *after* reading the RHS,
        // although the target precedes it in source order.
        const auto* stmt = ctx_.parent(use);
        const auto position = assigned(stmt) == use ? stmt->location.end : use->location.begin;
        if (begin < position && position <= end)
            return false;
    }
    return true;
}

bool
Body::single_load(
    const Node& name,
    const Node* expected,
    const std::unordered_set<const Node*>& removed
) {
    if (names_.empty())
        if (const Node* fn = ctx_.node(source_.location))
            index_names(*fn, names_);
    const auto* stmt = ctx_.parent(&name);
    auto stop = source_.location.end;
    if (expected) {
        // A straight-line consumer can replace this same local. Later
        // loads then belong to the result, not the private intermediate.
        const Node* consumer = expected;
        while (consumer && ctx_.parent(consumer) != ctx_.parent(stmt))
            consumer = ctx_.parent(consumer);
        const auto* target = assigned(consumer);
        if (target && target->kind == "Name" && target->text("id") == name.text("id"))
            stop = consumer->location.end;
    }
    for (const Node* use : names_[name.text("id")]) {
        if (use->location.begin < stmt->location.end
            || use->location.begin >= stop
            || use == expected
            || use->child("ctx")->kind == "Store")
            continue;
        const Node* parent = use;
        while (parent && !removed.contains(parent))
            parent = ctx_.parent(parent);
        if (!parent)
            return false;
    }
    return true;
}

void
Body::erase(const Edit& change, Families& out) {
    // Visit consumers first. The deletions are a single offer, since
    // keeping a consumer after deleting its binding would introduce a
    // reference to an unbound name.
    Alternative alt{"elide"};
    std::unordered_set<const Node*> removed;
    Ids origins;
    SourceSpan anchor;
    for (auto cursor = change.before.rbegin(); cursor != change.before.rend(); ++cursor) {
        const Id id = *cursor;
        const auto it = original_.find(id);
        if (it == original_.end() || !tensor_expression(*it->second))
            continue;
        const Node* value = ctx_.node(it->second->location);
        const Node* stmt = value ? ctx_.parent(value) : nullptr;
        if (!stmt || stmt->child("value") != value)
            continue;
        if (stmt->kind != "Expr") {
            const Node* name = assigned(stmt);
            if (!name || name->kind != "Name" || !single_load(*name, nullptr, removed))
                continue;
        }
        // A dead outer tensor op can still contain a live RNG draw or call.
        if (std::ranges::any_of(source_.terms, [&](const Term& child) {
                return child.effect != Effect::Pure && contains(value->location, child.location);
            }))
            continue;
        removed.insert(stmt);
        for (const Term& term : source_.terms)
            if (contains(value->location, term.location) && ctx_.function(term.target))
                alt.absorbed_calls.push_back(term.id);
        anchor = stmt->location;
        origins.push_back(id);
        alt.edits.push_back(syntax::remove(ctx_, *stmt));
    }
    if (origins.empty())
        return;
    alt.reason = "Unused pure tensor expressions";
    alt.gain = static_cast<double>(origins.size());
    out.push_back({"erase", source_.symbol, anchor, {std::move(alt)}, {}, std::move(origins)});
}

std::string
Body::operand(Id id, std::size_t index, Substitution& values) {
    const auto& def = definitions_.at(id);
    const auto input = def.inputs[index];
    if (def.site && definitions_.at(input).site == def.site)
        return render(input, values);
    const auto* use = occurrence(id, index);
    if (const auto it = values.parameters.find(use); it != values.parameters.end())
        return it->second;
    return expression(ctx_, use);
}

void
Body::bind(const InlineSite& site, Substitution& values, std::span<const Id> consumed) {
    auto [slot, fresh] = values.bindings.try_emplace(site.call);
    if (!fresh)
        return;
    // Expanded matrix factors already account for absorbed actuals. Binding
    // one again would evaluate the very product the optimizer removed.
    const auto args = anchor(site.call)->children("args");
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto* arg = args[i];
        const Id id = site.arguments[i].second;
        if (arg->kind == "Name"
            || arg->kind == "Constant"
            || std::ranges::find(consumed, id) != consumed.end())
            continue;
        const auto& term = *original_.at(id);
        if (uses_[id] == 1
            && (term.op == "parameter" || term.op == "member")
            && term.effect == Effect::Pure)
            continue;
        // A formal may be used twice, out of order or not at all. Bind
        // complex actuals once in Python's original evaluation order.
        std::string local = prefix_ + "arg_" + std::to_string(arg->location.begin);
        values.parameters.emplace(arg, local);
        slot->second += "(" + local + " := " + expression(ctx_, arg) + "), ";
    }
}

std::string
Body::render(Id id, Substitution& values) {
    if (const auto it = values.replacements.find(id); it != values.replacements.end())
        return it->second;
    const auto& def = definitions_.at(id);
    const auto* site = def.site;
    const auto* node = ctx_.node(def.term->location);
    if (!node)
        return {};
    std::string result;
    if (!site)
        result = expression(ctx_, node);
    else {
        if (site->call == id)
            bind(*site, values);
        const auto syntax = operands(node, *def.term);
        if (syntax.size() != def.inputs.size())
            return {};
        std::vector<TextEdit> edits;
        for (std::size_t i = 0; i < syntax.size(); ++i) {
            if (!syntax[i])
                return {};
            edits.push_back({syntax[i]->location, operand(id, i, values)});
        }
        if (node->kind == "Call" && def.term->target.starts_with("torch.")) {
            // A helper's imports may be private to its defining module.
            const auto* callee = node->child("func");
            edits.push_back(
                {callee->location,
                 ctx_.torch_alias(source_.location.file) + def.term->target.substr(5)}
            );
        }
        result = splice(ctx_, node->location, std::move(edits));
        if (result.empty())
            return {};
        if (site->call == id && !values.bindings.at(id).empty())
            result = "(" + values.bindings.at(id) + result + ")[-1]";
        else if (node->kind != "Call" && node->kind != "Constant")
            result = "(" + result + ")";
        if (site->call != id && uses_[id] > 1)
            values.capture.try_emplace(id, prefix_ + "term_" + std::to_string(id));
    }
    if (const auto it = values.capture.find(id); it != values.capture.end()) {
        values.replacements[id] = it->second;
        return "(" + it->second + " := " + result + ")";
    }
    return result;
}

void
Body::reuse(Id target, const Ids& duplicates, Families& out) {
    if (!tensor_expression(*definitions_.at(target).term))
        return;
    const Node* first = anchor(target);
    if (!first)
        return;
    const auto root = [&](Id id) {
        const auto* site = definitions_.at(id).site;
        return site ? site->call : id;
    };
    const Node* stmt = ctx_.parent(first);
    const Node* binding = assigned(stmt);
    const bool named =
        root(target) == target
        && binding
        && binding->kind == "Name"
        && stmt->child("value") == first
        && std::ranges::all_of(duplicates, [&](Id id) {
               const auto* use = anchor(id);
               return use && stable(*binding, first->location.end, use->location.begin);
           });
    const std::string name = named ? std::string(ctx_.text(binding->location))
                                   : prefix_ + "value_" + std::to_string(target);
    Substitution values;
    std::set<Id> roots;
    if (!named) {
        values.capture[target] = name;
        roots.insert(root(target));
    }
    for (Id id : duplicates) {
        values.replacements[id] = name;
        roots.insert(root(id));
    }
    Alternative alt{"shared"};
    // Nested CSEs compete for the same source span. Sharing sin(relu(x))
    // also removes a relu launch; sharing just relu(x) retains both sins.
    alt.gain = 0;
    for (Id id : duplicates) {
        const auto span = definitions_.at(id).term->location;
        const auto count = std::ranges::count_if(source_.terms, [&](const Term& term) {
            return contains(span, term.location) && tensor_expression(term);
        });
        alt.gain += std::max(1., static_cast<double>(count));
    }
    alt.reason = "Reuse the dominating value in the same effect epoch";
    for (const Id id : roots) {
        const auto* origin = anchor(id);
        std::string replacement = render(id, values);
        if (!origin || replacement.empty())
            return;
        if (const auto* site = definitions_.at(id).site)
            alt.absorbed_calls.push_back(site->call);
        alt.edits.push_back({origin->location, std::move(replacement)});
    }
    if (!named && !values.replacements.contains(target))
        return;
    Ids origins{target};
    origins.insert(origins.end(), duplicates.begin(), duplicates.end());
    out.push_back(
        {"reuse", source_.symbol, first->location, {std::move(alt)}, {}, std::move(origins)}
    );
}

void
Body::inline_call(const InlineSite& site, Families& out) {
    const auto* call = anchor(site.call);
    if (!call)
        return;
    Substitution values;
    std::string value = render(site.call, values);
    if (value.empty() || value == ctx_.text(call->location))
        return;
    Alternative alt{"expanded", {{call->location, std::move(value)}}};
    alt.gain = 0.1;
    alt.reason = "Expose a pure tensor helper to its caller's fusion region";
    alt.absorbed_calls.push_back(site.call);
    out.push_back({"inline", source_.symbol, call->location, {std::move(alt)}, {}, {site.call}});
}

// A chain may span local assignments, not just nested calls. Remove a
// private binding only if its operands can still be read at the new use.
// Otherwise the same statement saves the operands rather than their product.
bool
Body::collect(
    Id id,
    const Ids& members,
    Leaves& leaves,
    Alternative& result,
    Substitution& values
) {
    const auto& def = definitions_.at(id);
    const Node* outer = anchor(id);
    if (!outer || def.inputs.size() != 2)
        return false;
    const auto initial = leaves.size();
    if (def.site)
        bind(*def.site, values, members);
    for (std::size_t i = 0; i < 2; ++i) {
        const Id child = def.inputs[i];
        const Node* use = occurrence(id, i);
        if (!use)
            return false;
        if (std::ranges::find(members, child) == members.end()) {
            std::string value = operand(id, i, values);
            if (value.empty())
                return false;
            leaves.push_back({child, std::move(value), id});
            continue;
        }
        const auto start = leaves.size();
        if (!collect(child, members, leaves, result, values))
            return false;
        const Node* inner = anchor(child);
        if (contains(outer->location, inner->location))
            continue;
        const Node* stmt = ctx_.parent(inner);
        const Node* target = assigned(stmt);
        if (!target
            || target->kind != "Name"
            || stmt->child("value") != inner
            || use->kind != "Name"
            || use->text("id") != target->text("id")
            || !single_load(*target, use))
            return false;
        std::map<std::string_view, std::vector<const Node*>> names;
        index_names(*inner, names);
        const bool movable =
            std::ranges::all_of(
                names,
                [&](const auto& pair) {
                    return stable(*pair.second.front(), inner->location.end, use->location.begin);
                }
            )
            && std::ranges::none_of(source_.terms, [&](const Term& term) {
                   return term.effect != Effect::Pure && contains(inner->location, term.location);
               });
        if (movable)
            result.edits.push_back(syntax::remove(ctx_, *stmt));
        else {
            std::string tuple = "(";
            for (std::size_t j = start; j < leaves.size(); ++j) {
                if (j != start)
                    tuple += ", ";
                tuple += leaves[j].spelling;
                leaves[j].spelling = expression(ctx_, use) + "[" + std::to_string(j - start) + "]";
            }
            result.edits.push_back({inner->location, tuple + ")"});
        }
    }
    if (def.site && def.site->call == id && !values.bindings.at(id).empty()) {
        auto& first = leaves[initial].spelling;
        first = "(" + values.bindings.at(id) + first + ")[-1]";
    }
    return true;
}

std::string
multiply(std::string_view function, const std::string& lhs, const std::string& rhs) {
    if (function.empty())
        return "(" + lhs + " @ " + rhs + ")";
    return std::string(function) + "(" + lhs + ", " + rhs + ")";
}

void
Body::reassociate(
    const Ids& members,
    Families& out,
    const Edit* selected,
    const rewrites::ProductOrders* orders
) {
    const Id root = members.front();
    const auto& def = definitions_.at(root);
    const Node* origin = anchor(root);
    Alternative common{"product_tree"};
    Leaves leaves;
    Substitution values;
    if (!origin || !collect(root, members, leaves, common, values))
        return;
    std::string function;
    if (!def.site
        && origin->kind == "Call"
        && (def.term->target == "torch.matmul"
            || ((def.term->target == "torch.mm" || def.term->target == "torch.bmm")
                && std::ranges::all_of(members, [&](Id id) {
                       return definitions_.at(id).term->target == def.term->target;
                   }))))
        function = ctx_.text(origin->child("func")->location);

    // Every tree contracts the same ordered occurrences (including aliases).
    // Source captures and removals are shared. Only the product slots differ.
    Family family{"reassociate", source_.symbol, origin->location, {}, {}, members};
    for (const Id id : members)
        if (const auto* site = definitions_.at(id).site)
            common.absorbed_calls.push_back(site->call);
    const auto append = [&](const std::vector<compiler::Edge>& steps,
                            const Saving& saving,
                            const machine::Variant* extra) {
        if (steps.empty() || leaves.size() != steps.size() + 1)
            return;
        std::vector<std::string> slots;
        slots.reserve(leaves.size() + steps.size());
        for (const auto& leaf : leaves)
            slots.push_back(leaf.spelling);
        for (const auto& [left, right] : steps)
            slots.push_back(multiply(function, slots.at(left), slots.at(right)));
        std::string replacement = std::move(slots.back());
        if (def.site && def.site->call != root) {
            Substitution bindings = values;
            bindings.replacements[root] = std::move(replacement);
            replacement = render(def.site->call, bindings);
        }
        if (replacement.empty())
            return;
        Alternative& alt = family.alternatives.emplace_back(common);
        if (extra)
            alt.name += "." + extra->name;
        alt.edits.push_back({origin->location, std::move(replacement)});
        alt.reason = extra ? "Trade product latency for temporary storage"
                           : "Materialize the ordered matrix tree selected by tensor SSA";
        alt.gain = saving.gain(ctx_.target);
        saving.publish(family);
        // Only the local winner has materialized SSA tensor IDs and shapes.
        // GPU epilogue fusion consumes this spelling and the first offer.
        if (!extra && (!def.site || def.site->call == root)) {
            const auto [left, right] = steps.back();
            family.product = Product{root, std::move(slots[left]), std::move(slots[right])};
        }
    };
    if (selected) {
        Saving saving;
        saving.add(ssa_, *selected);
        append(selected->products, saving, nullptr);
        if (family.alternatives.empty())
            return;
    }
    if (orders) {
        const auto& decision = ssa_.decisions.at(orders->decision);
        const auto& base = decision.variants.front();
        const auto rank = [](const machine::Variant& v) {
            return std::tuple{v.cost.work, v.cost.bytes, v.cost.launches};
        };
        // The global portfolio may need a lower peak than the local query.
        // Preserve the comparison domain if it does: unknown timings rank
        // below paired ones. A modeled win below the requested margin can
        // buy storage but cannot reopen a rejected latency-only rewrite.
        const auto prioritize = [&](const machine::Variant& candidate, Alternative& alt) {
            if (!base.score_us || !ctx_.target)
                return;
            if (!candidate.score_us) {
                const double unit = ctx_.target->launch_us > 0 ? ctx_.target->launch_us : 1.;
                double loss = 0., ordinal = 1.;
                for (const auto& other : decision.variants) {
                    if (other.score_us)
                        loss = std::max(loss, (*other.score_us - *base.score_us) / unit);
                    else if (other.legal && rank(other) < rank(candidate))
                        ++ordinal;
                }
                alt.gain = -loss - ordinal;
            } else if (
                ctx_.target->objective == machine::Objective::Latency
                && !(base.measured_us && candidate.measured_us)
                && *candidate.score_us <= *base.score_us
                && *candidate.score_us >= *base.score_us * (1. - ctx_.target->minimum_gain)
            ) {
                const double gain = (*base.score_us - *candidate.score_us) / *base.score_us;
                alt.gain = -(1. + ctx_.target->minimum_gain - gain);
            }
        };
        if (selected)
            prioritize(decision.variants.at(decision.selected), family.alternatives.front());
        for (std::size_t i = 1; i < decision.variants.size(); ++i) {
            const auto& candidate = decision.variants[i];
            if (i == decision.selected || !candidate.legal)
                continue;
            Saving saving;
            saving.before = base.cost.work;
            saving.after = candidate.cost.work;
            saving.observe(decision, i);
            const auto prior = family.alternatives.size();
            append(orders->plans.at(i).steps, saving, &candidate);
            if (family.alternatives.size() != prior)
                prioritize(candidate, family.alternatives.back());
        }
    }
    if (family.alternatives.empty())
        return;
    occupied_.insert(members.begin(), members.end());
    out.push_back(std::move(family));
}

std::optional<std::size_t>
axis_size(std::string_view extent) {
    std::size_t n{};
    const char* end = extent.data() + extent.size();
    const auto [p, ec] = std::from_chars(extent.data(), end, n);
    return p == end && ec == std::errc{} ? std::optional{n} : std::nullopt;
}

bool
concrete(const semantics::ValueType& type) {
    return type.shape
           && type.shape->size() >= 2
           && std::ranges::all_of(*type.shape, [](const auto& axis) {
                  return axis_size(axis).has_value();
              });
}

bool
Body::matrix(const Term& term) const {
    if (product(term))
        return true;
    // Unknown dimensions can leave a pure product helper unexpanded in
    // static SSA. It is still an ordered product in a shape-only query.
    if (term.op != "call" || term.inputs.size() != 2 || !term.attributes.empty())
        return false;
    const auto* fn = ctx_.function(term.target);
    if (!fn
        || !fn->owner.empty()
        || fn->terms.size() != 4
        || fn->attributes.contains("decorated")
        || fn->attributes.contains("async"))
        return false;
    const auto& t = fn->terms;
    return t[0].op == "argument"
           && t[1].op == "argument"
           && product(t[2])
           && t[2].inputs == Ids{t[0].id, t[1].id}
           && t[3].op == "return"
           && t[3].inputs == Ids{t[2].id};
}

// A joined axis can be symbolic although each direct caller supplied
// concrete dimensions. Ask the same SSA planner for each set of facts.
// One common answer needs no runtime dispatcher or cloned definition.
ChainOrders
Body::edge_choice(Id root, Id child, const Leaves& leaves, Saving& saving) const {
    ChainOrders orders;
    bool varies = false;
    semantics::Function projection;
    const auto price = [&](const Invocation* call) {
        std::map<Id, semantics::ValueType> types;
        if (call)
            types = semantics::edge_types(*call->summary, *call->edge);
        for (const auto& leaf : leaves) {
            const auto& term = *definitions_.at(leaf.id).term;
            auto& type = types.try_emplace(leaf.id, term.type).first->second;
            if (concrete(type))
                continue;
            // Different ranks have no common symbolic axis to substitute.
            // The edge still carries each actual argument's full shape.
            if (call && term.op == "argument" && term.attributes.contains("name")) {
                const auto& inputs = call->edge->inputs;
                if (const auto arg = inputs.find(term.attributes.at("name")); arg != inputs.end())
                    type = arg->second;
            }
            // A lexical guard may establish a shape only inside this block.
            if (facts_ && !concrete(type)) {
                const auto* use = facts_->refinements.at_use(leaf.user, leaf.id);
                if (use)
                    type = use->type;
            }
            if (!concrete(type)) {
                varies = true;
                return;
            }
        }
        if (projection.terms.empty()) {
            projection = source_;
            // The same positional product helpers accepted by matrix() are
            // known to be pure; retain their original result and operand IDs.
            for (auto& term : projection.terms)
                if (term.op == "call" && matrix(term)) {
                    term.op = "matmul";
                    term.effect = Effect::Pure;
                }
        }
        for (auto& term : projection.terms) {
            auto& type = types.try_emplace(term.id, term.type).first->second;
            if ((term.id == child || term.id == root) && !concrete(type)) {
                const std::array<semantics::TensorFacts, 2> inputs{
                    semantics::TensorFacts{types.at(term.inputs[0])},
                    semantics::TensorFacts{types.at(term.inputs[1])}
                };
                // A previous edge's result is not a declared shape.
                type.shape = semantics::infer_tensor(Term{.op = term.op}, inputs).type.shape;
            }
            term.type = type;
        }
        const auto body = tensor_ir::optimize_function(projection, ctx_.policy, ctx_.target);
        const auto selected = std::ranges::find_if(body.edits, [&](const Edit& edit) {
            return edit.action == Action::Reassociate
                   && edit.before.size() == 2
                   && edit.before.front() == root;
        });
        const bool changed = selected != body.edits.end();
        if (changed) {
            saving.add(body, *selected, call ? call->count : 1);
            // Preserve each batch prefix; different broadcasts can have
            // the same GEMM dimensions but opposite preferred associations.
            std::string key;
            for (const auto& leaf : leaves) {
                key += key.empty() ? "((" : ", (";
                bool first = true;
                for (const auto& axis : *types.at(leaf.id).shape)
                    key += (std::exchange(first, false) ? "" : ", ")
                           + std::to_string(*axis_size(axis));
                key += ")";
            }
            key += ")";
            orders.alternatives.insert(std::move(key));
        }
        if (orders.common && *orders.common != changed)
            varies = true;
        orders.common = changed;
    };
    const auto calls = ctx_.invocations(source_.symbol);
    if (calls.empty())
        price(nullptr);
    for (const auto& site : calls)
        price(&site);
    if (varies)
        orders.common.reset();
    return orders;
}

void
Body::dynamic(Families& out) {
    if (!rewrites::admit(rewrites::Rule::Reassociate, ctx_.policy).apply)
        return;
    for (const auto& block : ssa_.blocks) {
        std::unordered_set<Id> private_products;
        for (const auto& inst : block.instructions) {
            const Term& t = inst.term;
            if (!matrix(t)) {
                if (t.effect != Effect::Pure || !t.dependencies.empty())
                    private_products.clear();
                continue;
            }
            if (occupied_.contains(t.id)
                || !original_.contains(t.id)
                || original_.at(t.id)->inputs != t.inputs)
                continue;
            const bool left = private_products.contains(t.inputs[0]);
            const bool right = private_products.contains(t.inputs[1]);
            if (uses_[t.id] == 1 && std::ranges::find(block.outputs, t.id) == block.outputs.end())
                private_products.insert(t.id);
            if (left == right)
                continue;
            const Id child = t.inputs[left ? 0 : 1];
            // Static decisions already compare all legal splits, including
            // the reference. Never run a second search against a priced site.
            const std::string site = source_.symbol + ":" + std::to_string(t.id);
            if (std::ranges::any_of(ssa_.decisions, [&](const auto& d) {
                    return d.site == site || d.site.starts_with(site + '@');
                }))
                continue;
            // A reference arm should time the original expression, not a
            // shape dispatcher whose every branch returns that expression.
            if (ctx_.target) {
                const auto& choices = ctx_.target->choices;
                const auto general = choices.find(site);
                if (general != choices.end() && general->second == "original") {
                    const std::string prefix = site + '@';
                    const auto shape = choices.lower_bound(prefix);
                    if (shape == choices.end() || !shape->first.starts_with(prefix))
                        continue;
                }
            }
            Alternative alt{"shape_dispatch"};
            const Ids members{t.id, child};
            Leaves factors;
            Substitution values;
            if (!collect(t.id, members, factors, alt, values) || factors.size() != 3)
                continue;
            // Both the chosen tree and its miss path spell the products
            // directly. Pure product helpers disappear on either path.
            for (const Id member : members)
                if (definitions_.at(member).term->op == "call")
                    alt.absorbed_calls.push_back(member);
            const auto& inner = *definitions_.at(child).term;
            const bool mm = t.target == "torch.mm" && inner.target == "torch.mm";
            const bool bmm = t.target == "torch.bmm" && inner.target == "torch.bmm";
            bool symbolic = false, eligible = true, matrices = true;
            for (const auto& leaf : factors) {
                const auto& type = definitions_.at(leaf.id).term->type;
                const auto* known =
                    facts_ ? facts_->invariants.at_use(leaf.user, leaf.id) : nullptr;
                matrices &= known && known->rank == 2;
                if (known && known->rank)
                    eligible &= *known->rank >= 2;
                symbolic |= !concrete(type);
                eligible &= !type.layout.contains("sparse");
                if (type.shape) {
                    const auto rank = type.shape->size();
                    eligible &= mm ? rank == 2 : bmm ? rank == 3 : rank >= 2;
                }
            }
            if (!symbolic || !eligible)
                continue;
            Saving saving;
            const auto orders = edge_choice(t.id, child, factors, saving);
            auto choice = orders.common;
            const Dispatch dispatch = ctx_.settings.dispatch;
            std::optional<std::string> predicate;
            if (!choice && orders.alternatives.empty() && dispatch != Dispatch::Adaptive) {
                predicate = machine::chain_predicate(ctx_.target, site, ctx_.policy, left);
                if (predicate && predicate->empty())
                    continue;
                if (predicate == "True" && (mm || bmm || matrices))
                    choice = true;
            }
            if (choice == false || (!choice && dispatch == Dispatch::Static))
                continue;
            const auto span = original_.at(t.id)->location;
            std::string function;
            if (mm || bmm || t.target == "torch.matmul")
                function = choice ? ctx_.text(anchor(t.id)->child("func")->location)
                                  : ctx_.torch_alias(span.file) + t.target.substr(5);
            const auto emit =
                [&](bool assoc, const std::string& a, const std::string& b, const std::string& c) {
                    return assoc ? multiply(function, multiply(function, a, b), c)
                                 : multiply(function, a, multiply(function, b, c));
                };
            const auto& a = factors[0].spelling;
            const auto& b = factors[1].spelling;
            const auto& c = factors[2].spelling;
            alt.gain = saving.gain(ctx_.target);
            if (choice) {
                alt.name = "product_tree";
                alt.edits.push_back({span, emit(!left, a, b, c)});
                alt.reason = "A single matrix tree covers the operand domain";
            } else if (dispatch == Dispatch::Multiversion && !orders.alternatives.empty()) {
                const std::string name = prefix_ + "chain_" + std::to_string(span.begin);
                std::string code = "def "
                                   + name
                                   + "(a, b, c):\n"
                                     "    if (a.shape, b.shape, c.shape) ";
                if (orders.alternatives.size() == 1) {
                    code += "== " + *orders.alternatives.begin();
                } else {
                    // CPython folds membership in a constant set into a
                    // frozenset lookup, with no table construction per call.
                    code += "in {\n";
                    for (const auto& key : orders.alternatives)
                        code += "        " + key + ",\n";
                    code += "    }";
                }
                code += ":\n        return "
                        + emit(!left, "a", "b", "c")
                        + "\n    return "
                        + emit(left, "a", "b", "c")
                        + "\n";
                alt.helpers.push_back({span.file, name, std::move(code)});
                alt.edits.push_back({span, name + "(" + a + ", " + b + ", " + c + ")"});
                alt.reason = "Select a precomputed product tree by linked operand shapes";
            } else {
                if (saving.before == 0.)
                    alt.gain = 1.5;
                // The deployment writer interns helpers by file and name.
                // All unprofiled triples share the machine query, including
                // opposite source associations and different operators.
                std::string domain = prefix_ + "chain";
                if (machine::chain_has_profile(ctx_.target, site))
                    domain += "_" + std::to_string(span.begin);
                const std::string selector = domain + "_left";
                if (!predicate)
                    alt.helpers.push_back(
                        {span.file, selector, machine::chain_dispatch(selector, ctx_.target, site)}
                    );
                const std::string name = domain
                                         + (matrices && !mm ? "_2d" : "")
                                         + (mm                 ? "_mm"
                                            : bmm              ? "_bmm"
                                            : function.empty() ? "_at"
                                                               : "_matmul")
                                         + (left ? "_lr" : "_rl");
                std::string code = "def " + name + "(a, b, c):\n";
                const std::string original = emit(left, "a", "b", "c");
                // Shared weights collapse leading dimensions into GEMM
                // rows. Distinct per-batch weights increase the batch
                // count instead; conflating these changes the best tree.
                if (!mm && !bmm && !matrices) {
                    code += "    if a.ndim < 2 or b.ndim < 2 or c.ndim < 2:\n"
                            "        return "
                            + original
                            + "\n";
                    if (predicate == "True")
                        code += "    if not (b.ndim == c.ndim == 2 or "
                                "a.shape[:-2] == b.shape[:-2] == c.shape[:-2]):\n";
                    else
                        code += "    m, batch = a.shape[-2], 1\n"
                                "    for extent in a.shape[:-2]:\n"
                                "        batch *= extent\n"
                                "    if b.ndim == c.ndim == 2:\n"
                                "        m, batch = m * batch, 1\n"
                                "    elif a.shape[:-2] != b.shape[:-2] or a.shape[:-2] != "
                                "c.shape[:-2]:\n";
                    code += "        return " + original + "\n";
                }
                if (predicate == "True") {
                    code += "    return " + emit(!left, "a", "b", "c") + "\n";
                } else {
                    if (mm || bmm || matrices)
                        code += bmm ? "    m, batch = a.shape[-2], a.shape[0]\n"
                                    : "    m, batch = a.shape[-2], 1\n";
                    code += "    k, n, p = a.shape[-1], b.shape[-1], c.shape[-1]\n";
                    const std::string test = predicate ? *predicate
                                                       : (left ? "not " : "")
                                                             + selector
                                                             + "(m, k, n, p, "
                                                             + (left ? "True" : "False")
                                                             + ", batch)";
                    code += "    if "
                            + test
                            + ":\n        return "
                            + emit(!left, "a", "b", "c")
                            + "\n    return "
                            + original
                            + "\n";
                }
                alt.helpers.push_back({span.file, name, std::move(code)});
                alt.edits.push_back({span, name + "(" + a + ", " + b + ", " + c + ")"});
                alt.reason = "Select the matrix association from varying operand shapes";
            }
            out.push_back(
                {choice ? "reassociate" : "dynamic_reassociate",
                 source_.symbol,
                 span,
                 {std::move(alt)},
                 {},
                 members}
            );
            if (choice) {
                saving.publish(out.back());
                out.back().product = left ? Product{t.id, a, multiply(function, b, c)}
                                          : Product{t.id, multiply(function, a, b), c};
            }
        }
    }
}

void
Body::propose(Families& out) {
    std::map<Id, Ids> reuse_groups;
    std::unordered_map<Id, const rewrites::ProductOrders*> orders;
    std::unordered_set<Id> optional_expansions;
    for (const auto& family : ssa_.product_orders) {
        if (ssa_.decisions.at(family.decision).selected)
            orders.emplace(family.members.front(), &family);
        else {
            // This helper was expanded to price an optional product tree.
            // Keeping the original must also keep the original helper call.
            for (const Id member : family.members)
                if (const auto* site = definitions_.at(member).site)
                    optional_expansions.insert(site->call);
            reassociate(family.members, out, nullptr, &family);
        }
    }
    for (const Edit& edit : ssa_.edits) {
        switch (edit.action) {
        case Action::Erase:
            erase(edit, out);
            break;
        case Action::Reuse:
            reuse_groups[edit.after.front()].push_back(edit.before.front());
            break;
        case Action::Reassociate: {
            const auto plan = orders.find(edit.before.front());
            reassociate(edit.before, out, &edit, plan == orders.end() ? nullptr : plan->second);
            break;
        }
        }
    }
    for (const auto& [target, duplicates] : reuse_groups)
        reuse(target, duplicates, out);
    for (const auto& site : ssa_.inlines)
        if (!optional_expansions.contains(site.call))
            inline_call(site, out);
    dynamic(out);
}

} // namespace

Families
ssa_source(const Context& ctx) {
    Families out;
    std::unordered_map<std::string_view, const semantics::Function*> functions;
    for (const auto& fn : ctx.linked.program.functions)
        functions.emplace(fn.symbol, &fn);
    std::unordered_map<std::string_view, const semantics::FunctionFacts*> facts;
    for (const auto& summary : ctx.linked.functions)
        facts.emplace(summary.symbol, &summary);
    for (const auto& ssa : ctx.optimized.functions) {
        const auto fn = functions.find(ssa.symbol);
        if (fn == functions.end()
            || !fn->second->location.known()
            || !ctx.node(fn->second->location))
            continue;
        const auto summary = facts.find(ssa.symbol);
        Body(ctx, *fn->second, ssa, summary == facts.end() ? nullptr : summary->second)
            .propose(out);
    }
    return out;
}

} // namespace proofline::transformation::deploy
