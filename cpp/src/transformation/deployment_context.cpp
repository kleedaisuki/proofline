#include "deployment_extent.hpp"
#include "deployment_profile.hpp"
#include "deployment_selection.hpp"
#include "proofline/transformation/deployment.hpp"

#include <algorithm>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

using Function = semantics::Function;
using Model = semantics::Model;
using Member = semantics::Member;

struct Multiplicity {
    std::size_t calls{1}, owners{1};
    bool exact{true};

    void
    repeat(std::size_t length) {
        if (!length || calls > std::numeric_limits<std::size_t>::max() / length) {
            exact = false;
            return;
        }
        calls *= length;
        owners *= length;
    }

    void
    add(const Multiplicity& other) {
        const auto limit = std::numeric_limits<std::size_t>::max();
        exact &= other.exact && calls <= limit - other.calls;
        calls += std::min(limit - calls, other.calls);
        owners += std::min(limit - owners, other.owners);
    }
};

// Linkage is in callee-first order. Count distinct static module slots in
// the opposite direction: a block repeated in a ModuleList owns a different
// derived tensor at each slot; two calls on the same slot share one.
using Invocations = std::unordered_map<std::string_view, std::vector<Invocation>>;
using Outgoing = std::unordered_map<std::string_view, std::vector<const semantics::CallEdge*>>;

Outgoing
outgoing_calls(const semantics::Linkage& link) {
    Outgoing outgoing;
    for (const auto& edge : link.calls)
        if (!edge.target.empty())
            outgoing[edge.caller].push_back(&edge);
    return outgoing;
}

Invocations
collect_invocations(const semantics::Linkage& link, const Outgoing& outgoing) {
    std::unordered_map<std::string_view, const semantics::FunctionFacts*> summaries;
    for (const auto& summary : link.functions)
        summaries.emplace(summary.symbol, &summary);

    Invocations result;
    std::unordered_map<std::string_view, Multiplicity> parents;
    for (const auto& fn : link.program.functions | std::views::reverse) {
        const auto calls = outgoing.find(fn.symbol);
        if (calls == outgoing.end())
            continue;
        const auto incoming = parents[fn.symbol];
        std::set<std::pair<std::string_view, std::string_view>> distinct;
        for (const auto* edge : calls->second) {
            if (edge->recursive)
                continue;
            Multiplicity slots = incoming;
            if (edge->receiver.ends_with("[*]")) {
                std::string_view container = edge->receiver;
                container.remove_suffix(3);
                container.remove_prefix(container.find('.') + 1);
                std::size_t count = 0;
                const auto model =
                    std::ranges::find(link.program.models, fn.owner, &semantics::Model::symbol);
                if (model != link.program.models.end()) {
                    const auto member =
                        std::ranges::find(model->members, container, &semantics::Member::name);
                    if (member != model->members.end() && member->attributes.contains("length"))
                        count = extent(member->attributes.at("length"));
                }
                slots.repeat(count);
            }
            // A second visit through the same module also executes every
            // child, but it does not allocate another child's snapshot.
            if (!distinct.emplace(edge->target, edge->receiver).second)
                slots.owners = 0;
            if (const auto target = summaries.find(edge->target); target != summaries.end())
                result[edge->target].push_back(
                    {edge, target->second, slots.calls, slots.owners, slots.exact}
                );
            parents.try_emplace(edge->target, Multiplicity{0, 0}).first->second.add(slots);
        }
    }
    // Preserve call-table order when accumulating floating-point costs.
    for (auto& [symbol, sites] : result)
        std::ranges::sort(sites, {}, &Invocation::edge);
    return result;
}

struct SpanHash {
    std::size_t
    operator()(SourceSpan key) const noexcept {
        return (key.file * 65537 + key.begin) * 131 + key.end;
    }
};

// Constructor and factory references need not appear on an execution
// edge. A selected forward may call a whole Sequential that was built
// from a loop-local alias. Follow identities, not matching leaf names.
class Closure {
public:
    Closure(const Context& context, std::unordered_set<std::string>& live)
        : context_(context),
          live_(live) {
        for (const auto& model : context.program.models)
            models_.emplace(model.symbol, &model);
        for (const auto& fn : context.index.functions)
            declarations_.emplace(fn.symbol, &fn);
    }

    void
    run() {
        for (const auto& fn : context_.linked.program.functions)
            add(fn.symbol);
        const bool all = context_.linked.roots.size() == context_.program.functions.size();
        if (all) {
            for (const auto& model : context_.program.models)
                live_.insert(model.symbol);
            return;
        }
        while (!pending_.empty()) {
            const std::string symbol = std::move(pending_.back());
            pending_.pop_back();
            if (const auto it = models_.find(symbol); it != models_.end()) {
                const Model& model = *it->second;
                state(symbol);
                if (!forward(symbol))
                    for (const auto& base : model.mro)
                        if (forward(base))
                            break;
            }
            if (const Function* fn = context_.function(symbol)) {
                state(fn->owner);
                for (const auto& term : fn->terms)
                    if (term.op == "call_module" || term.op == "call_method" || term.op == "call")
                        add(term.target);
            }
            if (const auto it = declarations_.find(symbol); it != declarations_.end()) {
                const auto& decl = *it->second;
                state(decl.owner);
                for (const auto* statement : decl.node->children("body"))
                    references(decl.file, statement);
            }
        }
        for (const auto& owner : states_)
            live_.emplace(owner);
    }

private:
    bool
    forward(const std::string& owner) {
        const std::string symbol = owner + ".forward";
        if (!declarations_.contains(symbol) && !context_.function(symbol))
            return false;
        add(symbol);
        return true;
    }

    // Inheriting state does not call an overridden forward. A direct
    // super().forward(...) edge, when present, reaches that body normally.
    void
    state(const std::string& owner) {
        const auto model = models_.find(owner);
        if (model == models_.end() || states_.contains(owner))
            return;
        const auto visit = [&](const Model& type) {
            if (!states_.insert(type.symbol).second)
                return;
            add(type.symbol + ".__init__");
            for (const auto& member : type.members)
                if (member.kind == "module")
                    add(member.target);
        };
        visit(*model->second);
        for (const auto& base : model->second->mro)
            if (const auto ancestor = models_.find(base); ancestor != models_.end())
                visit(*ancestor->second);
    }

    void
    add(const std::string& symbol) {
        if (!symbol.empty()
            && (models_.contains(symbol)
                || declarations_.contains(symbol)
                || context_.function(symbol))
            && live_.insert(symbol).second)
            pending_.push_back(symbol);
    }

    void
    references(std::size_t file, const Node* node) {
        if (!node
            || node->kind == "FunctionDef"
            || node->kind == "AsyncFunctionDef"
            || node->kind == "ClassDef")
            return;
        if ((node->kind == "Name" || node->kind == "Attribute") && node->location.known()) {
            const std::string target = context_.index.resolve(file, *node);
            if (!target.empty())
                add(target);
        }
        for (const auto& field : node->fields)
            for (const auto* child : field.children())
                references(file, child);
    }

    const Context& context_;
    std::unordered_set<std::string>& live_;
    std::unordered_map<std::string_view, const Model*> models_;
    std::unordered_set<std::string_view> states_;
    std::unordered_map<std::string_view, const semantics::python::FunctionDecl*> declarations_;
    std::vector<std::string> pending_;
};

} // namespace

void
detail::prune_absorbed(
    const Context& context,
    const Families& families,
    std::vector<Selection>& choices
) {
    const auto& link = context.linked;
    if (link.calls.empty() || link.roots.size() == link.program.functions.size())
        return;
    // Term IDs are local to a definition. The source cut records which
    // calls it replaces, rather than treating every nested operand as dead.
    std::unordered_map<std::string_view, std::unordered_set<Id>> absorbed;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto& family = families[i];
        const auto selected = choices[i].decision.selected;
        if (!selected)
            continue;
        const auto& calls = family.alternatives[selected - 1].absorbed_calls;
        if (!calls.empty())
            absorbed[family.symbol].insert(calls.begin(), calls.end());
    }
    if (absorbed.empty())
        return;

    Outgoing outgoing = outgoing_calls(link);
    for (const auto& [symbol, calls] : absorbed)
        std::erase_if(outgoing[symbol], [&](const auto* edge) {
            return calls.contains(edge->site);
        });

    // A site-specific experiment keeps that definition as an entry point.
    // A rule-wide preference still applies only to reachable uses.
    std::vector<std::string_view> work(link.roots.begin(), link.roots.end());
    if (context.target && !context.target->choices.empty())
        for (const auto& family : families)
            if (SourceProfile(*context.target, family).pinned_definition())
                work.push_back(family.symbol);
    std::unordered_set<std::string_view> live;
    while (!work.empty()) {
        const auto symbol = work.back();
        work.pop_back();
        if (!live.insert(symbol).second)
            continue;
        if (const auto it = outgoing.find(symbol); it != outgoing.end())
            for (const auto* edge : it->second)
                work.push_back(edge->target);
    }
    std::erase_if(outgoing, [&](const auto& pair) { return !live.contains(pair.first); });
    const auto invocations = collect_invocations(link, outgoing);
    // Include only definitions discovered by the linker. The source
    // closure also contains factories and constructors without call edges.
    std::unordered_map<std::string_view, std::size_t> counts;
    for (const auto& fn : link.program.functions) {
        auto& calls = counts[fn.symbol];
        if (!live.contains(fn.symbol))
            continue;
        if (const auto it = invocations.find(fn.symbol); it != invocations.end())
            for (const auto& site : it->second)
                calls += std::min(std::numeric_limits<std::size_t>::max() - calls, site.count);
        calls = std::max<std::size_t>(1, calls);
    }
    for (auto& choice : choices) {
        const auto it = counts.find(choice.symbol);
        if (it == counts.end())
            continue;
        choice.calls = it->second;
        if (choice.calls)
            continue;
        choice.decision.selected = 0;
        choice.reason = "All optimized calls absorbed by caller; retain Python body for fallback";
        choice.decision.reason = choice.reason;
    }
}

struct Context::Lookup {
    std::unordered_multimap<SourceSpan, const Node*, SpanHash> nodes;
    std::unordered_map<const Node*, const Node*> parents;
    std::unordered_map<std::string_view, const Function*> functions;
    std::unordered_map<std::string_view, const Model*> models;
    std::vector<std::string> prefixes;
    std::unordered_set<std::string> live;
    Invocations invocations;

    void
    visit(const Node& root) {
        // Reverse traversal keeps the most specific expression first when
        // a statement and its value have identical coordinates.
        std::vector<const Node*> stack{&root};
        while (!stack.empty()) {
            const Node* node = stack.back();
            stack.pop_back();
            if (node->location.known()) {
                nodes.emplace(node->location, node);
                if (node->decorator_prefix)
                    nodes.emplace(node->decorated(), node);
            }
            for (const auto& field : node->fields)
                for (const Node* child : field.children()) {
                    if (!child || (!child->location.known() && child->fields.empty()))
                        continue;
                    parents.emplace(child, node);
                    stack.push_back(child);
                }
        }
    }
};

Context::Context(
    std::span<const SourceFile> sources,
    const semantics::python::Index& symbols,
    const semantics::Program& original,
    const semantics::Linkage& facts,
    const tensor_ir::Module& module,
    const rewrites::RewritePolicy& numerics,
    const Settings& options,
    const machine::Target* machine
)
    : files(sources),
      index(symbols),
      program(original),
      linked(facts),
      optimized(module),
      policy(numerics),
      settings(options),
      target(machine),
      lookup_(std::make_shared<Lookup>()) {
    std::size_t count = 0;
    for (const auto& file : files)
        count += file.tree.size();
    lookup_->nodes.reserve(count);
    lookup_->parents.reserve(count);
    for (const auto& file : files) {
        if (file.tree.size())
            lookup_->visit(file.tree.root());
        std::string reserved = "_proofline_";
        for (std::size_t ordinal = 1; file.text.contains(reserved); ++ordinal)
            reserved = "_proofline" + std::to_string(ordinal) + "_";
        lookup_->prefixes.push_back(std::move(reserved));
    }
    for (const auto& fn : program.functions)
        lookup_->functions.emplace(fn.symbol, &fn);
    for (const auto& model : program.models)
        lookup_->models.emplace(model.symbol, &model);
    lookup_->invocations = collect_invocations(linked, outgoing_calls(linked));
    Closure(*this, lookup_->live).run();
}

std::string_view
Context::text(SourceSpan span) const {
    if (span.file >= files.size())
        return {};
    return files[span.file].slice(span);
}

const Node*
Context::node(SourceSpan span, std::string_view kind) const {
    const auto [first, end] = lookup_->nodes.equal_range(span);
    const Node* fallback = nullptr;
    for (auto it = first; it != end; ++it) {
        const Node* result = it->second;
        if (!kind.empty()) {
            if (kind == result->kind)
                return result;
        } else if (result->kind == "Module" || result->kind == "Expr") {
            fallback = result;
        } else {
            return result;
        }
    }
    return fallback;
}

const Node*
Context::parent(const Node* node) const {
    const auto it = lookup_->parents.find(node);
    return it == lookup_->parents.end() ? nullptr : it->second;
}

std::string
Context::indent(SourceSpan span) const {
    if (span.file >= files.size())
        return {};
    const std::string& source = files[span.file].text;
    const auto prefix = std::string_view(source).substr(0, span.begin);
    const std::size_t start = prefix.find_last_of("\r\n") + 1;
    const auto line = prefix.substr(start);
    return std::string(line.substr(0, line.find_first_not_of(" \t\f")));
}

std::string
Context::prefix(std::size_t file) const {
    return lookup_->prefixes.at(file);
}

std::string
Context::torch_alias(std::size_t file) const {
    return prefix(file) + "torch";
}

bool
Context::reachable(std::string_view symbol) const {
    return lookup_->live.contains(std::string(symbol));
}

std::span<const Invocation>
Context::invocations(std::string_view symbol) const {
    const auto it = lookup_->invocations.find(symbol);
    if (it == lookup_->invocations.end())
        return {};
    return it->second;
}

const Function*
Context::function(std::string_view symbol) const {
    const auto it = lookup_->functions.find(symbol);
    return it == lookup_->functions.end() ? nullptr : it->second;
}

const Member*
Context::member(std::string_view owner, std::string_view name) const {
    const auto search = [&](const Model* model) -> const Member* {
        const auto it = std::ranges::find(model->members, name, &Member::name);
        return it == model->members.end() ? nullptr : &*it;
    };
    const auto it = lookup_->models.find(owner);
    if (it == lookup_->models.end())
        return nullptr;
    if (const Member* member = search(it->second))
        return member;
    for (const auto& ancestor : it->second->mro) {
        const auto base = lookup_->models.find(ancestor);
        if (base != lookup_->models.end())
            if (const Member* member = search(base->second))
                return member;
    }
    return nullptr;
}

std::string_view
name(Backend backend) {
    switch (backend) {
    case Backend::Auto:
        return "auto";
    case Backend::Torch:
        return "torch";
    case Backend::Inductor:
        return "inductor";
    case Backend::Triton:
        return "triton";
    case Backend::Cuda:
        return "cuda";
    }
    throw std::invalid_argument("Unknown deployment backend");
}

std::string_view
name(Dispatch dispatch) {
    switch (dispatch) {
    case Dispatch::Static:
        return "static";
    case Dispatch::Multiversion:
        return "multiversion";
    case Dispatch::Adaptive:
        return "adaptive";
    }
    throw std::invalid_argument("Unknown deployment dispatch mode");
}

} // namespace proofline::transformation::deploy
