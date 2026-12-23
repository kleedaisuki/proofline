#include "train_regions.hpp"
#include "source_syntax.hpp"
#include "train_retention.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {
namespace {

using deploy::Alternative;
using deploy::Context;
using deploy::Node;
using semantics::Function;
using semantics::Id;
using semantics::SourceSpan;
using semantics::Term;
using semantics::ValueType;
using Names = std::unordered_set<std::string_view>;
namespace syntax = deploy::syntax;

// A cut may fall inside a nested Python expression. Only peel the first
// operand: later arguments stay on the original side of its evaluation.
struct Step {
    const Node* statement;
    const Node* value;
    const Node* inner;
    std::string_view target;
    std::vector<std::string_view> reads;
    std::vector<Id> terms;
};

bool
expression(const Node* node) {
    return node && (node->kind == "Call" || node->kind == "BinOp" || node->kind == "UnaryOp");
}

const Node*
leading(const Node& value) {
    if (value.kind == "Call") {
        const Node* callee = value.child("func");
        if (callee->kind == "Attribute" && expression(callee->child("value")))
            return callee->child("value");
        if (!callee->dotted().empty())
            return value.child("args");
    }
    return value.child(value.kind == "BinOp" ? "left" : "operand");
}

bool
reads(const Node& node, Step& step) {
    if (&node == step.inner)
        return true;
    if (node.kind == "Name")
        step.reads.push_back(node.text("id"));
    // Lifting a closure or a binding expression changes its lexical scope.
    if (node.kind == "Lambda"
        || node.kind == "NamedExpr"
        || node.kind == "GeneratorExp"
        || node.kind.ends_with("Comp")
        || node.kind == "Await"
        || node.kind.starts_with("Yield")
        || node.kind == "IfExp"
        || node.kind == "BoolOp")
        return false;
    const auto name = node.kind == "Name" ? node.text("id") : node.text("attr");
    if ((name.starts_with("__") && !name.ends_with("__"))
        || name == "__class__"
        || (node.kind == "Call" && node.child("func")->dotted() == "super" && !node.child("args")))
        return false; // These names depend on the class body or method frame.
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child && !reads(*child, step))
                return false;
    return true;
}

// Keep lexical use sites as well as SSA identities. An alias assignment, a
// tuple return or a use in a later Python branch may have no tensor operation.
struct Scope {
    Names locals;
    Names external;
    std::unordered_map<std::string_view, std::size_t> last;

    void
    visit(const Node& node) {
        if (node.kind == "Name") {
            const auto name = node.text("id");
            if (node.child("ctx")->kind == "Store")
                locals.insert(name);
            else
                last[name] = std::max(last[name], node.location.end);
        } else if (node.kind == "Global" || node.kind == "Nonlocal") {
            const auto names = node.strings("names");
            external.insert(names.begin(), names.end());
        } else if (node.kind == "alias") {
            const auto alias = node.text("asname");
            const auto name = node.text("name");
            locals.insert(alias.empty() ? name.substr(0, name.find('.')) : alias);
        }
        for (const auto& field : node.fields)
            for (const Node* child : field.children())
                if (child)
                    visit(*child);
    }
};

struct Source {
    std::string owner;
    std::vector<Step> steps;
    std::vector<std::size_t> cuts{0};

    // Pass the actual activation values to checkpoint, never a closure over
    // names which can be rebound by the remainder of forward.
    std::string
    lift(
        const Context& ctx,
        std::span<const Step> selected,
        const std::string& input,
        Alternative& out
    ) const {
        const SourceSpan start = selected.front().value->location;
        const std::string prefix = ctx.prefix(start.file);
        const std::string name = prefix
                                 + "replay_"
                                 + std::to_string(start.begin)
                                 + "_"
                                 + std::to_string(selected.back().value->location.end);
        std::string signature, arguments;
        const auto parameter = [&](std::string_view formal, std::string_view actual) {
            if (!signature.empty())
                signature += ", ";
            signature += formal;
            arguments += ", ";
            arguments += actual;
        };
        const std::string activation = prefix + "input";
        if (!input.empty())
            parameter(activation, input);
        Names bound;
        std::string body;
        const Node* inner = selected.front().inner;
        for (const Step& step : selected) {
            for (const auto read : step.reads)
                if (bound.insert(read).second)
                    parameter(read, read);
            const bool last = &step == &selected.back();
            if (!last && step.target.empty())
                continue;
            const SourceSpan value = step.value->location;
            const std::string rhs =
                inner ? syntax::splice(ctx, value, {{inner->location, activation}})
                      : std::string(ctx.text(value));
            body += last ? "    return " : "    " + std::string(step.target) + " = ";
            body += "(" + rhs + ")\n";
            if (!last)
                bound.insert(step.target);
            inner = nullptr;
        }
        out.helpers.push_back({start.file, name, "def " + name + "(" + signature + "):\n" + body});
        return prefix + "checkpoint(" + owner + ", " + name + arguments + ")";
    }

    void
    render(const Context& ctx, const Schedule& schedule, Alternative& out) const {
        // Adjacent checkpoint intervals can share a statement. Compose the
        // earlier call into the next input before publishing one source edit.
        const Step* previous = nullptr;
        std::string call;
        for (const Segment& segment : schedule.segments) {
            const std::size_t begin = cuts[segment.begin], end = cuts[segment.end];
            const Step& first = steps[begin];
            const Step& last = steps[end - 1];
            SourceSpan span = last.statement->location;
            span.begin = first.statement->location.begin;
            std::string input;
            if (previous && previous->statement == first.statement) {
                span.begin = out.edits.back().span.begin;
                out.edits.pop_back();
                input =
                    syntax::splice(ctx, first.inner->location, {{previous->value->location, call}});
            } else if (first.inner) {
                input = syntax::expression(ctx, first.inner);
            }
            call = lift(ctx, std::span(steps).subspan(begin, end - begin), input, out);
            out.edits.push_back(
                {span,
                 syntax::splice(ctx, last.statement->location, {{last.value->location, call}})}
            );
            previous = &last;
        }
    }
};

class Discovery {
public:
    Discovery(
        const Context& context,
        const Function& function,
        const OverwrittenInputs& overwritten,
        const std::unordered_set<Id>& claimed,
        const std::map<Id, ValueType>& actuals
    )
        : ctx(context),
          fn(function),
          overwritten(overwritten),
          claimed(claimed),
          actuals(actuals) {
        for (const Term& term : fn.terms)
            terms.emplace(term.id, &term);
        scope.locals.insert(fn.parameters.begin(), fn.parameters.end());
    }

    std::vector<Region>
    run(const Node& body) {
        scope.visit(body);
        std::vector<Step> run;
        for (const Node* statement : body.children("body")) {
            const auto start = run.size();
            if (!append(*statement, run)) {
                run.resize(start);
                partition(run);
                run.clear();
            }
        }
        partition(run);
        return std::move(regions);
    }

private:
    const Context& ctx;
    const Function& fn;
    const OverwrittenInputs& overwritten;
    const std::unordered_set<Id>& claimed;
    const std::map<Id, ValueType>& actuals;
    Scope scope;
    std::unordered_map<Id, const Term*> terms;
    std::vector<Region> regions;

    bool
    append(const Node& statement, std::vector<Step>& run) const {
        const Node* value = statement.child("value");
        const Node* target = syntax::assigned(&statement);
        if (!expression(value)
            || (target && scope.external.contains(target->text("id")))
            || (statement.kind != "Return" && (!target || target->kind != "Name")))
            return false;
        const auto begin = run.size();
        for (const Node* node = value; expression(node);) {
            const Node* inner = leading(*node);
            if (!expression(inner))
                inner = nullptr;
            Step step{&statement, node, inner};
            if (node == value && target)
                step.target = target->text("id");
            if (!reads(*node, step))
                return false;
            std::erase_if(step.reads, [&](std::string_view name) {
                return !scope.locals.contains(name);
            });
            for (const Term& term : fn.terms) {
                if (!syntax::contains(node->location, term.location)
                    || (inner && syntax::contains(inner->location, term.location)))
                    continue;
                // A Sequential already priced at its internal cuts must not
                // contribute a second, coarser tape in the expression pass.
                if (claimed.contains(term.id))
                    return false;
                step.terms.push_back(term.id);
            }
            if (step.terms.empty())
                return false;
            run.push_back(std::move(step));
            node = inner;
        }
        std::reverse(run.begin() + begin, run.end());
        return true;
    }

    ValueType
    input(std::span<const Id> members) const {
        const std::unordered_set<Id> internal(members.begin(), members.end());
        for (const Id id : members)
            for (const Id arg : terms.at(id)->inputs)
                if (!internal.contains(arg) && terms.contains(arg)) {
                    const auto it = actuals.find(arg);
                    const ValueType& type = it == actuals.end() ? terms.at(arg)->type : it->second;
                    if (type.shape)
                        return type;
                }
        return {};
    }

    void
    publish(Region& region, Source& source) {
        if (region.blocks.size() > 1) {
            region.anchor = source.steps.front().statement->location;
            region.anchor.end = source.steps.back().statement->location.end;
            source.owner = fn.parameters.front();
            region.render = [&context = ctx,
                             code = std::move(source)](const Schedule& schedule, Alternative& out) {
                code.render(context, schedule, out);
            };
            regions.push_back(std::move(region));
        }
        region = {};
        source = {};
    }

    void
    partition(std::span<const Step> steps) {
        if (steps.size() < 2)
            return;
        // A legal chain boundary exports exactly one activation. Merge a
        // branch and its join into a single block while other locals are live.
        const std::size_t n = steps.size();
        std::vector<std::size_t> last(n);
        std::unordered_map<std::string_view, std::size_t> bindings;
        for (std::size_t i = 0; i < n; ++i) {
            const Step& step = steps[i];
            last[i] = i;
            if (step.inner)
                last[i - 1] = i;
            for (const auto name : step.reads)
                if (const auto it = bindings.find(name); it != bindings.end())
                    last[it->second] = i;
            if (!step.target.empty())
                bindings[step.target] = i;
        }
        for (const auto& [name, index] : bindings)
            if (scope.last[name] > steps.back().statement->location.end)
                last[index] = n;

        Region region;
        Source source;
        std::size_t live_until = 0;
        ValueType previous;
        bool modified = false;
        std::vector<Id> members;
        for (std::size_t i = 0; i < n; ++i) {
            const Step& step = steps[i];
            source.steps.push_back(step);
            members.insert(members.end(), step.terms.begin(), step.terms.end());
            // Independent siblings can have different shapes. Delay the cut
            // until the next expression actually consumes our output.
            if (live_until > i
                || (last[i] > i + 1
                    && last[i] < n
                    && std::ranges::find(steps[i + 1].reads, step.target)
                           == steps[i + 1].reads.end())) {
                live_until = std::max(live_until, last[i]);
                continue;
            }
            const ValueType type = previous.shape ? previous : input(members);
            const auto summary = summarize(ctx, fn, members, type);
            if (summary) {
                region.blocks.push_back(summary->block);
                if (modified || std::ranges::any_of(members, [&](Id id) {
                        return overwritten.contains(id);
                    })) {
                    region.blocks.back().eligible = false;
                    modified = summary->block.aliases_input;
                }
                region.origins.insert(region.origins.end(), members.begin(), members.end());
                source.cuts.push_back(source.steps.size());
                previous = summary->output;
            }
            members.clear();
            if (!summary || last[i] == n || last[i] == i) {
                publish(region, source);
                previous = {};
                modified = false;
                live_until = 0;
            } else {
                live_until = last[i];
            }
        }
        publish(region, source);
    }
};

} // namespace

OverwrittenInputs
overwritten_inputs(const Function& fn) {
    // Saving a checkpoint input can introduce a version dependency absent
    // from the ordinary backward (e.g. ReLU needs only its output). Follow
    // known storage aliases, including both alternatives at a control join.
    const auto writes = [](const Term& term) {
        return term.effect == semantics::Effect::Write || !term.writes.empty();
    };
    if (std::ranges::none_of(fn.terms, writes))
        return {};
    using Storage = std::unordered_set<Id>;
    std::unordered_map<Id, Storage> roots;
    for (const Term& term : fn.terms) {
        Storage& storage = roots[term.id];
        if (term.alias)
            storage = roots.at(*term.alias);
        else if (term.op == "loop_arg" || term.op == "loop_result" || term.op == "phi") {
            for (std::size_t i = 1; i < term.inputs.size(); ++i) {
                const Storage& incoming = roots.at(term.inputs[i]);
                storage.insert(incoming.begin(), incoming.end());
            }
        } else
            storage.insert(term.id);
    }
    OverwrittenInputs result;
    Storage modified;
    for (auto it = fn.terms.rbegin(); it != fn.terms.rend(); ++it) {
        for (const Id input : it->inputs)
            if (std::ranges::any_of(roots.at(input), [&](Id id) { return modified.contains(id); }))
                result[it->id].insert(input);
        if (writes(*it)) {
            const auto mark = [&](Id id) {
                const Storage& storage = roots.at(id);
                modified.insert(storage.begin(), storage.end());
            };
            mark(it->id);
            for (const Id id : it->writes)
                mark(id);
        }
    }
    return result;
}

std::vector<Region>
explicit_regions(
    const Context& ctx,
    const Function& fn,
    const OverwrittenInputs& overwritten,
    const std::unordered_set<Id>& claimed,
    const std::map<Id, ValueType>& actuals
) {
    const Node* body = ctx.node(fn.location, "FunctionDef");
    if (!body || fn.owner.empty() || fn.parameters.empty())
        return {};
    return Discovery(ctx, fn, overwritten, claimed, actuals).run(*body);
}

} // namespace proofline::transformation::train_memory
