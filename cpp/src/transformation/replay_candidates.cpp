#include "replay_candidates.hpp"
#include "demand_rows.hpp"
#include "deployment_extent.hpp"
#include "proofline/semantics/python/operators.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::detail {
namespace {

using semantics::Effect;
using semantics::Function;
using semantics::Member;
using semantics::Term;
using tail::attribute;
using tail::get;

using Symbols = std::unordered_set<std::string_view>;
using Sites = std::unordered_map<Id, std::string_view>;

// A replay entry already needs an input copy and an owned result. Charging
// these two launches avoids capturing a pair of small GEMMs or a lone fusion.
constexpr unsigned copies = 2;

struct Summary {
    std::size_t work{};
    bool callable{true}, aliases{}, variable_work{};
    bool single_input{};
};

struct Projection {
    Sites calls;
    std::unordered_set<Id> fused;
    Summary result;
    std::size_t index{};
};

using Projections = std::unordered_map<std::string_view, Projection>;
using Containers = std::unordered_multimap<const Member*, const Function*>;

// Inference can clear a loss kept by the optional training arm. Only the
// default path is replayed for these entries; supplied targets call Python.
bool
reset(const Function& fn, const Term& t, Summary& summary) {
    if (t.inputs.size() != 2 || t.inputs.front() != fn.terms.front().id)
        return false;
    const auto* value = get(fn, t.inputs.back());
    if (!value)
        return false;
    const bool clear = attribute(*value, "kind") == "NoneType";
    if (t.block) {
        const auto block = std::ranges::find(fn.blocks, t.block, &semantics::Block::id);
        if (block == fn.blocks.end() || block->parent || !block->condition)
            return false;
        const auto* test = get(fn, *block->condition);
        if (!test || (test->op != "is" && test->op != "is_not") || test->inputs.size() != 2)
            return false;
        const auto* arg = get(fn, test->inputs.front());
        const auto* other = get(fn, test->inputs.back());
        if (!arg
            || !other
            || arg->op != "argument"
            || arg == &fn.terms[1]
            || attribute(*arg, "default") != "None"
            || attribute(*other, "kind") != "NoneType")
            return false;
        const bool present = (block->kind == "then") == (test->op == "is_not");
        if (present) {
            // A write exclusive to the supplied-target path is paired with
            // an explicit reset on its sibling. Otherwise this entry could
            // also replay a target-bearing query and hide a host update.
            return std::ranges::any_of(fn.terms, [&](const Term& other_write) {
                if (other_write.op != "setattr"
                    || other_write.block == t.block
                    || attribute(other_write, "name") != attribute(t, "name"))
                    return false;
                const auto sibling =
                    std::ranges::find(fn.blocks, other_write.block, &semantics::Block::id);
                return sibling != fn.blocks.end() && sibling->condition == block->condition;
            });
        }
    }
    if (!clear)
        return false;
    summary.single_input = true;
    return true;
}

bool
host_call(const Term& t) {
    const auto name = attribute(t, "callee");
    return name == "len"
           || name == "range"
           || name == "hasattr"
           || name == "isinstance"
           || name == "enumerate"
           || name == "zip"
           || t.target.starts_with("math.");
}

// A functional relu_ carries a write in the IR. An nn.ReLU can choose
// the same implementation at construction, before forward is lowered.
bool
inplace(const Context& ctx, const Member& field) {
    const Node* call = ctx.node(field.location);
    if (call && (call->kind == "Assign" || call->kind == "AnnAssign"))
        call = call->child("value");
    if (!call || call->kind != "Call")
        return false;
    for (const Node* kw : call->children("keywords"))
        if (kw->text("arg") == "inplace")
            return kw->child("value")->text("value") != "False";
    const auto args = call->children("args");
    if (args.empty())
        return false;
    std::string op = field.target.substr(std::string_view("torch.nn.").size());
    std::ranges::transform(op, op.begin(), [](unsigned char c) { return std::tolower(c); });
    if (op == "leakyrelu")
        op = "leaky_relu";
    const auto functional = semantics::python::torch_operator("torch.nn.functional." + op, false);
    // The corresponding functional signature has an extra leading input.
    return functional
           && functional->inplace_slot
           && args.size() >= *functional->inplace_slot
           && args[*functional->inplace_slot - 1]->text("value") != "False";
}

// A write to the caller's storage cannot be replayed against a staging slot.
// In eval, dropout is a pass-through even when configured as in-place.
enum class InputUse { Read, Alias, Write };

struct ModuleInputs {
    const Context& ctx;
    std::string_view owner;
    std::unordered_map<const Member*, InputUse> uses;

    InputUse
    inspect(const Member* field) {
        if (!field || !field->target.starts_with("torch.nn."))
            return InputUse::Read;
        const auto [it, fresh] = uses.try_emplace(field, InputUse::Alias);
        auto& use = it->second;
        if (fresh)
            use = classify(*field);
        return use;
    }

    InputUse
    classify(const Member& field) {
        if (const auto alias = field.attributes.find("alias"); alias != field.attributes.end())
            return inspect(ctx.member(owner, alias->second));
        const auto& type = field.target;
        if (type == "torch.nn.Identity"
            || type == "torch.nn.Flatten"
            || type == "torch.nn.Unflatten"
            || type.find("Dropout") != type.npos)
            return InputUse::Alias;
        if (type != "torch.nn.Sequential")
            return inplace(ctx, field) ? InputUse::Write : InputUse::Read;
        // Stop at the first allocation: later layers can mutate a temporary.
        const auto length = field.attributes.find("length");
        if (length != field.attributes.end() && length->second == "0")
            return InputUse::Alias;
        const Member* slot = ctx.member(owner, field.name + "[0]");
        if (!slot)
            return inspect(ctx.member(owner, field.name + "[*]"));
        for (std::size_t i = 1; slot; ++i) {
            if (const auto use = inspect(slot); use != InputUse::Alias)
                return use;
            slot = ctx.member(owner, field.name + "[" + std::to_string(i) + "]");
        }
        return InputUse::Alias;
    }
};

// Definitions are in callee-first order. Use the already linked target, not
// a spelling like self.block, and charge its work at each call site.
bool
analyze(
    const Context& ctx,
    const Function& fn,
    const Projections& all,
    Projection& p,
    const Containers& containers,
    std::vector<const Function*>& pending
) {
    auto& result = p.result;
    ModuleInputs modules{ctx, fn.owner, {}};
    std::unordered_set<Id> external, data;
    const auto borrowed = [&](Id id) { return external.contains(id); };
    const auto dependent = [&](Id id) { return data.contains(id); };
    for (const auto& t : fn.terms) {
        const auto& op = t.op;
        const bool member = op == "member" || op == "parameter" || op == "argument";
        const bool aggregate = op == "tuple"
                               || op == "list"
                               || op == "dict"
                               || op == "phi"
                               || op == "loop_arg"
                               || op == "loop_result";
        const bool metadata = attribute(t, "value_kind") == "scalar"
                              || op.starts_with("shape")
                              || op == "size"
                              || op == "dim"
                              || op == "numel"
                              || op == "stride"
                              || op == "ndim"
                              || op == "device"
                              || op == "dtype"
                              || op == "layout";
        if (member
            || (t.alias && borrowed(*t.alias))
            || (aggregate && std::ranges::any_of(t.inputs, borrowed)))
            external.insert(t.id);
        if (op == "setattr") {
            if (!reset(fn, t, result))
                return false;
            continue;
        }
        if (t.effect == Effect::Write
            && (borrowed(t.id) || std::ranges::any_of(t.writes, borrowed)))
            return false;
        if (t.effect == Effect::Host) {
            result.variable_work |= op == "loop";
            if (op == "branch" || op == "assert" || op == "loop") {
                if (std::ranges::any_of(t.inputs, dependent))
                    return false;
            } else if (op != "return" && op != "iterate" && op != "break" && op != "continue") {
                return false;
            }
            continue;
        }
        if (op == "cpu" || op == "gpu.launch")
            return false;
        if (metadata)
            continue;
        if (op == "call_module" || op == "call_method" || op == "call") {
            if (op == "call_module" && !t.inputs.empty() && borrowed(t.inputs.front())) {
                const auto use = modules.inspect(ctx.member(fn.owner, attribute(t, "member")));
                if (use == InputUse::Write)
                    return false;
                if (use == InputUse::Alias)
                    external.insert(t.id);
            }
            if (const auto edge = p.calls.find(t.id); edge != p.calls.end()) {
                const auto& child = all.at(edge->second).result;
                if (!child.callable || child.single_input)
                    return false;
                result.work += child.work;
                result.variable_work |= child.variable_work;
                if (child.aliases && std::ranges::any_of(t.inputs, borrowed))
                    external.insert(t.id);
            } else if (const auto* body = ctx.function(t.target)) {
                pending.push_back(body);
                result.variable_work = true;
                ++result.work;
            } else if (host_call(t)) {
                continue;
            } else if (t.target == "torch.nn.Sequential.forward") {
                const auto* container = ctx.member(fn.owner, attribute(t, "member"));
                const auto [first, end] = containers.equal_range(container);
                for (auto it = first; it != end; ++it)
                    pending.push_back(it->second);
                const auto length = container && container->attributes.contains("length")
                                        ? extent(container->attributes.at("length"))
                                        : 0;
                result.variable_work |= !length || first != end;
                result.work += length ? length : copies + 1;
            } else if (
                op == "call_module"
                || (op == "call_method"
                    && !fn.owner.empty()
                    && !fn.parameters.empty()
                    && t.receiver == fn.parameters.front())
                || t.target.starts_with("torch.nn.functional.")
            ) {
                // Constructors and factory-provided layers are often opaque
                // to the linker, including Sequential and residual blocks.
                result.variable_work |= op == "call_method";
                ++result.work;
            } else {
                return false;
            }
            data.insert(t.id);
            continue;
        }
        if (op == "opaque" && attribute(t, "syntax") != "Compare")
            return false;
        if (op == "argument"
            || op == "parameter"
            || attribute(t, "kind") == "buffer"
            || (op != "member" && std::ranges::any_of(t.inputs, dependent)))
            data.insert(t.id);
        if (!p.fused.contains(t.id)
            && !t.alias
            && !aggregate
            && !member
            && dependent(t.id)
            && semantics::python::torch_operator(op, true))
            ++result.work;
    }
    result.aliases = std::ranges::any_of(fn.outputs, borrowed);
    return true;
}

// Quote a fresh input batch and an independently retained result. Native
// replay can further skip staging when the caller reuses the same address.
// A symbolic boundary or variable launch count keeps the structural offer.
std::optional<ReplayCost>
quote(
    const Context& ctx,
    const Function& fn,
    const semantics::FunctionFacts& facts,
    const Summary& summary
) {
    if (!ctx.target || summary.variable_work || facts.inputs.empty() || fn.outputs.empty())
        return {};
    const auto& target = *ctx.target;
    const double issue = std::max(target.host_launch_us, target.launch_us);
    if (!(target.bandwidth > 0 && issue > 0))
        return {};
    const auto bytes = [&](const semantics::ValueType& type) {
        // The target width prices untyped activations. Leave heterogeneous
        // boundaries (e.g. token IDs + scores) to the live shape policy.
        if (!type.shape
            || (!type.dtype.empty()
                && semantics::element_name(type.dtype)
                       != semantics::element_name(ctx.settings.dtype)))
            return 0.;
        double size = static_cast<double>(target.element_bytes);
        for (const auto& dimension : *type.shape)
            size *= extent(dimension);
        return size;
    };
    double input = 0., output = 0.;
    for (const auto& [name, type] : facts.inputs) {
        const double payload = bytes(type);
        if (!payload)
            return {};
        input += payload;
    }
    for (auto id : fn.outputs) {
        const auto it = facts.facts.find(id);
        if (it == facts.facts.end())
            return {};
        const double payload = bytes(it->second.type);
        if (!payload)
            return {};
        output += payload;
    }
    // Replace N submissions by a graph and boundary copies. Copies both
    // read and write their payload. These are differential costs, not
    // predictions of the total forward latency.
    const double saved = (summary.work - 1) * issue;
    const double transfer = 2.e6 * (input + output) / target.bandwidth;
    const double setup =
        target.graph_capture_us.value_or(0.) / std::max<std::size_t>(1, target.reuse);
    const double boundary = (facts.inputs.size() + fn.outputs.size()) * issue + transfer + setup;
    return ReplayCost{fn.symbol, summary.work, input, output, saved, boundary};
}

// Empty entry means every definition is linked. A constructor such as
// Network(Block, depths) still identifies the internal model even when
// Network builds its Sequential through a factory parameter.
void
components(const Context& ctx, const Node& n, const Symbols& models, Symbols& nested) {
    if (n.kind == "Call") {
        const auto owner = ctx.index.resolve(n.location.file, *n.child("func"));
        if (models.contains(owner)) {
            const auto identify = [&](const Node& arg) {
                const auto target = ctx.index.resolve(n.location.file, arg);
                if (const auto it = models.find(target); it != models.end())
                    nested.insert(*it);
            };
            for (const Node* arg : n.children("args"))
                identify(*arg);
            for (const Node* kw : n.children("keywords"))
                identify(*kw->child("value"));
        }
    }
    for (const auto& field : n.fields)
        for (const Node* child : field.children())
            if (child)
                components(ctx, *child, models, nested);
}

} // namespace

std::vector<ReplayEntry>
replay_candidates(const Context& ctx, const Plan& plan) {
    if (ctx.index.functions.empty())
        return {};
    const auto& linked = ctx.linked;
    const Symbols roots(linked.roots.begin(), linked.roots.end());
    Symbols models, nested;
    Containers containers;
    for (const auto& model : ctx.program.models) {
        models.insert(model.symbol);
        for (const auto& member : model.members) {
            if (member.kind != "module")
                continue;
            nested.insert(member.target);
            const auto group = member.attributes.find("container");
            if (group != member.attributes.end())
                if (const auto* body = ctx.function(member.target + ".forward"))
                    containers.emplace(ctx.member(model.symbol, group->second), body);
        }
    }
    if (roots.size() > 1 && models.size() > 1)
        for (const auto& file : ctx.files)
            if (file.tree.size())
                components(ctx, file.tree.root(), models, nested);
    Projections all;
    for (const auto& edge : linked.calls)
        if (!edge.target.empty()) {
            auto& projection = all[edge.caller];
            projection.calls.emplace(edge.site, edge.target);
            if (edge.recursive)
                projection.result.callable = false;
        }
    for (const auto& item : plan.decisions)
        if (item.decision.selected && item.rule == "gpu_fusion" && !item.origins.empty()) {
            auto& fused = all[item.symbol].fused;
            fused.insert(item.origins.begin(), item.origins.end() - 1);
        }
    std::vector<const Function*> pending;
    for (std::size_t i = 0; i < linked.program.functions.size(); ++i) {
        const auto& fn = linked.program.functions[i];
        auto& projection = all[fn.symbol];
        projection.index = i;
        auto& eligible = projection.result.callable;
        pending.clear();
        eligible = eligible && analyze(ctx, fn, all, projection, containers, pending);
        // Sequential is one opaque call in the link graph. A user-defined
        // layer in a declared slot can still contain observable host code.
        std::unordered_set<const Function*> visited;
        while (eligible && !pending.empty()) {
            const auto* body = pending.back();
            pending.pop_back();
            if (!visited.insert(body).second)
                continue;
            Projection child;
            eligible =
                analyze(ctx, *body, all, child, containers, pending) && !child.result.single_input;
            // Its slot already accounted for one call. Use the extra
            // visible work for admission, not as an exact container price.
            if (child.result.work > 1)
                projection.result.work += child.result.work - 1;
        }
    }
    std::vector<ReplayEntry> entries;
    for (const auto& decl : ctx.index.functions) {
        if (decl.name != "forward"
            || decl.owner.empty()
            || !roots.contains(decl.symbol)
            || decl.node->kind != "FunctionDef"
            || (roots.size() > 1
                && (nested.contains(decl.owner)
                    || std::ranges::any_of(
                        ctx.invocations(decl.symbol),
                        [](const Invocation& site) {
                            return site.edge->caller.ends_with(".forward");
                        }
                    )))
            || std::ranges::any_of(
                decl.node->children("decorator_list"),
                [](const Node* decorator) {
                    return decorator->dotted() == "classmethod"
                           || decorator->dotted() == "staticmethod";
                }
            ))
            continue;
        const auto& projection = all.at(decl.symbol);
        const auto& result = projection.result;
        if (!result.callable || result.aliases || result.work <= copies)
            continue;
        const auto i = projection.index;
        entries.push_back(
            {&decl,
             result.single_input,
             quote(ctx, linked.program.functions[i], linked.functions[i], result)}
        );
    }
    return entries;
}

} // namespace proofline::transformation::deploy::detail
