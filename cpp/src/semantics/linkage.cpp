#include "proofline/semantics/linkage.hpp"
#include "link_workload.hpp"
#include "refinement_flow.hpp"

#include <algorithm>
#include <charconv>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace proofline::semantics {
namespace {

std::string
attribute(const Attributes& attrs, std::string_view name) {
    const auto it = attrs.find(name);
    return it == attrs.end() ? std::string{} : it->second;
}

std::optional<std::size_t>
index_of(std::string_view text) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, value);
    if (error == std::errc{} && pos == end)
        return value;
    return std::nullopt;
}

std::span<const std::string>
parameters(const Function& function) {
    std::span<const std::string> names(function.parameters);
    const bool is_static =
        !function.terms.empty() && function.terms.front().attributes.contains("static");
    if (!is_static && !function.owner.empty() && !names.empty())
        return names.subspan(1);
    return names;
}

struct Arguments {
    InputTypes types;
    Attributes scalars;
    refinement::InputStrides strides;

    void
    bind(const std::string& slot, const TensorFacts& value, const RefinedType* refined) {
        types.emplace(slot, value.type);
        if (value.scalar)
            scalars.emplace(slot, *value.scalar);
        if (refined && refined->dense_input_strides)
            strides.emplace(slot, *refined->dense_input_strides);
    }
};

Arguments
bind_arguments(
    const Function& function,
    const Term& call,
    std::span<const TensorFacts> operands,
    const Refinements& projection
) {
    Arguments arguments;
    if (call.attributes.contains("starred"))
        return arguments;
    if (call.op == "gpu.launch" && !operands.empty())
        operands = operands.subspan(1); // The launch grid is not a kernel parameter.
    const auto ids = std::span<const Id>(call.inputs).last(operands.size());
    const auto bind = [&](const std::string& name, std::size_t index) {
        arguments.bind(name, operands[index], projection.at_use(call.id, ids[index]));
    };
    const auto slots = parameters(function);
    std::string_view keywords;
    if (const auto it = call.attributes.find("keywords"); it != call.attributes.end())
        keywords = it->second;
    std::size_t end = operands.size();
    while (!keywords.empty() && end) {
        const auto split = keywords.rfind(',');
        const auto name = keywords.substr(split == std::string_view::npos ? 0 : split + 1);
        --end;
        if (std::ranges::find(slots, name) != slots.end())
            bind(std::string(name), end);
        keywords = keywords.substr(0, split == std::string_view::npos ? 0 : split);
    }
    for (std::size_t i = 0; i < std::min(slots.size(), end); ++i)
        bind(slots[i], i);
    return arguments;
}

// Retain dimensions common to all uses. When callers disagree on an axis,
// expose that axis as a formal of the one shared mathematical expression.
std::string
axis(const std::string& slot, std::size_t i) {
    return slot + "_axis" + std::to_string(i);
}

// In f(f(x)), the outer call initially has no rank. Use the known rank to
// form a symbolic transfer function for f; its extents stay unconstrained
// until all call sites report them. A known rank conflict remains unknown.
InputTypes
common_types(const std::vector<const CallEdge*>& callers, InputTypes CallEdge::* group) {
    InputTypes result = callers.front()->*group;
    const bool state = group == &CallEdge::members;
    if (callers.size() == 1)
        return result;
    for (auto it = result.begin(); it != result.end();) {
        auto& [name, type] = *it;
        const auto slot = state ? "state." + name : name;
        bool missing = false, unknown = !type.shape, conflict = false;
        for (std::size_t i = 1; i < callers.size(); ++i) {
            const auto& values = callers[i]->*group;
            const auto arg = values.find(name);
            if (arg == values.end()) {
                missing = true;
                break;
            }
            const ValueType& incoming = arg->second;
            // An unranked downstream occurrence can be waiting on this
            // same function's output. Let the first known occurrence seed
            // the summary instead of erasing its dtype and placement.
            const auto merge = [&](std::string& existing, const std::string& other) {
                if (!type.shape && existing.empty())
                    existing = other;
                else if (existing != other && (incoming.shape || !other.empty()))
                    existing.clear();
            };
            merge(type.dtype, incoming.dtype);
            merge(type.device, incoming.device);
            // A shared helper receiving both x and x.T has no single stride
            // map. Retain the possibility of a view for static dispatch.
            if (refinement::mixed_view_layouts(type.layout, incoming.layout))
                type.layout = "strided";
            else
                merge(type.layout, incoming.layout);
            if (!incoming.shape)
                unknown = true;
            else if (!type.shape)
                type.shape = incoming.shape;
            else if (type.shape->size() != incoming.shape->size())
                conflict = true;
            else
                for (std::size_t k = 0; k < type.shape->size(); ++k)
                    if ((*type.shape)[k] != (*incoming.shape)[k])
                        (*type.shape)[k] = axis(slot, k);
        }
        if (conflict || (state && unknown))
            type.shape.reset();
        else if (unknown && type.shape)
            for (std::size_t k = 0; k < type.shape->size(); ++k)
                (*type.shape)[k] = axis(slot, k);
        if (missing)
            it = result.erase(it);
        else
            ++it;
    }
    return result;
}

void
bind_axes(
    Attributes& bindings,
    const InputTypes& formal,
    const InputTypes& actual,
    const std::string& prefix = {}
) {
    for (const auto& [name, type] : formal) {
        const auto arg = actual.find(name);
        if (!type.shape || arg == actual.end() || !arg->second.shape)
            continue;
        const auto n = std::min(type.shape->size(), arg->second.shape->size());
        for (std::size_t i = 0; i < n; ++i)
            if ((*type.shape)[i] == axis(prefix + name, i))
                bindings.emplace((*type.shape)[i], (*arg->second.shape)[i]);
    }
}

Attributes
edge_bindings(const FunctionFacts& summary, const CallEdge& edge) {
    Attributes bindings = edge.bindings;
    bind_axes(bindings, summary.inputs, edge.inputs);
    bind_axes(bindings, summary.members, edge.members, "state.");
    return bindings;
}

struct Exits {
    std::vector<Id> values;
    std::optional<RefinedType> result;
    bool operator==(const Exits&) const = default;
};

// A return can refer to an argument defined outside the branch. Its read
// carries the local refinement even when both branches return the same ID.
Exits
reachable_outputs(const Function& fn, const FunctionFacts& summary) {
    Exits active;
    std::size_t n = 0;
    for (const auto& term : fn.terms) {
        if (term.op != "return")
            continue;
        if (term.inputs.size() != 1 || n >= fn.outputs.size() || fn.outputs[n++] != term.inputs[0])
            return {fn.outputs};
        if (summary.refinements.unreachable_blocks.contains(term.block))
            continue;
        const Id output = term.inputs.front();
        const auto* read = summary.refinements.at_use(term.id, output);
        const RefinedType unknown;
        const auto& value = read ? *read : unknown;
        active.result = active.result ? refinement::join(term.id, *active.result, value) : value;
        active.values.push_back(output);
    }
    return n == fn.outputs.size() ? std::move(active) : Exits{fn.outputs};
}

// A return transfers only the value. Work and constraints remain at their
// defining sites, including when a caller unpacks several returned tensors.
bool
transfer_return(
    const Function& function,
    std::span<const Id> outputs,
    const RefinedType* returned,
    const FunctionFacts& summary,
    const CallEdge& edge,
    const workload::Aggregates& source,
    workload::Aggregates& destination,
    TensorFacts& result
) {
    if (outputs.empty() || summary.facts.empty())
        return destination.erase(edge.site) != 0;
    const auto& first = summary.facts.at(outputs.front());
    result.type = first.type;
    result.dimensions = first.dimensions;
    result.scalar = first.scalar;
    for (const auto id : outputs.subspan(1))
        workload::join_value(result, summary.facts.at(id));
    if (returned)
        result.type = returned->type;
    auto elements = result.type.shape
                        ? std::vector<TensorFacts>{}
                        : workload::returned_elements(function, outputs, summary, source);
    if (result.type.shape || result.dimensions || result.scalar || !elements.empty()) {
        const auto bindings = edge_bindings(summary, edge);
        const auto specialize = [&](TensorFacts& item) {
            item.type = workload::specialize(std::move(item.type), bindings);
            if (item.scalar)
                item.scalar = workload::substitute(*item.scalar, bindings);
            if (item.dimensions)
                for (auto& dim : *item.dimensions)
                    dim = workload::substitute(dim, bindings);
        };
        specialize(result);
        for (auto& item : elements)
            specialize(item);
    }
    if (elements.empty())
        return destination.erase(edge.site) != 0;
    destination.insert_or_assign(edge.site, std::move(elements));
    return true;
}

class Linker {
    const Program& input_;
    Linkage result_;
    std::unordered_map<std::string, const Function*> functions_;
    std::unordered_map<std::string, const Model*> models_;

    struct Fields {
        std::vector<const Member*> declarations;
        std::unordered_map<std::string_view, const Member*> by_name;
    };

    std::unordered_map<std::string, Fields> fields_;
    std::unordered_map<std::string, InputTypes> state_;
    std::unordered_map<std::string, std::size_t> indices_;
    std::unordered_map<std::string, std::map<Id, std::size_t>> edges_;
    std::vector<std::vector<const CallEdge*>> callers_;

    // Definitions observe argument changes on the descending walk, and
    // results returning to individual call sites on either walk.
    struct Changes {
        bool incoming{true};
        std::unordered_set<Id> values;
    };

    std::vector<Changes> changes_;
    std::vector<workload::Aggregates> returned_;
    std::unordered_map<std::size_t, Exits> exits_;
    std::unordered_map<const CallEdge*, Attributes> scalars_;
    std::unordered_map<const CallEdge*, refinement::InputStrides> strides_;

    refinement::InputStrides
    argument_strides(std::size_t index) const {
        refinement::InputStrides arguments;
        if (callers_[index].empty()) {
            // Only the workload entry accepts the dense-input convention.
            // A helper's actual argument may have been transposed by a caller.
            for (const auto& [name, type] : result_.functions[index].inputs)
                if (type.layout.empty() || type.layout == "contiguous")
                    if (auto steps = refinement::dense_strides(type))
                        arguments.emplace(name, std::move(*steps));
            return arguments;
        }
        bool first = true;
        for (const auto* caller : callers_[index]) {
            const auto found = strides_.find(caller);
            if (found == strides_.end())
                return {};
            if (first) {
                arguments = found->second;
                first = false;
            } else
                std::erase_if(arguments, [&](const auto& entry) {
                    const auto other = found->second.find(entry.first);
                    return other == found->second.end() || entry.second != other->second;
                });
        }
        return arguments;
    }

    std::optional<std::string>
    common_scalar(std::size_t index, const std::string& name) const {
        std::optional<std::string> value;
        for (const auto* caller : callers_[index]) {
            const auto found = scalars_.find(caller);
            if (found == scalars_.end())
                return {};
            const auto arg = found->second.find(name);
            if (arg == found->second.end() || (value && *value != arg->second))
                return {};
            value = arg->second;
        }
        return value;
    }

    std::set<std::pair<std::size_t, std::string>> known_arguments_;
    std::string selected_class_;

    // A selected subclass can inherit forward while supplying its own
    // modules and helper methods. The defining symbol and span stay intact.
    [[nodiscard]] const std::string&
    owner(const Function& fn) const {
        return !selected_class_.empty() && fn.symbol == result_.roots.front() ? selected_class_
                                                                              : fn.owner;
    }

    [[nodiscard]] const Function*
    find(const std::string& symbol) const {
        const auto it = functions_.find(symbol);
        return it == functions_.end() ? nullptr : it->second;
    }

    [[nodiscard]] const Function*
    method(const std::string& owner, const std::string& name) const {
        if (const auto* own = find(owner + "." + name))
            return own;
        const auto it = models_.find(owner);
        if (it != models_.end())
            for (const auto& base : it->second->mro)
                if (const auto* inherited = find(base + "." + name))
                    return inherited;
        return nullptr;
    }

    [[nodiscard]] const Member*
    member(const std::string& owner, std::string_view name) {
        const auto& names = fields(owner).by_name;
        const auto it = names.find(name);
        return it == names.end() ? nullptr : it->second;
    }

    [[nodiscard]] const Fields&
    fields(const std::string& owner) {
        const auto [it, fresh] = fields_.try_emplace(owner);
        if (fresh) {
            const auto collect = [&](const Model& model) {
                for (const auto& field : model.members)
                    if (it->second.by_name.emplace(field.name, &field).second)
                        it->second.declarations.push_back(&field);
            };
            const auto definition = models_.find(owner);
            if (definition != models_.end()) {
                collect(*definition->second);
                for (const auto& symbol : definition->second->mro)
                    if (symbol != owner && models_.contains(symbol))
                        collect(*models_.at(symbol));
            }
        }
        return it->second;
    }

    // Resolve a state query against the reachable model definitions. A
    // receiver path belongs to the entry, while a declaration binding
    // applies to every use of that definition. Preserve both on call edges.
    void
    bind_state(const LinkRequest& request) {
        if (request.members.empty())
            return;
        std::set<std::string> scope;
        for (const auto& fn : result_.program.functions)
            scope.insert(owner(fn));
        const auto root = result_.roots.size() == 1 ? owner(*functions_.at(result_.roots.front()))
                                                    : std::string{};
        const auto declares = [&](const std::string& model, const std::string& slot) {
            const auto head = slot.substr(0, slot.find('.'));
            if (member(model, head))
                return true;
            if (const auto* init = method(model, "__init__")) {
                const auto params = parameters(*init);
                if (std::ranges::find(params, head) != params.end())
                    return true;
            }
            return false;
        };
        for (const auto& [key, type] : request.members) {
            std::string name = key.starts_with("self.") ? key.substr(5) : key;
            std::string target = root;
            if (!declares(root, name)) {
                auto slot = name;
                bool found = false;
                const auto select = [&](const std::string& candidate, const std::string& path) {
                    if (found && target != candidate)
                        throw std::invalid_argument(
                            "Ambiguous member '" + key + "' in " + target + " and " + candidate
                        );
                    target = candidate;
                    slot = path;
                    found = true;
                };
                for (const auto& candidate : scope)
                    if (!candidate.empty() && name.starts_with(candidate + "."))
                        select(candidate, name.substr(candidate.size() + 1));
                if (!found)
                    for (const auto& candidate : scope) {
                        if (declares(candidate, name)) {
                            select(candidate, name);
                            continue;
                        }
                        for (auto dot = name.find('.'); dot != name.npos;
                             dot = name.find('.', dot + 1))
                            if (candidate.ends_with("." + name.substr(0, dot)))
                                select(candidate, name.substr(dot + 1));
                    }
                if (!found && scope.size() == 1)
                    target = *scope.begin();
                if (!found && target.empty() && !scope.contains(""))
                    throw std::invalid_argument("Unknown member '" + key + "'");
                name = slot;
            }
            if (!state_[target].emplace(name, type).second)
                throw std::invalid_argument("Duplicate binding for " + target + "." + name);
        }
    }

    // Constructor facts follow the acyclic call graph once. They do not
    // depend on progressively discovered return ranks. A shared callee gets
    // one summary; any differences remain symbolic axes in that summary.
    void
    receivers(const LinkRequest& request) {
        bind_state(request);
        callers_.resize(result_.functions.size());
        for (std::size_t i = result_.functions.size(); i-- > 0;) {
            auto& fn = result_.program.functions[i];
            auto& summary = result_.functions[i];
            const auto& cls = owner(fn);
            if (callers_[i].empty()) {
                auto state = workload::receiver(
                    method(cls, "__init__"),
                    fields(cls).declarations,
                    nullptr,
                    nullptr,
                    request.bindings,
                    state_[cls]
                );
                summary.bindings = std::move(state.bindings);
                summary.members = std::move(state.members);
            } else {
                summary.members = common_types(callers_[i], &CallEdge::members);
                summary.bindings = callers_[i].front()->bindings;
                for (std::size_t j = 1; j < callers_[i].size(); ++j) {
                    const auto& bindings = callers_[i][j]->bindings;
                    std::erase_if(summary.bindings, [&](const auto& kv) {
                        return !bindings.contains(kv.first) || bindings.at(kv.first) != kv.second;
                    });
                }
            }
            for (auto& term : fn.terms) {
                term.type = workload::specialize(std::move(term.type), summary.bindings);
                const auto site = edges_[fn.symbol].find(term.id);
                if (site == edges_[fn.symbol].end())
                    continue;
                auto& edge = result_.calls[site->second];
                if (edge.target.empty() || edge.recursive)
                    continue;
                const auto target_index = indices_.at(edge.target);
                const auto& callee = result_.program.functions[target_index];
                const auto& child = owner(callee);
                const auto name = attribute(term.attributes, "member");
                const auto* declaration = member(cls, name);
                if (!declaration && !cls.empty() && cls == child) {
                    edge.bindings = summary.bindings;
                    edge.members = summary.members;
                } else {
                    std::optional<Member> actual;
                    auto hints = state_[child];
                    if (declaration) {
                        actual =
                            workload::instantiate(*declaration, summary.bindings, summary.members);
                        const auto prefix = name + ".";
                        for (auto it = summary.members.lower_bound(prefix);
                             it != summary.members.end() && it->first.starts_with(prefix);
                             ++it)
                            hints[it->first.substr(prefix.size())] = it->second;
                    }
                    auto state = workload::receiver(
                        method(child, "__init__"),
                        fields(child).declarations,
                        actual ? &*actual : nullptr,
                        &summary,
                        request.bindings,
                        std::move(hints)
                    );
                    edge.bindings = std::move(state.bindings);
                    edge.members = std::move(state.members);
                }
                callers_[target_index].push_back(&edge);
            }
        }
    }

    [[nodiscard]] const Function*
    entry(const std::string& name) {
        std::string symbol = name;
        if (!models_.contains(name) && !functions_.contains(name)) {
            std::string match;
            const auto consider = [&](const std::string& candidate) {
                if (!candidate.ends_with("." + name))
                    return;
                if (!match.empty())
                    throw std::invalid_argument(
                        "Ambiguous entry '" + name + "': " + match + " or " + candidate
                    );
                match = candidate;
            };
            for (const auto& model : input_.models)
                consider(model.symbol);
            for (const auto& function : input_.functions)
                consider(function.symbol);
            if (match.empty() && name.ends_with(".forward")) {
                const auto owner_name = name.substr(0, name.size() - 8);
                for (const auto& model : input_.models) {
                    if (model.symbol != owner_name && !model.symbol.ends_with("." + owner_name))
                        continue;
                    if (!match.empty())
                        throw std::invalid_argument("Ambiguous inherited entry '" + name + "'");
                    match = model.symbol;
                }
            }
            if (match.empty())
                throw std::invalid_argument("Unknown entry '" + name + "'");
            symbol = std::move(match);
        }
        if (models_.contains(symbol)) {
            const auto* forward = method(symbol, "forward");
            if (!forward)
                throw std::invalid_argument("Entry '" + symbol + "' has no linked forward method");
            selected_class_ = symbol;
            return forward;
        }
        return find(symbol);
    }

    // Discover the closure with an explicit DFS stack: generated helper
    // chains may be much deeper than the C++ thread's machine stack.
    void
    discover(const Function& root) {
        if (indices_.contains(root.symbol))
            return;

        struct Frame {
            const Function* fn;
            std::size_t next;
        };

        std::vector<Frame> stack{{&root, 0}};
        std::set<std::string> active{root.symbol};
        while (!stack.empty()) {
            auto& frame = stack.back();
            const auto& fn = *frame.fn;
            if (frame.next == fn.terms.size()) {
                active.erase(fn.symbol);
                indices_.emplace(fn.symbol, result_.functions.size());
                result_.program.functions.push_back(fn);
                result_.functions.push_back({fn.symbol});
                stack.pop_back();
                continue;
            }
            const auto& term = fn.terms[frame.next++];
            if (term.op != "call"
                && term.op != "call_method"
                && term.op != "call_module"
                && term.op != "gpu.launch")
                continue;
            const auto* target = find(term.target);
            const auto name = attribute(term.attributes, "member");
            if (term.op == "call_module"
                || (term.op == "call_method"
                    && !fn.parameters.empty()
                    && term.receiver == fn.parameters.front()
                    && !term.attributes.contains("super"))) {
                if (const auto* slot = member(owner(fn), name); slot && slot->kind == "module")
                    target = method(slot->target, "forward");
                else if (term.op == "call_method")
                    target = method(owner(fn), name);
            }
            const bool recursive = target && active.contains(target->symbol);
            edges_[fn.symbol].emplace(term.id, result_.calls.size());
            result_.calls.push_back(
                {fn.symbol,
                 term.id,
                 target ? target->symbol : std::string{},
                 term.receiver,
                 term.location,
                 recursive,
                 term.target,
                 {}}
            );
            if (target && !recursive && !indices_.contains(target->symbol)) {
                active.insert(target->symbol);
                stack.push_back({target, 0});
            }
        }
    }

    [[nodiscard]] TensorFacts
    sequence(
        const Member& group,
        const std::string& cls,
        const FunctionFacts& summary,
        const TensorFacts& input,
        std::vector<TensorFacts>& slots
    ) {
        slots.clear();
        const auto count = index_of(attribute(group.attributes, "length"));
        if (!count)
            return {};
        TensorFacts result;
        const Term step{.op = "call_module"};
        bool complete = true;
        std::string work;
        for (std::size_t index = 0; index < *count; ++index) {
            const auto key = group.name + "[" + std::to_string(index) + "]";
            const auto* slot = member(cls, key);
            if (!slot)
                return {};
            const auto layer = workload::instantiate(*slot, summary.bindings, summary.members);
            const auto& previous = slots.empty() ? input : slots.back();
            TensorFacts next;
            if (layer.target == "torch.nn.Sequential") {
                // One parent slot, one result. Preserve the outer slot
                // numbering used by source addresses and deployment.
                std::vector<TensorFacts> nested;
                next = sequence(layer, cls, summary, previous, nested);
            } else
                next = infer_tensor(step, {&previous, 1}, &layer);
            if (!next.type.shape)
                return {};
            result.constraints
                .insert(result.constraints.end(), next.constraints.begin(), next.constraints.end());
            if (next.flops.empty())
                complete = false;
            else if (complete)
                work += (work.empty() ? "" : " + ") + next.flops;
            slots.push_back(std::move(next));
        }
        result.type = slots.empty() ? input.type : slots.back().type;
        if (complete)
            result.flops = work.empty() ? "0" : std::move(work);
        return result;
    }

    void
    evaluate(std::size_t i, bool propagate) {
        auto& function = result_.program.functions[i];
        auto& summary = result_.functions[i];
        auto& changed = changes_[i].values;
        const bool full = propagate && std::exchange(changes_[i].incoming, false);
        if (!full && changed.empty())
            return;
        if (full && !callers_[i].empty())
            summary.inputs = common_types(callers_[i], &CallEdge::inputs);
        const auto& edges = edges_[function.symbol];
        const auto strides = argument_strides(i);
        refinement::Flow flow(function, summary.facts, summary.refinements, returned_[i], strides);
        for (auto& term : function.terms) {
            // A changed predicate or alias also affects reads with no direct
            // data edge to it. Straight-line functions keep the sparse walk.
            if (!full
                && !flow.scoped()
                && !changed.contains(term.id)
                && std::ranges::none_of(term.inputs, [&](Id input) {
                       return changed.contains(input);
                   }))
                continue;
            const auto operands = flow.read(term);
            const auto name = attribute(term.attributes, "name");
            std::optional<Member> field;
            if (term.op == "member"
                || term.op == "parameter"
                || term.op == "buffer"
                || term.op == "call_module"
                || (term.op == "call_method"
                    && !term.attributes.contains("super")
                    && (term.attributes.contains("explicit")
                        || (!function.parameters.empty()
                            && term.receiver == function.parameters.front())))) {
                const auto key =
                    term.op.starts_with("call") ? attribute(term.attributes, "member") : name;
                if (const auto* definition = member(owner(function), key))
                    field = workload::instantiate(*definition, summary.bindings, summary.members);
                else if (summary.members.contains(key))
                    field = Member{.name = key, .type = summary.members.at(key)};
                if (field && field->type.shape && !term.op.starts_with("call"))
                    term.type = field->type;
            }
            if (term.op == "call_method"
                && field
                && field->kind == "module"
                && !term.attributes.contains("explicit")) {
                term.op = "call_module";
                term.target = field->target + ".forward";
            }
            auto facts = infer_tensor(term, operands, field ? &*field : nullptr);
            if (term.op == "call_module"
                && field
                && field->target == "torch.nn.Sequential"
                && operands.size() == 1
                && !term.type.shape)
                facts = sequence(
                    *field,
                    owner(function),
                    summary,
                    operands.front(),
                    summary.slots[term.id]
                );
            if (term.op == "argument" && summary.inputs.contains(name)) {
                facts.type = summary.inputs.at(name);
                if (!facts.type.shape && !scalars_.empty())
                    facts.scalar = common_scalar(i, name);
            }
            bool aggregate = false;
            const RefinedType* returned = nullptr;
            facts.type.dtype = element_name(facts.type.dtype);
            if (const auto site = edges.find(term.id); site != edges.end()) {
                auto& edge = result_.calls[site->second];
                if (!edge.target.empty()) {
                    term.target = edge.target;
                    const auto index = indices_.at(edge.target);
                    auto& target = result_.functions[index];
                    const auto& fn = result_.program.functions[index];
                    auto arguments = bind_arguments(fn, term, operands, summary.refinements);
                    if (!edge.recursive
                        && (!arguments.strides.empty() || strides_.contains(&edge))) {
                        auto& known = strides_[&edge];
                        if (arguments.strides != known) {
                            for (const auto& [key, _] : arguments.strides)
                                known_arguments_.emplace(site->second, "stride." + key);
                            known = std::move(arguments.strides);
                            changes_[index].incoming = true;
                        }
                    }
                    if (!edge.recursive && edge.inputs != arguments.types)
                        changes_[index].incoming = true;
                    edge.inputs = std::move(arguments.types);
                    if (!edge.recursive
                        && (!arguments.scalars.empty() || scalars_.contains(&edge))) {
                        auto& known = scalars_[&edge];
                        if (arguments.scalars != known) {
                            for (const auto& [key, _] : arguments.scalars)
                                known_arguments_.emplace(site->second, key);
                            known = std::move(arguments.scalars);
                            changes_[index].incoming = true;
                        }
                    }
                    if (!edge.recursive) {
                        for (const auto& [key, type] : edge.inputs)
                            if (type.shape)
                                known_arguments_.emplace(site->second, key);
                        const auto live = exits_.find(index);
                        const auto& outputs =
                            live == exits_.end() ? fn.outputs : live->second.values;
                        if (live != exits_.end() && live->second.result)
                            returned = &*live->second.result;
                        aggregate = transfer_return(
                            fn,
                            outputs,
                            returned,
                            target,
                            edge,
                            returned_[index],
                            returned_[i],
                            facts
                        );
                    }
                }
            }
            const bool refined = flow.define(term, facts, field ? &*field : nullptr, returned);
            if (!full) {
                const auto& prior = summary.facts.at(term.id);
                // Selection reads through aggregate values to their operands,
                // even when the aggregate itself has no tensor type.
                if (refined
                    || aggregate
                    || term.op == "list"
                    || term.op == "tuple"
                    || term.op == "slice"
                    || term.op == "unbind"
                    || prior.type != facts.type
                    || prior.dimensions != facts.dimensions
                    || prior.scalar != facts.scalar)
                    changed.insert(term.id);
                else
                    changed.erase(term.id);
            }
            summary.facts.insert_or_assign(term.id, std::move(facts));
        }
        bool exits_changed = false;
        if (!function.outputs.empty() && !callers_[i].empty()) {
            auto live = reachable_outputs(function, summary);
            auto& prior = exits_[i];
            exits_changed = prior != live;
            prior = std::move(live);
        }
        if (full || exits_changed || std::ranges::any_of(function.outputs, [&](Id id) {
                return changed.contains(id);
            }))
            for (const CallEdge* caller : callers_[i])
                changes_[indices_.at(caller->caller)].values.insert(caller->site);
        changed.clear();
    }

public:
    explicit Linker(const Program& program)
        : input_(program) {
        result_.program.models = program.models;
        result_.program.attributes = program.attributes;
        for (const auto& fn : program.functions)
            functions_.emplace(fn.symbol, &fn);
        for (const auto& model : program.models)
            models_.emplace(model.symbol, &model);
    }

    Linkage
    run(const LinkRequest& request) {
        if (request.entry.empty() && request.inputs.empty()) {
            for (const auto& fn : input_.functions) {
                result_.roots.push_back(fn.symbol);
                discover(fn);
            }
        } else {
            std::string name = request.entry;
            if (name.empty()) {
                if (input_.models.size() == 1)
                    name = input_.models.front().symbol;
                else if (input_.models.empty() && input_.functions.size() == 1)
                    name = input_.functions.front().symbol;
                else
                    throw std::invalid_argument("Select a unique entry for input bindings");
            }
            const Function& root = *entry(name);
            result_.roots.push_back(root.symbol);
            discover(root);
            auto& inputs = result_.functions.back().inputs;
            const auto slots = parameters(root);
            for (const auto& [key, type] : request.inputs) {
                const auto index = index_of(key);
                const auto& slot = index && *index < slots.size() ? slots[*index] : key;
                if (std::ranges::find(slots, slot) == slots.end())
                    throw std::invalid_argument("Unknown input '" + key + "' for " + name);
                if (!inputs.emplace(slot, workload::specialize(type, request.bindings)).second)
                    throw std::invalid_argument("Duplicate binding for " + slot + " in " + name);
            }
        }
        receivers(request);
        for (std::size_t i = 0; i < result_.functions.size(); ++i)
            result_.functions[i].invariants = refinement::invariants(result_.program.functions[i]);
        // Postorder puts dependencies first. Propagate argument shapes down,
        // then return facts up. Back edges are retained as recursive calls.
        changes_.resize(result_.functions.size());
        returned_.resize(result_.functions.size());
        std::size_t seen;
        do {
            for (std::size_t i = result_.functions.size(); i-- > 0;)
                evaluate(i, true);
            seen = known_arguments_.size();
            for (std::size_t i = 0; i < result_.functions.size(); ++i)
                evaluate(i, false);
            // In b(a(x)), the upward walk may reveal a tensor rank or a
            // scalar value for b. A site can discover each slot once.
        } while (known_arguments_.size() != seen);
        for (auto& function : result_.program.functions) {
            const auto& table = result_.functions[indices_.at(function.symbol)].facts;
            for (auto& term : function.terms) {
                const auto& facts = table.at(term.id);
                term.type = facts.type;
                if (facts.type.shape && !term.op.starts_with("call"))
                    term.attributes.erase("value_kind");
                if (facts.scalar)
                    term.attributes["value_kind"] = "scalar";
                else if (facts.dimensions)
                    term.attributes["value_kind"] = "dimensions";
            }
        }
        for (auto& model : result_.program.models) {
            const auto* forward = method(model.symbol, "forward");
            if (!forward || owner(*forward) != model.symbol || !indices_.contains(forward->symbol))
                continue;
            const auto& summary = result_.functions[indices_.at(forward->symbol)];
            for (auto& field : model.members)
                field = workload::instantiate(std::move(field), summary.bindings, summary.members);
        }
        return std::move(result_);
    }
};

} // namespace

Linkage
link_program(const Program& program, const LinkRequest& request) {
    return Linker(program).run(request);
}

std::map<Id, ValueType>
edge_types(const FunctionFacts& summary, const CallEdge& edge) {
    const auto bindings = edge_bindings(summary, edge);
    std::map<Id, ValueType> result;
    for (const auto& [id, facts] : summary.facts)
        result.emplace_hint(result.end(), id, workload::specialize(facts.type, bindings));
    return result;
}

} // namespace proofline::semantics
