#pragma once

#include "proofline/transformation/deployment.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::tail {

// Price the original definition on one ordinary call edge. The caller's
// bindings stay in the cost query; the function and its SSA are shared.
struct BoundCall {
    const semantics::Function& fn;
    const semantics::FunctionFacts& facts;
    std::map<Id, semantics::ValueType> actuals;
    semantics::Attributes bindings;
    semantics::InputTypes members;
    std::size_t count{1};
    bool exact{true};

    [[nodiscard]] const semantics::ValueType&
    type(const semantics::Term& term) const {
        const auto it = actuals.find(term.id);
        return it == actuals.end() ? term.type : it->second;
    }

    [[nodiscard]] std::optional<BoundCall>
    callee(const Context& context, const semantics::Term& call) const;
};

namespace invocation_detail {

// A wrapper may forward a previously joined extent (x_axis2, for example)
// through a differently named argument. Recover the local substitution from
// the linker's summaries instead of guessing its spelling or argument order.
inline void
capture_extents(
    semantics::Attributes& bindings,
    const semantics::InputTypes& formal,
    const semantics::InputTypes& actual
) {
    for (const auto& [name, type] : formal) {
        const auto it = actual.find(name);
        if (!type.shape
            || it == actual.end()
            || !it->second.shape
            || type.shape->size() != it->second.shape->size())
            continue;
        const auto& dims = *it->second.shape;
        for (std::size_t i = 0; i < dims.size(); ++i)
            if ((*type.shape)[i] != dims[i])
                bindings.try_emplace((*type.shape)[i], dims[i]);
    }
}

inline BoundCall
at(const semantics::Function& fn,
   const semantics::FunctionFacts& facts,
   semantics::CallEdge edge,
   const semantics::Attributes& parent = {}) {
    if (!parent.empty()) {
        for (auto& [name, value] : edge.bindings)
            value = semantics::workload::substitute(value, parent);
        for (auto* values : {&edge.inputs, &edge.members})
            for (auto& [name, type] : *values)
                if (type.shape)
                    for (auto& dim : *type.shape)
                        dim = semantics::workload::substitute(dim, parent);
    }
    capture_extents(edge.bindings, facts.inputs, edge.inputs);
    capture_extents(edge.bindings, facts.members, edge.members);
    auto actuals = semantics::edge_types(facts, edge);
    return {fn, facts, std::move(actuals), std::move(edge.bindings), std::move(edge.members)};
}

} // namespace invocation_detail

inline std::optional<BoundCall>
BoundCall::callee(const Context& context, const semantics::Term& call) const {
    const auto calls = context.invocations(call.target);
    const auto edge = std::ranges::find_if(calls, [&](const Invocation& candidate) {
        return candidate.edge->caller == fn.symbol && candidate.edge->site == call.id;
    });
    if (edge == calls.end() || !edge->summary)
        return {};
    const auto& functions = context.linked.program.functions;
    const auto target = std::ranges::find(functions, call.target, &semantics::Function::symbol);
    if (target == functions.end())
        return {};
    return invocation_detail::at(*target, *edge->summary, *edge->edge, bindings);
}

[[nodiscard]] inline std::vector<BoundCall>
bound_calls(const Context& context, const semantics::Function& fn) {
    const auto& link = context.linked;
    const auto summary =
        std::ranges::find(link.functions, fn.symbol, &semantics::FunctionFacts::symbol);
    if (summary == link.functions.end())
        return {};
    std::vector<BoundCall> result;
    for (const auto& call : context.invocations(fn.symbol)) {
        auto& concrete = result.emplace_back(invocation_detail::at(fn, *summary, *call.edge));
        concrete.count = call.count;
        concrete.exact = call.exact;
    }
    if (result.empty())
        result.push_back({fn, *summary, {}, summary->bindings, summary->members});
    return result;
}

} // namespace proofline::transformation::deploy::tail
