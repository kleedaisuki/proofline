#pragma once

#include "proofline/transformation/deployment.hpp"

#include <unordered_map>

namespace proofline::transformation::deploy::tail {

struct Uses {
    std::unordered_map<Id, const semantics::Term*> values;
    std::unordered_map<Id, std::vector<const semantics::Term*>> consumers;

    explicit Uses(const semantics::Function& fn) {
        values.reserve(fn.terms.size());
        for (const semantics::Term& term : fn.terms) {
            values.emplace(term.id, &term);
            for (const Id input : term.inputs)
                consumers[input].push_back(&term);
        }
    }

    const semantics::Term&
    at(Id id) const {
        return *values.at(id);
    }

    std::span<const semantics::Term* const>
    users(Id id) const {
        const auto it = consumers.find(id);
        return it == consumers.end() ? std::span<const semantics::Term* const>{} : it->second;
    }
};

[[nodiscard]] std::optional<int> integer(const Node*);
[[nodiscard]] std::string_view attribute(const semantics::Term&, std::string_view);
[[nodiscard]] const semantics::Term* get(const semantics::Function&, Id);
[[nodiscard]] const semantics::Term*
option(const semantics::Function&, const semantics::Term&, std::size_t, std::string_view);
[[nodiscard]] const machine::Target& hardware(const Context&);

// Slicing the first operand along the penultimate axis commutes with this
// operation. The caller owns the use frontier and guards inference-only paths.
[[nodiscard]] bool row_local(const Context&, const semantics::Function&, const semantics::Term&);

// All output rows are independent when the same selection reaches every
// input-dependent branch. This licenses both suffix demand and streaming.
[[nodiscard]] bool row_program(const Context&, const semantics::Function&);

// A pointwise join commutes with the same selection on both operands.
[[nodiscard]] bool row_join(const semantics::Term&);

} // namespace proofline::transformation::deploy::tail
