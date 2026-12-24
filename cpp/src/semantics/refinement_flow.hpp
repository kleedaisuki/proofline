#pragma once

#include "link_workload.hpp"
#include "proofline/semantics/refinement.hpp"
#include "refinement_predicates.hpp"

#include <array>

namespace proofline::semantics::refinement {

using Table = std::map<Id, TensorFacts>;

// The linker supplies the ordinary operation transfer and call-edge result
// between read() and define(). The source-only projection uses the same flow
// with no external argument, state, or callee observations.
class Flow {
public:
    Flow(
        const Function& function,
        const Table& facts,
        Refinements& output,
        const workload::Aggregates& returned,
        const InputStrides& arguments
    );
    [[nodiscard]] std::span<const TensorFacts> read(const Term& term);
    bool define(
        const Term& term,
        TensorFacts& result,
        const Member* member,
        const RefinedType* returned = nullptr
    );
    [[nodiscard]] bool scoped() const;

private:
    struct Scope {
        std::map<Id, RefinedType> overrides;
        Attributes symbols;
        std::map<Id, bool> decisions;
        std::vector<Predicate> excluded;
        std::vector<Predicate> equalities;
        std::map<Id, Id> writes;
        bool dead{};
    };

    const Function& function_;
    const Table& facts_;
    Refinements& output_;
    const workload::Aggregates& returned_;
    const InputStrides& arguments_;
    std::unordered_map<Id, const Term*> terms_;
    std::unordered_map<Id, const Block*> blocks_;
    std::unordered_map<Id, std::vector<Id>> aliases_;
    std::unordered_map<Id, Id> storage_;
    std::unordered_map<Id, Scope> scopes_;
    std::map<std::pair<Id, Id>, Scope> starts_;
    std::map<std::pair<Id, Id>, std::array<std::optional<Id>, 2>> arms_;
    std::vector<const RefinedType*> operands_;
    std::vector<TensorFacts> arguments_at_use_;
    bool scoped_{};

    [[nodiscard]] Scope& scope(Id block);
    [[nodiscard]] const RefinedType& lookup(const Scope& scope, Id value) const;
    [[nodiscard]] std::optional<bool> truth(const Scope& scope, Id condition) const;
    [[nodiscard]] std::optional<Predicate> test(const Scope& scope, const Term& term) const;
    [[nodiscard]] std::optional<bool> known(const Scope& scope, const Predicate& check) const;
    void propagate(Scope& scope, Id seed);
    void assume(Scope& scope, Id condition, bool truth);
    void invalidate(const Term& term, Id destination);
};

[[nodiscard]] Refinements invariants(const Function& function);
[[nodiscard]] RefinedType join(Id result, const RefinedType& left, const RefinedType& right);

} // namespace proofline::semantics::refinement
