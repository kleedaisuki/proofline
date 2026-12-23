#pragma once

#include "proofline/transformation/equality.hpp"

#include <deque>
#include <limits>

namespace proofline::transformation::equality::detail {

struct EquivalenceClass {
    Id parent;
    Shape shape;
    bool constant;
    std::vector<Term> nodes;
};

struct Statistics {
    std::size_t classes{}, nodes{};
    bool operator==(const Statistics&) const = default;
};

// Keep class records stable while matching inserts intermediate terms.
// Pending replacements merge only at an iteration boundary.
class EGraph {
public:
    EGraph(const TensorExpression& expression, std::size_t max_nodes);
    std::size_t saturate(const RewritePolicy& policy, bool precompute_constants);
    [[nodiscard]] Statistics stats() const;

    [[nodiscard]] const EquivalenceClass&
    operator[](Id id) const {
        return classes_.at(id);
    }

    [[nodiscard]] std::size_t
    size() const {
        return classes_.size();
    }

    [[nodiscard]] Id
    root() const {
        return canonical(root_);
    }

private:
    static constexpr Id missing = std::numeric_limits<Id>::max();
    std::deque<EquivalenceClass> classes_;
    std::map<Term, Id> lookup_;
    std::size_t limit_;
    Id root_{};
    std::vector<std::pair<Id, Term>> pending_;
    std::vector<std::pair<Id, Id>> identities_;

    [[nodiscard]] Id canonical(Id id) const;
    Id intern(Term term, const Shape& shape, bool constant);
    bool merge(Id a, Id b);
    void rebuild();
    void lift_scales(bool transpose, bool precompute);
    void match(Id group, const Term& term, const RewritePolicy& policy);
};
} // namespace proofline::transformation::equality::detail
