#include "equivalence.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::transformation::equality::detail {

namespace {
void
check_arity(const Term& term) {
    const std::string& op = term.op;
    const std::size_t n = term.inputs.size();
    if (((op == "matmul"
          || op == "strassen_matmul"
          || op == "scale"
          || op == "bias_add"
          || op == "add")
         && n != 2)
        || ((op == "kronecker_vec_fast" || op == "kronecker_dense") && n != 3)
        || (op == "transpose" && n != 1)
        || (op == "rmsnorm" && n != 1 && n != 2)
        || (op == "layernorm" && n != 1 && n != 3))
        throw std::invalid_argument("Wrong operand count for " + op);
}
} // namespace

EGraph::EGraph(const TensorExpression& expression, std::size_t max_nodes)
    : limit_(max_nodes) {
    std::vector<Id> slots;
    for (const Value& value : expression.values) {
        Term term = value.term;
        if (value.shape.empty() || std::ranges::find(value.shape, 0) != value.shape.end())
            throw std::invalid_argument("Expected a positive tensor shape");
        check_arity(term);
        for (Id& child : term.inputs) {
            if (child >= slots.size())
                throw std::invalid_argument(
                    "Tensor expression references a missing or later operand"
                );
            child = slots[child];
        }
        for (const auto& [key, number] : term.attributes)
            if (!std::isfinite(number))
                throw std::invalid_argument("Invalid tensor attribute " + key);
        if (term.op == "transpose" && classes_[term.inputs[0]].shape.size() < 2)
            throw std::invalid_argument("Transpose requires rank >= 2");
        const Id id = intern(std::move(term), value.shape, value.constant);
        if (id == missing)
            throw std::invalid_argument("Expression exceeded TensorEGraph max_nodes budget");
        slots.push_back(id);
    }
    if (expression.root >= slots.size())
        throw std::invalid_argument("Invalid tensor root");
    root_ = slots[expression.root];
}

Id
EGraph::canonical(Id id) const {
    while (classes_[id].parent != id)
        id = classes_[id].parent;
    return id;
}

Id
EGraph::intern(Term term, const Shape& shape, bool constant) {
    for (Id& child : term.inputs)
        child = canonical(child);
    if (const auto it = lookup_.find(term); it != lookup_.end()) {
        const Id id = canonical(it->second);
        if (classes_[id].shape != shape)
            throw std::invalid_argument("Conflicting tensor shapes for " + term.op);
        classes_[id].constant |= constant;
        return id;
    }
    const Id id = classes_.size();
    if (id >= limit_)
        return missing;
    lookup_.emplace(term, id);
    classes_.push_back({id, shape, constant, {std::move(term)}});
    return id;
}

bool
EGraph::merge(Id a, Id b) {
    a = canonical(a);
    b = canonical(b);
    if (a == b)
        return false;
    if (classes_[a].nodes.size() < classes_[b].nodes.size())
        std::swap(a, b);
    EquivalenceClass& winner = classes_[a];
    EquivalenceClass& other = classes_[b];
    if (winner.shape != other.shape)
        throw std::invalid_argument("Cannot merge incompatible tensor shapes");
    other.parent = a;
    winner.constant |= other.constant;
    for (Term& node : other.nodes)
        winner.nodes.push_back(std::move(node));
    other.nodes.clear();
    return true;
}

void
EGraph::rebuild() {
    // A union can expose congruent parents even when the parents did not match
    // any rewrite. Rebuild the table after each batch, keeping insertion order
    // within classes as the deterministic extraction tie breaker.
    bool changed;
    do {
        lookup_.clear();
        std::vector<std::pair<Id, Id>> collisions;
        for (Id id = 0; id < size(); ++id) {
            for (Term& node : classes_[id].nodes)
                for (Id& child : node.inputs)
                    child = canonical(child);
            std::erase_if(classes_[id].nodes, [&](const Term& node) {
                const auto [it, fresh] = lookup_.emplace(node, id);
                if (!fresh && it->second != id)
                    collisions.emplace_back(it->second, id);
                return !fresh && it->second == id;
            });
        }
        changed = false;
        for (const auto& [a, b] : collisions)
            changed |= merge(a, b);
    } while (changed);
}

Statistics
EGraph::stats() const {
    Statistics counts;
    for (const EquivalenceClass& group : classes_) {
        counts.classes += !group.nodes.empty();
        counts.nodes += group.nodes.size();
    }
    return counts;
}

void
EGraph::lift_scales(bool transpose, bool precompute) {
    // Orient input scales once on the topological source DAG. Saturation
    // can then push them down either arm of any reassociated product. Lifting
    // again on generated products enumerates permutations of the same factors.
    if (std::ranges::none_of(classes_, [](const EquivalenceClass& group) {
            return group.nodes.front().op == "scale";
        }))
        return;

    struct Scaled {
        Id factor = missing, value = missing;
        bool escapes{};
    };

    std::vector<Scaled> lifted(size());
    lifted[root_].escapes = true;
    const auto linear = [&](const Term& term) {
        return term.op == "matmul" || term.op == "scale" || (transpose && term.op == "transpose");
    };
    for (const EquivalenceClass& group : classes_) {
        const Term& term = group.nodes.front();
        if (!linear(term))
            for (const Id input : term.inputs)
                lifted[input].escapes = true;
    }
    const auto combine = [&](Id lhs, Id rhs) {
        if (lhs == missing)
            return rhs;
        return intern({"scale", {lhs, rhs}}, {1}, classes_[lhs].constant && classes_[rhs].constant);
    };
    for (Id id = 0; id < lifted.size(); ++id) {
        const auto& group = classes_[id];
        // A precomputed weight already carries its own scale for free.
        if (precompute && group.constant)
            continue;
        const Term& term = group.nodes.front();
        if (!linear(term))
            continue;
        Scaled& result = lifted[id];
        if (term.op == "scale") {
            const Scaled& child = lifted[term.inputs[1]];
            if (child.factor == missing) {
                result.factor = term.inputs[0];
                result.value = term.inputs[1];
                continue;
            }
            result.factor = combine(term.inputs[0], child.factor);
            result.value = child.value;
        } else {
            Term base = term;
            bool constant = true;
            for (Id& input : base.inputs) {
                const Scaled& child = lifted[input];
                if (child.factor != missing) {
                    result.factor = combine(result.factor, child.factor);
                    input = child.value;
                }
                constant &= classes_[input].constant;
            }
            if (result.factor == missing)
                continue;
            result.value = intern(std::move(base), group.shape, constant);
            if (result.value == missing)
                result.factor = missing;
        }
        // One alternative per observable region exit, not every prefix.
        if (result.escapes && result.factor != missing)
            pending_.emplace_back(id, Term{"scale", {result.factor, result.value}});
    }
}

std::size_t
EGraph::saturate(const RewritePolicy& policy, bool precompute_constants) {
    std::size_t applications = 0;
    for (std::size_t iteration = 0; iteration < policy.iterations; ++iteration) {
        const std::size_t n = size();
        if (iteration == 0 && policy.rules.contains("absorb_scale"))
            lift_scales(policy.rules.contains("transpose_matmul"), precompute_constants);
        for (Id id = 0; id < n; ++id)
            for (const Term& term : classes_[id].nodes)
                match(id, term, policy);
        bool merged = false;
        for (auto& [id, term] : pending_) {
            const EquivalenceClass& group = classes_[canonical(id)];
            const Id result = intern(std::move(term), group.shape, group.constant);
            if (result != missing) {
                merged |= merge(id, result);
                ++applications;
            }
        }
        pending_.clear();
        // An identity can equate two existing values without allocating a node.
        // Defer this union as well: merge moves the nodes we just traversed.
        for (const auto& [source, result] : identities_) {
            if (merge(source, result)) {
                merged = true;
                ++applications;
            }
        }
        identities_.clear();
        // Congruence can change even when a new class and a union balance
        // out in the aggregate statistics.
        if (merged)
            rebuild();
        else if (size() == n)
            break;
    }
    return applications;
}

void
EGraph::match(Id id, const Term& term, const RewritePolicy& policy) {
    const auto enabled = [&](const char* name) { return policy.rules.contains(name); };
    const auto propose = [&](Term replacement) {
        if (std::ranges::find(replacement.inputs, missing) == replacement.inputs.end())
            pending_.emplace_back(id, std::move(replacement));
    };
    const auto alternative = [&](const char* op) {
        Term copy = term;
        copy.op = op;
        propose(std::move(copy));
    };
    const auto matrix = [&](Id a, Id b) {
        const Shape& left = classes_[a].shape;
        const Shape& right = classes_[b].shape;
        if (left.size() < 2 || right.size() < 2 || left.back() != right[right.size() - 2])
            return missing;
        // A rank-two factor is shared across every batch (e.g. projections
        // of a token sequence). Only a batched factor supplies a prefix.
        if (left.size() > 2
            && right.size() > 2
            && !std::equal(left.begin(), left.end() - 2, right.begin(), right.end() - 2))
            return missing;
        Shape output = left.size() >= right.size() ? left : right;
        output[output.size() - 2] = left[left.size() - 2];
        output.back() = right.back();
        return intern(
            {"matmul", {a, b}, {}, "matmul_reassoc"},
            output,
            classes_[a].constant && classes_[b].constant
        );
    };
    const auto transpose = [&](Id arg) {
        Shape output = classes_[arg].shape;
        if (output.size() < 2)
            return missing;
        std::iter_swap(output.end() - 1, output.end() - 2);
        // Avoid spending a search slot on T(T(X)) when expanding (W @ X.T).T.
        // Both transposes in this IR exchange the final two axes.
        for (const Term& node : classes_[arg].nodes)
            if (node.op == "transpose")
                return node.inputs.front();
        return intern({"transpose", {arg}}, output, classes_[arg].constant);
    };
    const std::string& op = term.op;
    if (op == "transpose" && enabled("transpose_matmul")) {
        for (const Term& inner : classes_[term.inputs[0]].nodes) {
            if (inner.op == "transpose" && inner.inputs.front() != id)
                identities_.emplace_back(inner.inputs.front(), id);
            else if (inner.op == "matmul")
                propose(
                    {"matmul",
                     {transpose(inner.inputs[1]), transpose(inner.inputs[0])},
                     {},
                     "mla_weight_absorption"}
                );
        }
    }
    if (op == "matmul") {
        const Id lhs = term.inputs[0], rhs = term.inputs[1];
        if (enabled("matmul_reassociate")) {
            for (const Term& left : classes_[lhs].nodes) {
                if (left.op != "matmul")
                    continue;
                const Id bc = matrix(left.inputs[1], rhs);
                if (bc != missing)
                    propose(
                        {"matmul",
                         {left.inputs[0], bc},
                         {},
                         classes_[bc].constant ? "mla_weight_absorption" : "matmul_reassoc"}
                    );
            }
            for (const Term& right : classes_[rhs].nodes) {
                if (right.op != "matmul")
                    continue;
                const Id ab = matrix(lhs, right.inputs[0]);
                if (ab != missing)
                    propose(
                        {"matmul",
                         {ab, right.inputs[1]},
                         {},
                         classes_[ab].constant ? "mla_weight_absorption" : "matmul_reassoc"}
                    );
            }
        }
        const Shape& a = classes_[lhs].shape;
        const Shape& b = classes_[rhs].shape;
        if (enabled("strassen")
            && a.size() == 2
            && b.size() == 2
            && std::min({a[0], a[1], b[1]}) >= policy.strassen_min_size
            && term.attributes.contains("allow_strassen")
            && term.attributes.at("allow_strassen") != 0)
            propose({"strassen_matmul", {lhs, rhs}});

        if (enabled("absorb_affine") && classes_[rhs].constant) {
            for (const Term& norm : classes_[lhs].nodes) {
                const bool rms = norm.op == "rmsnorm" && norm.inputs.size() == 2;
                const bool layer = norm.op == "layernorm" && norm.inputs.size() == 3;
                if (!rms && !layer)
                    continue;
                const Id gamma = norm.inputs[1];
                if (!classes_[gamma].constant || (layer && !classes_[norm.inputs[2]].constant))
                    continue;
                const Id unit = intern({norm.op, {norm.inputs[0]}}, a, false);
                const Id weight = intern({"scale_rows", {gamma, rhs}}, b, true);
                if (rms) {
                    propose({"matmul", {unit, weight}, {}, "norm_gamma_absorb"});
                } else {
                    const Id bias = intern(
                        {"matmul", {norm.inputs[2], rhs}, {}, "layernorm_affine_absorb"},
                        {1, b.back()},
                        true
                    );
                    if (unit == missing || weight == missing || bias == missing)
                        continue;
                    const Id product = intern(
                        {"matmul", {unit, weight}, {}, "layernorm_affine_absorb"},
                        classes_[id].shape,
                        classes_[id].constant
                    );
                    propose({"bias_add", {product, bias}});
                }
            }
        }
    }
    if (op == "add" && enabled("distribute")) {
        for (const Term& left : classes_[term.inputs[0]].nodes) {
            if (left.op != "matmul")
                continue;
            for (const Term& right : classes_[term.inputs[1]].nodes) {
                if (right.op != "matmul")
                    continue;
                for (std::size_t shared : {0, 1}) {
                    if (left.inputs[shared] != right.inputs[shared])
                        continue;
                    const Id a = left.inputs[1 - shared], b = right.inputs[1 - shared];
                    if (classes_[a].shape != classes_[b].shape)
                        continue;
                    const Id sum = intern(
                        {"add", {a, b}},
                        classes_[a].shape,
                        classes_[a].constant && classes_[b].constant
                    );
                    Term product{
                        "matmul",
                        left.inputs,
                        {},
                        shared ? "distributive_factor" : "lora_eval_merge"
                    };
                    product.inputs[1 - shared] = sum;
                    propose(std::move(product));
                }
            }
        }
    }
    if (op == "scale" && enabled("absorb_scale")) {
        const Id factor = term.inputs[0];
        for (const Term& child : classes_[term.inputs[1]].nodes) {
            if (child.op != "matmul")
                continue;
            for (std::size_t side : {0, 1}) {
                const Id input = child.inputs[side];
                const Id scaled = intern(
                    {"scale", {factor, input}},
                    classes_[input].shape,
                    classes_[factor].constant && classes_[input].constant
                );
                Term product{"matmul", child.inputs, {}, "softmax_scale_absorb"};
                product.inputs[side] = scaled;
                propose(std::move(product));
            }
        }
    }
    if (op == "kronecker_dense" && enabled("kronecker_vec"))
        alternative("kronecker_vec_fast");
    if (op == "woodbury_dense_solve"
        && enabled("woodbury")
        && term.attributes.at("r") > 0
        && term.attributes.at("r") < term.attributes.at("d"))
        alternative("woodbury_factored_solve");
    if (op == "conv2d_direct") {
        const double k = term.attributes.at("k");
        if (k == 3 && enabled("winograd_f2"))
            alternative("conv2d_winograd_f2x2");
        if (k == 3 && enabled("winograd_f4"))
            alternative("conv2d_winograd_f4x4");
        if (k >= policy.fft_min_kernel && enabled("fft"))
            alternative("conv2d_fft");
    }
    if (op == "variance_two_pass") {
        if (enabled("welford"))
            alternative("variance_welford");
        if (enabled("single_pass_variance"))
            alternative("variance_one_pass");
    }
}
} // namespace proofline::transformation::equality::detail
