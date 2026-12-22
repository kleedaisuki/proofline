#include "proofline/transformation/attention_pattern.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace proofline::transformation::attention {
Role
role(std::string_view name) noexcept {
    if (name == "bmm" || name == "matmul")
        return Role::Product;
    if (name == "softmax" || name == "_softmax" || name == "_safe_softmax")
        return Role::Probability;
    if (name == "mul" || name == "div" || name == "true_divide")
        return Role::Scale;
    if (name == "add" || name == "sub")
        return Role::Bias;
    if (name == "masked_fill" || name == "where")
        return Role::Mask;
    if (name == "clamp" || name == "hardtanh" || name == "minimum" || name == "maximum")
        return Role::Bound;
    if (name == "tanh")
        return Role::Softcap;
    return Role::Other;
}

namespace {
using semantics::Operation;
using Index = std::unordered_map<Id, Facts>;

bool
product(const Operation& op, const Facts& facts) {
    return facts.gemm && !facts.trainable && role(op.name) == Role::Product;
}

bool
modifier(const Operation& op, const Facts& facts) {
    const Role kind = role(op.name);
    if (kind == Role::Bias)
        return true;
    if (facts.trainable)
        return false;
    if (kind == Role::Scale)
        return facts.scalar.has_value();
    if (op.name == "minimum" || op.name == "maximum")
        return facts.operands.size() <= 1;
    return kind == Role::Mask || kind == Role::Bound || kind == Role::Softcap;
}

Operand const&
operand(const Facts& facts, std::size_t index) {
    static const Operand external{};
    return index < facts.operands.size() ? facts.operands[index] : external;
}

Id
product_of(std::span<const Id> dims) {
    Id result = 1;
    for (const Id dim : dims) {
        if (dim < 0 || (dim && result > std::numeric_limits<Id>::max() / dim))
            throw std::invalid_argument("attention head count outside int64 range");
        result *= dim;
    }
    return result;
}

Id
heads(const Shape& shape) {
    return product_of(std::span(shape).first(shape.size() - 2));
}

void
unique_push(Ids& ids, Id id) {
    if (std::ranges::find(ids, id) == ids.end())
        ids.push_back(id);
}

class Matcher {
public:
    Matcher(const semantics::Region& region, const Index& descriptors, std::span<const Id> active)
        : region_(region),
          facts_(descriptors),
          active_(active.begin(), active.end()) {
        for (const Id id : active)
            for (const Id input : region.at(id).inputs)
                ++uses_[input];
    }

    void
    propose(Id id, double bytes, std::vector<Pattern>& results) const {
        const Operation& av = region_.at(id);
        const Facts& value = facts_.at(id);
        if (!product(av, value) || !matrix_operands(value) || value.operands[0].view_changed)
            return;
        const Operation* sm = probabilities(av, value);
        if (!sm || sm->parents.empty() || operand(facts_.at(sm->id), 0).view_changed)
            return;
        Pattern match{};
        match.anchor = id;
        const Operation* qk = lookup(sm->parents.front());
        // The score region allows at most six intermediate operations.
        while (qk && !product(*qk, facts_.at(qk->id))) {
            const Facts& f = facts_.at(qk->id);
            if (match.score.size() >= 6 || !internal(*qk) || !modifier(*qk, f))
                return;
            const Operation* parent = score_parent(*qk, f);
            if (!parent)
                return;
            for (const Operand& arg : f.operands)
                if (arg.producer == parent->id && arg.view_changed)
                    return;
            annotate(*qk, f, parent->id, match);
            match.score.push_back(qk->id);
            qk = parent;
        }
        if (!qk || !internal(*qk))
            return;
        const Facts& query = facts_.at(qk->id);
        if (!matrix_operands(query))
            return;
        const Shape& q = query.operands[0].shape;
        const Shape& kt = query.operands[1].shape;
        const Shape& p = value.operands[0].shape;
        const Shape& v = value.operands[1].shape;
        const Id nq = q[q.size() - 2], dk = q.back(), nk = kt.back(), dv = v.back();
        if (kt[kt.size() - 2] != dk
            || v[v.size() - 2] != nk
            || p[p.size() - 2] != nq
            || p.back() != nk)
            return;

        match.query = q;
        match.key = kt;
        std::swap(match.key.back(), match.key[kt.size() - 2]);
        match.value = v;
        match.batch = q.size() >= 4 ? product_of(std::span(q).first(q.size() - 3)) : 1;
        match.heads = heads(q);
        match.queries_per_batch = q.size() >= 4 ? q[q.size() - 3] : match.heads;
        match.key_heads = heads(kt);
        match.value_heads = heads(v);
        match.keys_per_batch = kt.size() >= 4 ? kt[kt.size() - 3] : match.key_heads;
        match.values_per_batch = v.size() >= 4 ? v[v.size() - 3] : match.value_heads;
        const bool same = match.keys_per_batch == match.values_per_batch;
        match.kv_per_batch = same ? match.keys_per_batch : match.queries_per_batch;
        match.kv_heads =
            same && match.key_heads == match.value_heads ? match.key_heads : match.heads;
        match.alias_qk =
            query.operands[0].producer && query.operands[0].producer == query.operands[1].producer;
        match.query_gradient = query.operands[0].gradient.value_or(true);
        match.key_gradient = query.operands[1].gradient.value_or(true);
        match.value_gradient = value.operands[1].gradient.value_or(true);
        match.score_bytes = static_cast<double>(match.heads) * nq * nk * bytes;

        const Id inferred =
            query.inferred_heads == value.inferred_heads ? query.inferred_heads.value_or(0) : 0;
        Ids expansions;
        if (inferred > 0
            && inferred < match.queries_per_batch
            && match.queries_per_batch % inferred == 0) {
            for (const Facts* f : {&query, &value})
                for (const Id candidate : f->expansions)
                    if (const Operation* parent = lookup(candidate); parent && internal(*parent))
                        unique_push(expansions, candidate);
        }
        for (const Id pid : qk->parents) {
            const Operation* before = lookup(pid);
            if (!before
                || !internal(*before)
                || role(before->name) != Role::Scale
                || std::ranges::find(expansions, pid) != expansions.end())
                continue;
            const Facts& fact = facts_.at(pid);
            if (fact.scalar && !fact.trainable && fact.operands.size() == 1)
                match.prescale.push_back(pid);
        }
        std::ranges::sort(match.prescale);
        std::ranges::reverse(match.score);
        scales(match);
        match.members = {id, sm->id, qk->id};
        match.members.insert(match.members.end(), match.prescale.begin(), match.prescale.end());
        match.members.insert(match.members.end(), match.score.begin(), match.score.end());

        const auto emit = [&](Pattern result, bool packed) {
            if (packed) {
                result.members.insert(result.members.end(), expansions.begin(), expansions.end());
                result.keys_per_batch = result.values_per_batch = result.kv_per_batch = inferred;
                result.key_heads = result.value_heads = result.kv_heads =
                    product_of(std::array{match.batch, inferred});
                for (Shape* shape : {&result.key, &result.value})
                    if (shape->size() >= 3)
                        (*shape)[shape->size() - 3] = inferred;
            }
            std::ranges::sort(result.members);
            result.members.erase(
                std::unique(result.members.begin(), result.members.end()),
                result.members.end()
            );
            result.query_inputs = outside(result, query.operands[0].producer);
            result.key_inputs = outside(result, query.operands[1].producer);
            result.value_inputs = outside(result, value.operands[1].producer);
            std::erase_if(result.mask_inputs, [&](Id m) {
                return std::ranges::binary_search(result.members, m);
            });
            double traffic = 0.;
            for (const Id member : result.members)
                traffic += facts_.at(member).traffic;
            const double elements = static_cast<double>(match.heads) * nq * dk
                                    + static_cast<double>(result.key_heads) * nk * dk
                                    + static_cast<double>(result.value_heads) * nk * dv
                                    + static_cast<double>(match.heads) * nq * dv;
            result.eliminated_bytes = std::max(0., traffic - elements * bytes);
            results.push_back(std::move(result));
        };
        if (!expansions.empty())
            emit(match, true);
        emit(match, inferred > 0 && query.expansions.empty() && value.expansions.empty());
    }

private:
    bool
    internal(const Operation& op) const {
        const auto it = uses_.find(op.id);
        return !op.observable && it != uses_.end() && it->second == 1;
    }

    static bool
    matrix_operands(const Facts& f) {
        return f.operands.size() >= 2
               && f.operands[0].shape.size() >= 2
               && f.operands[1].shape.size() >= 2;
    }

    const Operation*
    lookup(std::optional<Id> id) const {
        return id && active_.contains(*id) ? &region_.at(*id) : nullptr;
    }

    const Operation*
    probabilities(const Operation& av, const Facts& f) const {
        const auto valid = [&](const Operation* candidate) {
            return candidate
                   && role(candidate->name) == Role::Probability
                   && facts_.at(candidate->id).last_dim
                   && internal(*candidate);
        };
        if (f.has_operand_map) {
            const Operation* first = lookup(f.operands[0].producer);
            return valid(first) && f.operands[0].producer != f.operands[1].producer ? first
                                                                                    : nullptr;
        }
        for (const Id p : av.parents)
            if (const auto* parent = lookup(p); valid(parent))
                return parent;
        return nullptr;
    }

    const Operation*
    score_parent(const Operation& op, const Facts& f) const {
        if (op.name == "masked_fill" && !f.operands.empty())
            if (const auto* score = lookup(f.operands.front().producer))
                return score;
        const Operation* best = nullptr;
        const auto visit = [&](std::optional<Id> pid) {
            const Operation* item = lookup(pid);
            if (item
                && (!best || facts_.at(item->id).output_bytes > facts_.at(best->id).output_bytes))
                best = item;
        };
        if (op.name == "where" && f.has_operand_map) {
            for (std::size_t i = 1; i < f.operands.size(); ++i)
                visit(f.operands[i].producer);
        } else {
            for (const Id p : op.parents)
                visit(p);
        }
        return best;
    }

    void
    annotate(const Operation& op, const Facts& f, Id score, Pattern& match) const {
        const bool mask = role(op.name) == Role::Mask;
        const bool bias = role(op.name) == Role::Bias;
        if (!mask && !bias)
            return;
        if (f.causal) {
            match.causal = true;
            return;
        }
        if (bias) {
            if (f.operands.size() < 2)
                return;
            match.bias = true;
            match.mask_bytes += f.parameter_bytes;
            for (const Operand& arg : f.operands) {
                if (arg.producer == score)
                    continue;
                match.mask_gradient |= arg.parameter || arg.gradient.value_or(false);
                if (match.bias_shape.empty())
                    match.bias_shape = arg.shape;
            }
        } else
            match.mask = true;
        for (const double external : f.external_bytes)
            match.mask_bytes += external;
        for (const Id p : op.parents) {
            if (p == score)
                continue;
            match.mask_bytes += facts_.at(p).output_bytes;
            unique_push(match.mask_inputs, p);
        }
    }

    void
    scales(Pattern& match) const {
        std::vector<double> factors;
        bool middle = false;
        const auto add = [&](Id id, bool before) {
            const std::string& op = region_.at(id).name;
            if (op == "tanh")
                match.softcap = true;
            if (role(op) != Role::Scale)
                return;
            const double value = *facts_.at(id).scalar;
            if (op != "mul" && value == 0.)
                return;
            if (match.softcap) {
                if (op == "mul")
                    match.cap = value;
            } else {
                factors.push_back(op == "mul" ? value : 1. / value);
                middle |= !before;
            }
        };
        for (const Id id : match.prescale)
            add(id, true);
        for (const Id id : match.score)
            add(id, false);
        // Only a score-side reciprocal belongs to a softcap. A factor
        // applied to Q or K before the contraction remains part of scale.
        if (match.cap && middle && std::abs(factors.back() * *match.cap - 1.) < 1e-4)
            factors.pop_back();
        for (const double factor : factors)
            match.scale *= factor;
    }

    Ids
    outside(const Pattern& match, std::optional<Id> id) const {
        if (!id)
            return {};
        Ids stack{*id}, result;
        std::unordered_set<Id> seen;
        while (!stack.empty()) {
            const Id current = stack.back();
            stack.pop_back();
            if (!seen.insert(current).second)
                continue;
            if (!std::ranges::binary_search(match.members, current))
                result.push_back(current);
            else {
                const Ids& parents = region_.at(current).parents;
                stack.insert(stack.end(), parents.begin(), parents.end());
            }
        }
        return result;
    }

    const semantics::Region& region_;
    const Index& facts_;
    std::unordered_set<Id> active_;
    std::unordered_map<Id, std::size_t> uses_;
};
} // namespace

std::vector<Pattern>
recognize(
    const semantics::Region& region,
    const std::unordered_map<Id, Facts>& facts,
    std::span<const Id> active,
    double bytes
) {
    const Matcher matcher(region, facts, active);
    std::vector<Pattern> result;
    for (auto it = active.rbegin(); it != active.rend(); ++it)
        matcher.propose(*it, bytes, result);
    return result;
}
} // namespace proofline::transformation::attention
