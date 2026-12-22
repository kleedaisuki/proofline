#include "proofline/transformation/canonical.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation {
namespace {
using semantics::Id;
using Index = std::size_t;

struct Entry {
    const CanonicalFacts& facts;
    CanonicalStep step;
    Index owner;
    std::uint64_t epoch;
    bool barrier;
    bool observable;
    bool folded{};
    Index uses{};

    [[nodiscard]] bool
    plain() const {
        return !barrier && std::holds_alternative<std::monostate>(step.replacement);
    }

    [[nodiscard]] bool
    internal_to(const Entry& root) const {
        return plain() && !observable && uses == 1 && epoch == root.epoch;
    }
};

// One plan owns the evolving use graph. Stable input indices outlive every
// contraction; the only renumbering happens when publishing the final steps.
class CanonicalGraph {
    std::vector<Entry> rows_;
    CanonicalPlan plan_;
    bool changed_{};

    void
    account(const CapturedBoundary& boundary) {
        std::unordered_set<ValueNumber> inputs;
        std::unordered_map<ValueNumber, double> parameters;
        for (const Entry& row : rows_) {
            const CanonicalFacts& op = row.facts;
            if (op.gather) {
                const auto [vn, bytes] = *op.gather;
                const auto found = boundary.parameters.find(vn);
                const double capacity = found == boundary.parameters.end() ? bytes : found->second;
                parameters[vn] = std::min(capacity, parameters[vn] + bytes);
            }
            for (const ValueNumber base : op.bases) {
                if (const auto input = boundary.inputs.find(base); input != boundary.inputs.end()) {
                    if (inputs.insert(base).second)
                        plan_.input_bytes += input->second;
                } else if (!op.gather || op.gather->first != base) {
                    if (const auto param = boundary.parameters.find(base);
                        param != boundary.parameters.end())
                        parameters[base] = param->second;
                }
            }
        }
        for (const auto& [vn, bytes] : parameters)
            plan_.parameter_bytes += bytes;
    }

    void
    contract(Index anchor, Index member) {
        if (anchor == member)
            return;
        Entry& root = rows_[anchor];
        Entry& child = rows_[member];
        child.owner = anchor;
        changed_ = true;
        root.observable |= child.observable;
        root.step.members.push_back(child.step.anchor);
        root.step.parents
            .insert(root.step.parents.end(), child.step.parents.begin(), child.step.parents.end());
    }

    void
    reconnect() {
        changed_ = false;
        for (Entry& row : rows_)
            row.uses = 0;
        for (Index i = 0; i < rows_.size(); ++i) {
            Entry& row = rows_[i];
            if (row.owner != i)
                continue;
            std::vector<Index>& parents = row.step.parents;
            for (Index& parent : parents)
                parent = rows_[parent].owner;
            std::erase(parents, i);
            std::sort(parents.begin(), parents.end());
            parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
            for (const Index parent : parents) {
                if (parent >= i)
                    throw std::logic_error("Canonical contraction created a forward dependency");
                ++rows_[parent].uses;
            }
        }
    }

    static bool
    attention_product(const Entry& node) {
        const auto& shapes = node.facts.shapes;
        return node.plain()
               && node.facts.attention_product
               && !node.facts.parameter_gradient
               && shapes.size() >= 2
               && shapes[0].size() >= 2
               && shapes[1].size() >= 2;
    }

public:
    CanonicalGraph(
        const semantics::Region& region,
        std::span<const CanonicalFacts> facts,
        const CapturedBoundary* boundary
    ) {
        if (region.operations().size() != facts.size())
            throw std::invalid_argument("Canonical region and node facts differ in length");
        std::unordered_set<Id> live;
        if (boundary) {
            const auto roots = region.live();
            live.insert(roots.begin(), roots.end());
            plan_.pruned = facts.size() - live.size();
        }
        rows_.reserve(facts.size() - plan_.pruned);
        plan_.source_to_step.reserve(rows_.capacity());
        std::uint64_t epoch = 0;
        Index pos = 0;
        for (const auto& op : region.operations()) {
            const CanonicalFacts& traits = facts[pos++];
            if (op.barrier)
                ++epoch;
            if (boundary && !live.contains(op.id))
                continue;
            const Index i = rows_.size();
            plan_.source_to_step.emplace(op.id, i);
            CanonicalStep step{op.id, {op.id}, {}, {}};
            for (Id parent : op.parents) {
                const Index p = plan_.source_to_step.at(parent);
                step.parents.push_back(p);
                ++rows_[p].uses;
            }
            rows_.push_back({traits, std::move(step), i, epoch, op.barrier, op.observable});
        }
        if (boundary)
            account(*boundary);
    }

    void
    attention() {
        for (Index i = rows_.size(); i-- > 0;) {
            Entry& av = rows_[i];
            if (av.owner != i || !attention_product(av))
                continue;
            for (const Index sm : av.step.parents) {
                const Entry& softmax = rows_[sm];
                if (!softmax.facts.softmax
                    || !softmax.internal_to(av)
                    || softmax.step.parents.size() != 1)
                    continue;
                Index cursor = softmax.step.parents.front();
                std::vector<Index> members{sm};
                bool causal = false;
                while (rows_[cursor].internal_to(av)) {
                    const Entry& mid = rows_[cursor];
                    if ((!mid.facts.scale && !mid.facts.mask)
                        || mid.facts.parameter_gradient
                        || mid.step.parents.size() != 1)
                        break;
                    causal |= mid.facts.mask;
                    members.push_back(cursor);
                    cursor = mid.step.parents.front();
                }
                const Entry& qk = rows_[cursor];
                if (!attention_product(qk) || !qk.internal_to(av))
                    continue;
                const auto& q = qk.facts.shapes[0];
                const auto& kt = qk.facts.shapes[1];
                const auto& p = av.facts.shapes[0];
                const auto& v = av.facts.shapes[1];
                if (kt[kt.size() - 2] != q.back()
                    || v[v.size() - 2] != kt.back()
                    || p[p.size() - 2] != q[q.size() - 2]
                    || p.back() != kt.back())
                    continue;
                members.push_back(cursor);
                for (const Index idx : qk.step.parents) {
                    const Entry& scale = rows_[idx];
                    if (scale.internal_to(av)
                        && scale.facts.scale
                        && !scale.facts.parameter_gradient
                        && scale.facts.shapes.size() == 1)
                        members.push_back(idx);
                }
                av.step.replacement = AttentionPattern{qk.step.anchor, causal};
                for (const Index member : members)
                    contract(i, member);
                break;
            }
        }
        if (changed_)
            reconnect();
    }

    void
    fold_normalization() {
        for (Index i = 0; i < rows_.size(); ++i) {
            const Entry& bn = rows_[i];
            if (bn.owner != i
                || !bn.plain()
                || !bn.facts.normalization
                || bn.step.parents.size() != 1)
                continue;
            const Index parent = bn.step.parents.front();
            Entry& prev = rows_[parent];
            if (!prev.internal_to(bn) || !prev.facts.linear_or_convolution)
                continue;
            const double param = bn.facts.parameter_bytes;
            const double extra = prev.facts.bias ? 0. : param / 2.;
            plan_.parameter_bytes = std::max(0., plan_.parameter_bytes - param + extra);
            plan_.folds.push_back({prev.step.anchor, bn.step.anchor, extra});
            prev.folded = true;
            prev.observable |= bn.observable;
            rows_[i].owner = parent;
        }
        if (!plan_.folds.empty())
            reconnect();
    }

    void
    products(double write_cost, const expression::Expression& contraction) {
        std::vector<compiler::Product> products;
        std::vector<Index> source;
        std::vector<std::optional<Index>> positions(rows_.size());
        for (Index i = 0; i < rows_.size(); ++i) {
            const Entry& row = rows_[i];
            if (row.owner != i || !row.plain() || row.folded || !row.facts.product)
                continue;
            const MatrixProduct& m = *row.facts.product;
            compiler::Product op{m.rows, m.inner, m.columns, m.batch, {}, {}};
            for (Index parent : row.step.parents) {
                const Entry& p = rows_[parent];
                if (!positions[parent] || !p.internal_to(row))
                    continue;
                const MatrixProduct& child = *p.facts.product;
                if (child.batch != m.batch)
                    continue;
                bool left = child.rows == m.rows && child.columns == m.inner;
                bool right =
                    !m.implicit_transpose && child.rows == m.inner && child.columns == m.columns;
                const auto& values = p.facts.results;
                const auto& inputs = row.facts.operands;
                // Older DAGs use dimensions alone. With value identity, views and
                // repeats are explicit barriers even for square operands.
                if (!values.empty() && inputs.size() >= 2) {
                    const auto matches = [&](ValueNumber id) {
                        return std::find(values.begin(), values.end(), id) != values.end();
                    };
                    const bool lhs = matches(inputs[0]), rhs = matches(inputs[1]);
                    if (lhs == rhs)
                        continue;
                    left &= lhs;
                    right &= rhs;
                }
                if (left && !op.left)
                    op.left = positions[parent];
                else if (right && !op.right)
                    op.right = positions[parent];
            }
            positions[i] = products.size();
            products.push_back(op);
            source.push_back(i);
        }
        if (products.size() < 2)
            return;
        for (auto& tree : compiler::plan_products(products, write_cost, contraction)) {
            const Index anchor = source[tree.root];
            rows_[anchor].step.replacement =
                ProductPattern{std::move(tree.dimensions), std::move(tree.plan)};
            for (Index member : tree.members)
                contract(anchor, source[member]);
        }
        if (changed_)
            reconnect();
    }

    void
    projections(Index minimum) {
        ProjectionGroups<Index> groups;
        for (Index i = 0; i < rows_.size(); ++i) {
            const Entry& row = rows_[i];
            if (row.owner != i || !row.plain() || !row.facts.projection)
                continue;
            ProjectionKey key = *row.facts.projection;
            key.epoch = row.epoch;
            key.parents.clear();
            for (Index p : row.step.parents)
                key.parents.push_back(rows_[p].step.anchor);
            groups.append(std::move(key), i);
        }
        for (const auto& siblings : groups.groups()) {
            if (siblings.size() < minimum)
                continue;
            const Index anchor = siblings.front();
            rows_[anchor].step.replacement = ProjectionPattern{};
            for (Index sibling : siblings)
                contract(anchor, sibling);
        }
        if (changed_)
            reconnect();
    }

    CanonicalPlan
    finish() {
        plan_.steps.reserve(rows_.size());
        std::vector<Index> compact(rows_.size());
        for (Index i = 0; i < rows_.size(); ++i) {
            Entry& row = rows_[i];
            if (row.owner != i)
                continue;
            compact[i] = plan_.steps.size();
            for (Index& parent : row.step.parents)
                parent = compact[parent];
            plan_.steps.push_back(std::move(row.step));
        }
        // A folded normalization may itself get packed into an earlier
        // projection. Follow the contraction lineage to the final operation.
        for (auto& [id, index] : plan_.source_to_step) {
            while (index != rows_[index].owner)
                index = rows_[index].owner;
            index = compact[index];
        }
        return std::move(plan_);
    }
};
} // namespace

CanonicalPlan
plan_canonical(
    const semantics::Region& region,
    std::span<const CanonicalFacts> facts,
    const CanonicalPolicy& policy,
    const expression::Expression& contraction,
    const CapturedBoundary* boundary
) {
    CanonicalGraph graph(region, facts, boundary);
    if (policy.attention)
        graph.attention();
    if (policy.fold_batch_norm)
        graph.fold_normalization();
    if (policy.reassociate)
        graph.products(policy.write_cost, contraction);
    if (policy.group_projections)
        graph.projections(policy.projection_min_count);
    return graph.finish();
}
} // namespace proofline::transformation
