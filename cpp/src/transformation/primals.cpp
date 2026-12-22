#include "proofline/transformation/primals.hpp"
#include "proofline/decimal.hpp"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation {
std::string
primal_value_id(PrimalId id) {
    return "t" + std::to_string(id);
}

std::int64_t
primal_size_bytes(double bytes) {
    const double rounded = decimal::round_scaled(std::max(0., bytes), 1);
    if (rounded >= static_cast<double>(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("primal size exceeds 64-bit range");
    return static_cast<std::int64_t>(rounded);
}

namespace {
using Op = PrimalOperation;
using Id = PrimalId;
using Consumers = std::vector<std::string>;

struct Claim {
    Id node;
    bool dx, dw;
    AdjointRequirements input, parameter;
};

// A transaction spans the whole backward graph: the same boundary value can be
// requested by many VJPs. The first request fixes its owner and insertion order.
class Collection {
    PrimalPlan plan_;
    const std::span<const PrimalKernel> groups_;
    const PrimalRates rates_;
    std::unordered_map<Id, const Op*> index_;
    std::unordered_map<std::string, std::size_t> candidates_;
    std::set<std::tuple<std::string, std::optional<Id>, Id, std::size_t, PrimalShape>> buffers_;
    std::unordered_set<Id> retained_;

    // Replay costs of several outputs of the same kernel share one prefix walk.
    struct Prefix {
        bool pure{true};
        std::unordered_map<Id, double> work;
    };

    std::vector<Prefix> prefixes_;

    const Op&
    node(Id id) const {
        return *index_.at(id);
    }

    ProducerProfile
    producer(const Op& n) const {
        if (!n.producer)
            return {"INPUT", "input", true, false, 0., rates_.alu};
        const auto& group = groups_[*n.producer];
        const auto& backend = group.backend;
        const Prefix& table = prefixes_[*n.producer];
        const bool pure = table.pure && recomputable(n);
        const auto own = table.work.find(n.id);
        double prefix = 0.;
        if (own != table.work.end())
            prefix = own->second;
        else
            for (const Id member : group.members)
                if (member <= n.id)
                    prefix += node(member).work;
        const bool cheap = pure && (backend == "triton_fused" || backend == "triton_sram_2d_tile");
        const bool tensor = backend == "cublas" || backend == "flash_attention";
        double work = prefix == 0 ? n.work : prefix;
        if (work <= 0)
            work = std::max(1., n.output_bytes / std::max(rates_.element_bytes, 1.));
        if (tensor)
            work = backend == "flash_attention" ? group.work : n.work;
        return {group.id, backend, !pure, cheap, work, tensor ? rates_.tensor : rates_.alu};
    }

    void
    claim(PrimalCandidate item) {
        auto& consumers = item.consumer_bwd_kernels;
        std::erase(consumers, std::string{});
        if (consumers.empty())
            return;
        const auto [it, inserted] =
            candidates_.try_emplace(item.tensor_id, plan_.candidates.size());
        if (!inserted) {
            auto& current = plan_.candidates[it->second];
            auto& all = current.consumer_bwd_kernels;
            for (const auto& id : consumers)
                if (std::find(all.begin(), all.end(), id) == all.end())
                    all.push_back(id);
            current.is_mandatory |= item.is_mandatory;
            if (!current.dag_pid)
                current.dag_pid = item.dag_pid;
            return;
        }
        consumers.erase(std::unique(consumers.begin(), consumers.end()), consumers.end());
        item.recompute_w = std::max(0., item.recompute_w);
        item.recompute_f = std::max(1., item.recompute_f);
        plan_.candidates.push_back(std::move(item));
    }

    void
    external(const ExternalPrimal& e, const Consumers& users) {
        claim(
            {e.tensor_id,
             "INPUT",
             users,
             e.shape,
             primal_size_bytes(e.bytes),
             true,
             false,
             "input",
             0.,
             rates_.alu}
        );
    }

    void
    upstream(const Op& op, const Consumers& users, bool attention = false) {
        const auto& p = plan_.producers.at(op.id);
        PrimalCandidate c{
            primal_value_id(op.id),
            p.kernel,
            users,
            op.output,
            primal_size_bytes(op.primary_bytes),
            p.mandatory || attention,
            p.cheap && !attention,
            p.backend,
            p.work,
            p.rate
        };
        c.owner_fk_idx = op.producer;
        c.dag_pid = op.id;
        if (attention)
            c.custom_reason =
                "mandatory FlashAttention input operand (triton_flash_attn_bwd replays S,P only)";
        claim(std::move(c));
    }

    void
    activation(const Op& op, std::size_t slot, const Consumers& users, std::size_t fk) {
        const auto& operand = op.operands[slot];
        if (!operand.parent) {
            const ExternalPrimal* chosen = nullptr;
            std::size_t ordinal = 0;
            for (const auto& e : op.external) {
                if (e.buffer)
                    continue;
                if (operand.root && operand.root == e.root) {
                    chosen = &e;
                    break;
                }
                if (ordinal++ <= slot)
                    chosen = &e;
            }
            if (chosen)
                external(*chosen, users);
            return;
        }
        const Id id = *operand.parent;
        if (!index_.contains(id) || node(id).invariant)
            return;
        const auto& n = node(id);
        const auto& k = groups_[fk];
        if (!prefixes_[fk].work.contains(id)) {
            upstream(n, users);
            return;
        }
        const bool pure = recomputable(n);
        const bool heavy = n.kind == "gemm" || n.kind == "sdpa" || n.fft;
        const double work =
            n.work > 0 ? n.work
                       : std::max(1., n.primary_bytes / std::max(1., rates_.element_bytes));
        PrimalCandidate c{
            primal_value_id(id),
            k.id,
            users,
            n.output,
            primal_size_bytes(n.primary_bytes),
            !pure,
            pure && !heavy,
            k.backend,
            work,
            n.kind == "gemm" ? rates_.tensor : rates_.alu
        };
        c.dag_pid = id;
        c.owner_fk_idx = fk;
        c.is_internal = !n.externalized;
        claim(std::move(c));
    }

    void
    buffer(const Op& op, std::size_t slot, const Consumers& users) {
        const auto& operand = op.operands[slot];
        PrimalShape shape = operand.shape;
        double bytes = operand.bytes;
        for (const auto& e : op.external) {
            if (e.buffer && (!operand.root || e.root == operand.root)) {
                shape = e.shape;
                bytes = e.bytes;
                break;
            }
        }
        if (bytes < 0)
            return;
        const auto& name = op.name;
        std::string label = "buf_" + std::to_string(slot);
        if (name == "where" && !slot)
            label = "buf_cond";
        if ((name == "masked_fill" || name == "masked_fill_") && slot == 1)
            label = "buf_mask";
        if (name == "index_select" || name == "gather" || name == "take" || name == "embedding")
            label = "buf_idx";
        for (const auto& cid : users)
            if (buffers_
                    .emplace(
                        cid,
                        operand.root,
                        operand.root ? 0 : op.id,
                        operand.root ? 0 : slot,
                        shape
                    )
                    .second)
                plan_.reads.push_back({cid, label, shape, bytes});
    }

    void
    emit(const Claim& c, std::size_t fk) {
        const Op& n = node(c.node);
        const PrimalKernel& k = groups_[fk];
        // Re-evaluate only output-sufficient VJPs once all downstream inputs
        // are known. Shared emitted outputs have no additional forward write.
        const bool materialized = n.externalized || retained_.contains(n.id);
        const auto input = materialized ? adjoint_requirements(n, c.dx, false, true) : c.input;
        std::map<std::size_t, Consumers> saved, buffers;
        const auto add = [&](const AdjointRequirements& r, const std::string& id) {
            for (const auto slot : r.activations)
                saved[slot].push_back(id);
            for (const auto slot : r.buffers)
                buffers[slot].push_back(id);
        };
        add(input, k.dx);
        add(c.parameter, k.dw);
        for (const auto& [slot, users] : saved)
            activation(n, slot, users, fk);
        for (const auto& [slot, users] : buffers)
            buffer(n, slot, users);
        if (n.name == "native_batch_norm" && !n.batch_training) {
            if (c.dx && n.running_variance_bytes > 0)
                plan_.reads.push_back(
                    {k.dx, "bn_running_var", n.running_shape, n.running_variance_bytes}
                );
            if (c.dw && n.batch_weight_grad.value_or(false)) {
                if (n.running_mean_bytes > 0)
                    plan_.reads.push_back(
                        {k.dw, "bn_running_mean", n.running_shape, n.running_mean_bytes}
                    );
                if (n.running_variance_bytes > 0)
                    plan_.reads.push_back(
                        {k.dw, "bn_running_var", n.running_shape, n.running_variance_bytes}
                    );
            }
        }
        if (input.output) {
            PrimalCandidate item{
                primal_value_id(n.id),
                k.id,
                {k.dx},
                n.output,
                primal_size_bytes(n.primary_bytes),
                false,
                recomputable(n),
                k.backend,
                std::max(1., n.work),
                rates_.alu
            };
            item.is_internal = !n.externalized;
            item.dag_pid = n.id;
            item.owner_fk_idx = fk;
            const auto& name = n.display_name.empty() ? n.name : n.display_name;
            item.custom_reason =
                "output-sufficient "
                + name
                + (item.is_internal
                       ? " shares retained output " + item.tensor_id + " with downstream VJP"
                       : " reuses emitted output "
                             + item.tensor_id
                             + " (no extra forward HBM write)");
            claim(std::move(item));
        }
        const auto& extra = input.extra ? input.extra : c.parameter.extra;
        if (extra) {
            PrimalCandidate item{
                extra->tensor_id,
                k.id,
                {c.dx ? k.dx : "", c.dw ? k.dw : ""},
                extra->shape,
                primal_size_bytes(extra->bytes),
                true,
                false,
                k.backend,
                0.,
                rates_.alu
            };
            item.is_internal = true;
            item.owner_fk_idx = fk;
            item.custom_reason = extra->reason;
            claim(std::move(item));
        }
    }

    void
    attention(std::size_t fk) {
        const auto& k = groups_[fk];
        if (k.dx.empty() || !k.attention || k.live.empty())
            return;
        const AttentionPrimals& a = *k.attention;
        if (a.batch_heads <= 0 || a.queries <= 0 || a.keys <= 0 || a.value_width <= 0)
            return;
        const auto batch = std::max<std::int64_t>(1, a.batch);
        const auto heads = std::max<std::int64_t>(1, a.heads);
        const PrimalShape lse_shape = a.batch_heads / batch == heads && a.batch_heads % batch == 0
                                          ? PrimalShape{batch, heads, a.queries}
                                          : PrimalShape{a.batch_heads, a.queries};
        const double bytes = double(a.batch_heads) * a.queries * 4;
        if (!a.has_lse)
            plan_.writes.push_back({fk, "LSE", lse_shape, bytes});
        PrimalCandidate lse{
            k.id + "_LSE",
            k.id,
            {k.dx},
            lse_shape,
            primal_size_bytes(bytes),
            true,
            false,
            k.backend,
            0.,
            rates_.tensor
        };
        lse.owner_fk_idx = fk;
        lse.decision_fixed = "lse_compact";
        if (a.native)
            lse.custom_reason = "native_sdpa_lse";
        else
            lse.score_matrix_bytes =
                double(a.batch_heads) * a.queries * a.keys * rates_.element_bytes;
        claim(std::move(lse));
        if (a.dropout) {
            plan_.writes.push_back({fk, "PhiloxRNG", {2}, 16});
            PrimalCandidate rng{
                k.id + "_philox_rng",
                k.id,
                {k.dx},
                {2},
                16,
                true,
                false,
                k.backend,
                0.,
                rates_.alu
            };
            rng.owner_fk_idx = fk;
            rng.custom_reason =
                "mandatory 16-byte Philox (seed, offset) RNG state for exact SDPA dropout replay";
            claim(std::move(rng));
        }
        // O must be the anchor or post-attention output, never a GQA expansion.
        const std::unordered_set<Id> group(k.members.begin(), k.members.end());
        std::unordered_set<Id> parents;
        for (const Id pid : k.members)
            for (const Id parent : node(pid).parents)
                parents.insert(parent);
        Id output = a.anchor;
        for (const Id pid : k.members) {
            if (parents.contains(pid) || node(pid).expansion)
                continue;
            output = pid;
            if (pid == a.anchor)
                break;
        }
        PrimalShape shape =
            a.output.empty() ? PrimalShape{batch, heads, a.queries, a.value_width} : a.output;
        double output_bytes =
            std::accumulate(shape.begin(), shape.end(), rates_.element_bytes, std::multiplies<>{});
        if (index_.contains(output) && !node(output).output.empty()) {
            shape = node(output).output;
            output_bytes = node(output).output_bytes;
        }
        PrimalCandidate o{
            primal_value_id(output),
            k.id,
            {k.prep, k.dx},
            shape,
            primal_size_bytes(output_bytes),
            true,
            false,
            k.backend,
            k.work,
            rates_.tensor
        };
        o.owner_fk_idx = fk;
        o.dag_pid = output;
        o.custom_reason =
            "mandatory FlashAttention output O required by Preprocess D = rowsum(dO * O)";
        claim(std::move(o));
        for (const Id id : k.members) {
            const Op& n = node(id);
            for (const Id pid : n.parents) {
                if (group.contains(pid) || !index_.contains(pid))
                    continue;
                const Op& p = node(pid);
                if (p.invariant || (a.causal && p.triangular))
                    continue;
                upstream(p, {k.dx}, true);
            }
            for (const auto& ext : n.external)
                if (!ext.buffer)
                    external(ext, {k.dx});
        }
    }

public:
    Collection(std::vector<Op> operations, std::span<const PrimalKernel> groups, PrimalRates rates)
        : groups_(groups),
          rates_(rates) {
        plan_.operations = std::move(operations);
        for (const Op& n : plan_.operations) {
            if (n.producer && *n.producer >= groups.size())
                throw std::invalid_argument(
                    "out-of-range primal producer for " + primal_value_id(n.id)
                );
            if (!index_.emplace(n.id, &n).second)
                throw std::invalid_argument("duplicate primal operation " + primal_value_id(n.id));
        }
        prefixes_.resize(groups_.size());
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            Prefix& table = prefixes_[i];
            auto members = groups_[i].members;
            if (!std::is_sorted(members.begin(), members.end()))
                std::sort(members.begin(), members.end());
            double work = 0;
            for (const Id id : members) {
                const Op& op = node(id);
                work += op.work;
                table.pure &= recomputable(op);
                table.work.emplace(id, work);
            }
        }
        for (const Op& n : plan_.operations)
            plan_.producers.emplace(n.id, producer(n));
    }

    PrimalPlan
    run() {
        std::vector<std::vector<Claim>> claims(groups_.size());
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto& k = groups_[i];
            if (k.backend == "flash_attention")
                continue;
            for (const Id id : k.live) {
                const Op& n = node(id);
                const bool dx = !k.dx.empty() && n.need_dx, dw = !k.dw.empty() && n.need_dw;
                if (!dx && !dw)
                    continue;
                const Claim& c = claims[i].emplace_back(
                    id,
                    dx,
                    dw,
                    adjoint_requirements(n, dx, false),
                    adjoint_requirements(n, false, dw)
                );
                for (const auto* req : {&c.input, &c.parameter})
                    for (const auto slot : req->activations)
                        if (const auto& parent = n.operands[slot].parent)
                            retained_.insert(*parent);
            }
        }
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            if (groups_[i].backend == "flash_attention")
                attention(i);
            else
                for (const auto& c : claims[i])
                    emit(c, i);
        }
        return std::move(plan_);
    }
};
} // namespace

PrimalPlan
collect_primals(
    std::vector<PrimalOperation> operations,
    std::span<const PrimalKernel> kernels,
    PrimalRates rates
) {
    return Collection(std::move(operations), kernels, rates).run();
}

} // namespace proofline::transformation
