#include "proofline/transformation/replay.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation {
namespace {
using Id = PrimalId;
using Names = std::vector<std::string>;
using Ids = std::vector<Id>;
using IdSet = std::unordered_set<Id>;

std::string
kernel(Id id) {
    return "B_replay_" + primal_value_id(id);
}

void
attach(Names& names, const std::string& value) {
    if (std::ranges::find(names, value) == names.end())
        names.push_back(value);
}

struct Consumption {
    bool cublas{}, critical{true};
    IdSet inlined;
    std::unordered_set<std::string> reads;
    ReplayWeights weights;
};

// A heavy kernel consumes materialized inputs. Each immediate replayed
// producer is therefore a boundary too. A light stage contains exactly
// those ancestors reachable without crossing another boundary.
struct Slice {
    Ids ops;
    Ids inputs;
};

class DefUse {
    const RetentionPlan& plan_;
    IdSet active_, boundaries_;

public:
    DefUse(const RetentionPlan& plan, const Ids& ops)
        : plan_(plan),
          active_(ops.begin(), ops.end()) {
        for (Id id : ops) {
            const ReplayOp& op = plan_.at(id);
            if (!op.heavy)
                continue;
            boundaries_.insert(id);
            for (Id parent : op.parents)
                if (active_.contains(parent))
                    boundaries_.insert(parent);
        }
    }

    bool
    materialized(Id id) const {
        return boundaries_.contains(id);
    }

    Slice
    slice(Id output) const {
        Slice result;
        IdSet visited;
        Ids pending{output};
        while (!pending.empty()) {
            const Id id = pending.back();
            pending.pop_back();
            if (!visited.insert(id).second)
                continue;
            if (id != output && materialized(id)) {
                result.inputs.push_back(id);
                continue;
            }
            result.ops.push_back(id);
            for (Id p : plan_.at(id).parents)
                if (active_.contains(p))
                    pending.push_back(p);
        }
        std::ranges::sort(result.ops);
        std::ranges::sort(result.inputs);
        return result;
    }
};

class Scheduler {
    const RetentionPlan& retention_;
    ReplayRates rates_;
    ReplayPlan plan_;
    std::unordered_map<std::string, std::size_t> index_;
    std::unordered_map<Id, std::size_t> stages_;
    std::unordered_map<std::string, Consumption> usage_;

    void
    read(const std::string& consumer, const std::string& tid, double bytes) {
        if (usage_[consumer].reads.insert(tid).second) {
            ReplayConsumer& reader = plan_.consumers[consumer];
            reader.reads.push_back({tid, bytes});
            reader.read_bytes += bytes;
        }
    }

    void
    anchor(const std::string& cid, const std::string& tid, bool inlined) {
        const auto it = index_.find(tid);
        if (it == index_.end())
            return;
        const Retained& retained = retention_.entries[it->second];
        if (retained.decision == RetentionDecision::Recompute)
            return;
        attach(plan_.entries[it->second].consumers, cid);
        if (inlined)
            read(cid, tid, static_cast<double>(retained.candidate.bytes));
    }

    void
    edge(
        Id producer,
        const std::string& dst,
        const std::string& tid,
        const PrimalShape& shape,
        double bytes
    ) {
        plan_.edges.push_back({kernel(producer), dst, tid, shape, bytes});
    }

    void
    stage(Id target, const DefUse& graph, bool critical) {
        const auto [it, inserted] = stages_.try_emplace(target, plan_.stages.size());
        if (!inserted) {
            plan_.stages[it->second].critical |= critical;
            return;
        }
        ReplayStage& out = plan_.stages.emplace_back();
        const ReplayOp& op = retention_.at(target);
        out.output = target;
        out.source =
            op.owner && *op.owner < plan_.forward.size() ? plan_.forward[*op.owner].id : "K1";
        out.critical = critical;
        out.members = graph.slice(target).ops;
        out.cublas = op.gemm && out.members.size() == 1;
        out.registers = out.cublas ? 64 : 48;
        out.spill = out.registers > rates_.register_limit;
        out.occupancy = out.cublas ? 50. : 75.;
        out.output_bytes = std::max(0., op.bytes);
        out.kernel_id = kernel(target);
        const std::string& consumer = out.kernel_id;
        ReplayWeights weights;
        std::unordered_set<std::string> seen;
        for (Id id : out.members) {
            const ReplayOp& member = retention_.at(id);
            (member.tc ? out.tensor_work : out.alu_work) += member.work;
            weights.bind(member);
            const std::string tid = primal_value_id(id);
            const auto idx = index_.find(tid);
            if (idx != index_.end()
                && retention_.entries[idx->second].decision == RetentionDecision::Recompute)
                out.recomputed.push_back(tid);
            for (const ReplayInput& input : member.inputs) {
                const std::string& key = input.buffer ? input.label : input.tensor_id;
                if (!seen.insert(input.tensor_id).second)
                    continue;
                out.reads.push_back({key, input.bytes, input.buffer});
                out.traffic += input.bytes;
                if (!input.buffer)
                    anchor(consumer, key, false);
            }
            for (Id parent : member.parents) {
                if (std::ranges::binary_search(out.members, parent))
                    continue;
                const ReplayOp& source = retention_.at(parent);
                const std::string key = primal_value_id(parent);
                if (source.cached || !seen.insert(key).second)
                    continue;
                const double bytes = std::max(0., source.bytes);
                out.reads.push_back({key, bytes});
                out.traffic += bytes;
                if (graph.materialized(parent))
                    edge(parent, consumer, key, source.shape, bytes);
                else
                    anchor(consumer, key, false);
            }
        }
        out.parameters = weights.bytes;
        out.traffic += out.parameters + out.output_bytes;
        out.us = std::max(
                     {out.tensor_work / rates_.tensor,
                      out.alu_work / rates_.alu,
                      out.traffic / rates_.bandwidth,
                      rates_.launch_seconds}
                 )
                 * 1e6;
    }

    void
    consume(
        const std::string& cid,
        const PrimalCandidate& item,
        const ReplayClosure& closure,
        const DefUse& graph
    ) {
        const Id id = *item.dag_pid;
        Consumption& use = usage_[cid];
        for (Id u : closure.ops) {
            if (graph.materialized(u))
                stage(u, graph, use.critical);
        }
        if (use.cublas || graph.materialized(id)) {
            stage(id, graph, use.critical);
            const double bytes = static_cast<double>(item.bytes);
            if (!use.reads.contains(item.tensor_id))
                edge(id, cid, item.tensor_id, item.shape, bytes);
            read(cid, item.tensor_id, bytes);
            return;
        }

        ReplayConsumer& reader = plan_.consumers[cid];
        attach(reader.recomputed, item.tensor_id);
        const Slice inline_slice = graph.slice(id);
        for (Id input : inline_slice.inputs) {
            const ReplayOp& src = retention_.at(input);
            const std::string tid = primal_value_id(input);
            if (!use.reads.contains(tid)) {
                edge(input, cid, tid, src.shape, src.bytes);
                read(cid, tid, src.bytes);
            }
        }
        std::unordered_set<std::string> needed;
        for (Id u : inline_slice.ops) {
            if (!use.inlined.insert(u).second)
                continue;
            const ReplayOp& op = retention_.at(u);
            reader.work += op.work;
            use.weights.bind(op);
            for (Id p : op.parents)
                needed.insert(primal_value_id(p));
            for (const ReplayInput& input : op.inputs) {
                if (input.buffer) {
                    if (use.reads.insert(input.tensor_id).second) {
                        reader.buffers.push_back(input.label);
                        reader.buffer_bytes += input.bytes;
                    }
                } else
                    needed.insert(input.tensor_id);
            }
        }
        reader.parameters = use.weights.bytes;
        for (const auto& entry : closure.anchors)
            if (needed.contains(entry.tensor_id))
                anchor(cid, entry.tensor_id, true);
    }

    void
    bind_entries() {
        for (const Retained& entry : retention_.entries) {
            const PrimalCandidate& item = entry.candidate;
            index_.emplace(item.tensor_id, plan_.entries.size());
            ReplayEntry& row = plan_.entries.emplace_back();
            row.consumers = item.consumer_bwd_kernels;
            const double bytes = static_cast<double>(item.bytes);
            for (const std::string& cid : row.consumers) {
                plan_.consumers[cid].store_all_bytes += bytes;
                if (entry.decision != RetentionDecision::Recompute)
                    read(cid, item.tensor_id, bytes);
            }
            if (entry.decision != RetentionDecision::Recompute
                && item.is_internal
                && item.owner_fk_idx
                && *item.owner_fk_idx < plan_.forward.size()) {
                row.write = item.owner_fk_idx;
                plan_.forward[*row.write].auxiliary_writes += bytes;
            }
        }
    }

    void
    charge_writes() {
        for (ReplaySource& source : plan_.forward) {
            const auto update = [&](double& bytes, double& us) {
                if (source.auxiliary_writes <= 0.)
                    return;
                bytes += source.auxiliary_writes;
                const double bound = bytes / rates_.bandwidth * 1e6;
                if (bound > us)
                    us = decimal::round_scaled(bound, 1000.);
            };
            update(source.fused_bytes, source.fused_us);
            if (source.native_attention)
                update(source.unfused_bytes, source.unfused_us);
            plan_.fused_bytes += source.fused_bytes;
            plan_.unfused_bytes += source.unfused_bytes;
            plan_.fused_us += source.fused_us;
            plan_.unfused_us += source.unfused_us;
        }
    }

public:
    Scheduler(const RetentionPlan& retention, ReplayRates rates)
        : retention_(retention),
          rates_(rates) {}

    ReplayPlan
    run(std::span<const ReplaySource> sources, double cached) {
        if (!(rates_.tensor > 0 && rates_.alu > 0 && rates_.bandwidth > 0))
            throw std::invalid_argument("Replay requires positive compute and memory rates");
        plan_.forward.assign(sources.begin(), sources.end());
        plan_.unfused_bytes = cached;
        for (const ReplaySource& source : sources) {
            if (!source.dx.empty())
                usage_[source.dx].cublas = source.cublas;
            if (!source.prep.empty())
                usage_.try_emplace(source.prep);
            if (!source.dw.empty()) {
                usage_[source.dw].cublas = source.cublas;
                usage_[source.dw].critical = false;
            }
        }
        bind_entries();
        charge_writes();
        double total = 0.;
        for (const Retained& entry : retention_.entries) {
            if (entry.decision != RetentionDecision::Recompute)
                continue;
            const PrimalCandidate& item = entry.candidate;
            total += std::max(0., entry.work)
                     * std::max<std::size_t>(1, item.consumer_bwd_kernels.size());
            if (!item.dag_pid || item.consumer_bwd_kernels.empty())
                continue;
            const ReplayClosure closure = retention_.closure(*item.dag_pid);
            if (closure.ok) {
                const DefUse graph(retention_, closure.ops);
                for (const std::string& cid : item.consumer_bwd_kernels)
                    consume(cid, item, closure, graph);
            }
        }

        // Attribute planned replay work proportionally,
        // once shared stages and consumer-local expressions have been counted.
        double work = 0.;
        for (const auto& [cid, consumer] : plan_.consumers)
            work += consumer.work;
        for (const ReplayStage& stage : plan_.stages)
            work += stage.tensor_work + stage.alu_work;
        if (total > 0 && work > 0) {
            for (std::size_t i = 0; i < plan_.entries.size(); ++i) {
                const Retained& entry = retention_.entries[i];
                ReplayEntry& row = plan_.entries[i];
                if (entry.decision == RetentionDecision::Recompute)
                    row.work = std::max(0., entry.work)
                               * std::max<std::size_t>(1, row.consumers.size())
                               / total
                               * work;
            }
        }
        return std::move(plan_);
    }
};
} // namespace

ReplayPlan
plan_replay(
    const RetentionPlan& retention,
    std::span<const ReplaySource> forward,
    ReplayRates rates,
    double cached_traffic
) {
    return Scheduler(retention, rates).run(forward, cached_traffic);
}

ActivationPlan
plan_activations(
    std::vector<PrimalOperation> operations,
    std::span<const PrimalKernel> kernels,
    std::span<const ForwardCharge> costs,
    const RetentionBudget& budget,
    double launch_seconds,
    std::size_t register_limit,
    double cached_traffic
) {
    if (kernels.size() != costs.size())
        throw std::invalid_argument("Each forward kernel requires its own cost");
    const PrimalRates compute{budget.element_bytes, budget.alu_rate, budget.tensor_rate};
    PrimalPlan primals = collect_primals(std::move(operations), kernels, compute);
    RetentionPlan retention(primals, budget);
    std::vector<ReplaySource> sources;
    sources.reserve(kernels.size());
    for (std::size_t i = 0; i < kernels.size(); ++i) {
        const auto& k = kernels[i];
        const auto& c = costs[i];
        sources.push_back(
            {k.id,
             k.dx,
             k.dw,
             k.prep,
             k.backend == "cublas",
             k.attention && k.attention->native,
             c.fused_bytes,
             c.unfused_bytes,
             c.fused_us,
             c.unfused_us}
        );
    }
    for (const PrimalWrite& write : primals.writes)
        sources.at(write.kernel).auxiliary_writes += write.bytes;
    ReplayPlan replay = plan_replay(
        retention,
        sources,
        {budget.bandwidth, budget.tensor_rate, budget.alu_rate, launch_seconds, register_limit},
        cached_traffic
    );
    return {std::move(primals), std::move(retention), std::move(replay)};
}
} // namespace proofline::transformation
