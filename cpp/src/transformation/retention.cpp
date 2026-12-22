#include "proofline/transformation/retention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation {
namespace {
using Id = semantics::Id;
using Decision = RetentionDecision;
using Reason = RetentionReason;
using Policy = RetentionPolicy;
using Readers = std::vector<std::string>;

std::vector<ReplayOp>
prepare_operations(const PrimalPlan& primals, double width) {
    std::vector<ReplayOp> result;
    result.reserve(primals.operations.size());
    for (const PrimalOperation& op : primals.operations) {
        const bool gemm = op.kind == "gemm";
        const bool tc = gemm || op.kind == "sdpa";
        ReplayOp replay{
            .id = op.id,
            .parents = op.parents,
            .name = op.display_name.empty() ? op.name : op.display_name,
            .heavy = tc || op.kind == "fft" || op.fft || (op.kind == "conv" && !op.depthwise),
            .gemm = gemm,
            .tc = tc,
            .work = op.work > 0. ? op.work : std::max(1., op.primary_bytes / std::max(1., width)),
            .bytes = std::max(0., op.primary_bytes),
            .shape = op.output,
            .parameters = op.parameters,
            .fallback_parameters = op.fallback_parameters,
            .owner = op.producer,
            .cached = op.invariant,
            .replayable = recomputable(op),
            .internal = !op.externalized
        };
        for (const auto& x : op.external)
            replay.inputs.push_back({x.tensor_id, x.shape, x.bytes, x.buffer, x.label});
        result.push_back(std::move(replay));
    }
    return result;
}

double
count(const Readers& ids) {
    return static_cast<double>(std::max<std::size_t>(1, ids.size()));
}

double
passes(const PrimalCandidate& value, const Readers& ids) {
    return count(ids) + (value.is_internal ? 1. : 0.);
}

void
save(Retained& entry, Reason reason) {
    entry.decision = Decision::Save;
    entry.saved_bytes = 0;
    entry.reason = reason;
}

Retained
classify(const PrimalCandidate& c, const RetentionBudget& budget) {
    Retained item{.candidate = c, .work = c.recompute_w, .rate = c.recompute_f};
    const double readers = count(c.consumer_bwd_kernels);
    const double traffic = passes(c, c.consumer_bwd_kernels) * c.bytes;
    item.read_write_us = (traffic / budget.bandwidth) * 1e6;
    item.remat_us = c.recompute_w > 0. ? (readers * c.recompute_w / c.recompute_f) * 1e6 : 0.;
    item.decision_us = item.remat_us;
    if (c.decision_fixed == "lse_compact") {
        item.decision = Decision::Compact;
        item.reason = Reason::Compact;
        item.saved_bytes = primal_size_bytes(2. * (c.score_matrix_bytes - c.bytes));
    } else if (c.is_mandatory) {
        save(item, Reason::Mandatory);
    } else if (budget.policy == Policy::StoreAll) {
        save(item, Reason::StoreAll);
    } else {
        const bool cheap = budget.policy == Policy::Cheap;
        if (c.dag_pid
            && (cheap ? c.is_cheap : c.recompute_w > 0. && item.remat_us < item.read_write_us)) {
            item.decision = Decision::Recompute;
            item.saved_bytes = primal_size_bytes(traffic);
            item.reason = cheap ? Reason::CheapRemat : Reason::AutoRemat;
        } else {
            save(item, cheap ? Reason::HeavySave : Reason::AutoSave);
        }
    }
    return item;
}

void
charge(Retained& item, const ReplayClosure& closure, const Readers& readers) {
    item.work = closure.work;
    item.rate = closure.rate;
    item.remat_us = (count(readers) * closure.work / std::max(1., closure.rate)) * 1e6;
}
} // namespace

RetentionPlan::RetentionPlan(const PrimalPlan& primals, const RetentionBudget& budget)
    : RetentionPlan(prepare_operations(primals, budget.element_bytes), primals, budget) {}

RetentionPlan::RetentionPlan(
    std::vector<ReplayOp> operations,
    const PrimalPlan& primals,
    const RetentionBudget& budget
)
    : producers_(primals.producers),
      budget_(budget) {
    if (!(budget.bandwidth > 0. && budget.tensor_rate > 0. && budget.alu_rate > 0.))
        throw std::invalid_argument("Retention requires positive bandwidth and compute rates");
    operations_.reserve(operations.size());
    for (ReplayOp& op : operations) {
        if (!operations_.emplace(op.id, std::move(op)).second)
            throw std::invalid_argument("Duplicate replay operation");
    }
    for (auto& [id, op] : operations_)
        std::erase_if(op.parents, [&](Id parent) { return !operations_.contains(parent); });
    const auto capacity = primals.candidates.size() + operations.size();
    index_.reserve(capacity);
    entries.reserve(capacity);
    // Keep predicted readers local to planning. Materializing a replay stage
    // can redirect every transitive reader to one explicit kernel.
    std::vector<Readers> readers;
    readers.reserve(capacity);
    for (const PrimalCandidate& value : primals.candidates) {
        if (!index_.emplace(value.tensor_id, entries.size()).second)
            throw std::invalid_argument("Duplicate primal " + value.tensor_id);
        entries.push_back(classify(value, budget));
        auto& direct = entries.back().candidate.consumer_bwd_kernels;
        std::ranges::sort(direct);
        readers.push_back(direct);
    }

    if (budget.policy == Policy::Auto)
        compare_direct_reads();
    materialize(readers);
    if (!budget.memory_bytes)
        return;

    const auto reserved_bytes = [&] {
        double total = 0.;
        for (const Retained& item : entries)
            if (item.decision != Decision::Recompute)
                total += item.candidate.bytes;
        return total;
    };
    double planned = reserved_bytes();
    if (budget.policy == Policy::Auto && planned > *budget.memory_bytes) {
        struct Trial {
            double work, rate, traffic_us;
            std::int64_t net;
        };

        std::vector<std::optional<Trial>> trials(entries.size());
        std::unordered_map<Id, std::vector<Id>> users;
        for (const auto& [id, op] : operations_)
            for (const Id parent : op.parents)
                users[parent].push_back(id);

        // A demotion changes closures only downstream until the next saved
        // value. Reader counts can also grow upstream; re-price those cheaply
        // from the cached work and byte facts on each iteration.
        while (planned > *budget.memory_bytes) {
            double best = std::numeric_limits<double>::infinity();
            std::int64_t freed = 0;
            std::optional<std::size_t> chosen;
            for (std::size_t i = 0; i < entries.size(); ++i) {
                const Retained& item = entries[i];
                const auto& c = item.candidate;
                if (item.decision != Decision::Save || c.is_mandatory || c.bytes <= 0 || !c.dag_pid)
                    continue;
                if (!trials[i]) {
                    const auto plan = closure(*c.dag_pid);
                    std::int64_t net = plan.ok ? c.bytes : 0;
                    for (const auto& anchor : plan.anchors)
                        if (!index_.contains(anchor.tensor_id))
                            net -= anchor.bytes;
                    const double traffic =
                        ((plan.param_bytes + plan.buf_bytes) / budget.bandwidth) * 1e6;
                    trials[i] = Trial{plan.work, std::max(1., plan.rate), traffic, net};
                }
                const Trial& test = *trials[i];
                if (test.net <= 0)
                    continue;
                const double us =
                    (count(readers[i]) * test.work / test.rate) * 1e6 + test.traffic_us;
                const double score = us / static_cast<double>(test.net);
                if (!chosen || score < best || (score == best && test.net > freed)) {
                    best = score;
                    freed = test.net;
                    chosen = i;
                }
            }
            if (!chosen)
                break;
            Retained& item = entries[*chosen];
            item.decision = Decision::Recompute;
            item.reason = Reason::Demotion;
            item.saved_bytes =
                primal_size_bytes(passes(item.candidate, readers[*chosen]) * item.candidate.bytes);
            item.freed_bytes = freed;
            const Trial& selected = *trials[*chosen];
            item.decision_us = count(readers[*chosen]) * selected.work / selected.rate * 1e6;

            std::vector<Id> stack{*item.candidate.dag_pid};
            std::unordered_set<Id> affected;
            while (!stack.empty()) {
                const Id u = stack.back();
                stack.pop_back();
                if (!affected.insert(u).second)
                    continue;
                const auto it = index_.find(primal_value_id(u));
                if (it != index_.end()) {
                    trials[it->second].reset();
                    if (entries[it->second].decision != Decision::Recompute)
                        continue;
                }
                if (const auto children = users.find(u); children != users.end())
                    stack.insert(stack.end(), children->second.begin(), children->second.end());
            }
            const auto prior = entries.size();
            materialize(readers, &affected);
            // The local saving is only a ranking estimate. Demoting an upstream
            // value can expose a different cross-kernel anchor in a downstream
            // replay, affecting net savings even for an unrelated consumer.
            if (prior != entries.size())
                trials.assign(entries.size(), std::nullopt);
            planned = reserved_bytes();
        }
    }
    exceeded = planned > *budget.memory_bytes;
}

void
ReplayWeights::bind(const ReplayOp& op) {
    if (op.parameters.empty())
        bytes += op.fallback_parameters;
    for (const auto& [id, size] : op.parameters) {
        double& charged = roots[id];
        if (size > charged) {
            bytes += size - charged;
            charged = size;
        }
    }
}

ReplayClosure
RetentionPlan::closure(Id target) const {
    ReplayClosure result;
    if (!operations_.contains(target) || !at(target).replayable) {
        result.ok = false;
        return result;
    }
    const auto owner = at(target).owner;
    std::unordered_set<Id> visited;
    std::unordered_set<std::string> seen;
    std::vector<Id> stack{target};
    ReplayWeights weights;
    double tensor = 0., alu = 0.;
    while (!stack.empty()) {
        const Id id = stack.back();
        stack.pop_back();
        if (!visited.insert(id).second)
            continue;
        const ReplayOp& op = at(id);
        if (id != target) {
            if (op.cached)
                continue;
            const std::string tid = primal_value_id(id);
            const auto found = index_.find(tid);
            const bool boundary = found != index_.end()
                                      ? entries[found->second].decision != Decision::Recompute
                                      : op.owner && op.owner != owner;
            if (!op.replayable || boundary) {
                const auto producer = producers_.find(id);
                const ProducerProfile p =
                    producer == producers_.end()
                        ? ProducerProfile{"INPUT", "input", true, false, 0., budget_.alu_rate}
                        : producer->second;
                result.anchors.push_back(
                    {.tensor_id = tid,
                     .producer_kernel = p.kernel,
                     .shape = op.shape,
                     .bytes = primal_size_bytes(op.bytes),
                     .is_mandatory = !op.replayable || p.mandatory,
                     .producer_backend = p.backend,
                     .recompute_f = budget_.alu_rate,
                     .is_internal = op.internal && (!op.replayable || found != index_.end()),
                     .owner_fk_idx = op.owner,
                     .dag_pid = id}
                );
                continue;
            }
        }
        result.ops.push_back(id);
        result.work += op.work;
        (op.tc ? tensor : alu) += op.work;
        weights.bind(op);
        for (const auto& x : op.inputs) {
            if (!seen.insert(x.tensor_id).second)
                continue;
            if (x.buffer) {
                result.buf_bytes += x.bytes;
                result.buf_labels.push_back(x.label);
            } else {
                result.anchors.push_back(
                    {.tensor_id = x.tensor_id,
                     .producer_kernel = "INPUT",
                     .shape = x.shape,
                     .bytes = primal_size_bytes(x.bytes),
                     .is_mandatory = true,
                     .producer_backend = "input",
                     .recompute_f = budget_.alu_rate}
                );
            }
        }
        stack.insert(stack.end(), op.parents.begin(), op.parents.end());
    }
    result.param_bytes = weights.bytes;
    result.rate = tensor > 0. && tensor >= alu ? budget_.tensor_rate : budget_.alu_rate;
    std::ranges::sort(result.ops);
    return result;
}

void
RetentionPlan::compare_direct_reads() {
    for (Retained& item : entries) {
        if (item.decision != Decision::Recompute)
            continue;
        const auto plan = closure(item.candidate.dag_pid.value());
        if (!plan.ok) {
            save(item, Reason::Impure);
            continue;
        }
        const auto& readers = item.candidate.consumer_bwd_kernels;
        double anchor_us = ((plan.param_bytes + plan.buf_bytes) / budget_.bandwidth) * 1e6;
        for (const auto& anchor : plan.anchors) {
            const auto found = index_.find(anchor.tensor_id);
            double reads = passes(anchor, readers);
            if (found != index_.end() && entries[found->second].decision != Decision::Recompute) {
                const auto& existing = entries[found->second].candidate.consumer_bwd_kernels;
                reads =
                    static_cast<double>(std::ranges::count_if(readers, [&](const std::string& id) {
                        return !std::ranges::binary_search(existing, id);
                    }));
            }
            anchor_us += reads * anchor.bytes / budget_.bandwidth * 1e6;
        }
        charge(item, plan, readers);
        item.alternative_us = item.remat_us + anchor_us;
        if (item.alternative_us >= item.read_write_us)
            save(item, Reason::Uneconomical);
    }
}

void
RetentionPlan::materialize(std::vector<Readers>& readers, const std::unordered_set<Id>* affected) {
    bool changed;
    do {
        changed = false;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].decision != Decision::Recompute)
                continue;
            const Id target = entries[i].candidate.dag_pid.value();
            if (affected && !affected->contains(target))
                continue;
            const ReplayClosure plan = closure(target);
            if (!plan.ok) {
                save(entries[i], Reason::Impure);
                changed = true;
                continue;
            }
            charge(entries[i], plan, readers[i]);
            for (const auto& anchor : plan.anchors) {
                const auto [it, fresh] = index_.try_emplace(anchor.tensor_id, entries.size());
                const std::size_t index = it->second;
                if (fresh) {
                    entries.push_back(
                        {.candidate = anchor,
                         .reason = Reason::RequiredAnchor,
                         .rate = budget_.alu_rate,
                         .anchor_for = entries[i].candidate.tensor_id}
                    );
                    readers.emplace_back();
                    changed = true;
                } else if (entries[index].decision == Decision::Recompute) {
                    save(entries[index], Reason::Anchor);
                    changed = true;
                    entries[index].anchor_for = entries[i].candidate.tensor_id;
                }
                auto& consumers = readers[index];
                for (const std::string& id : readers[i]) {
                    if (std::ranges::find(consumers, id) == consumers.end())
                        consumers.push_back(id);
                }
            }
        }
        // An additional anchor may cut an already examined path.
        affected = nullptr;
    } while (changed);
}
} // namespace proofline::transformation
