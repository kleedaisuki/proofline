#include "proofline/transformation/retention.hpp"

#include <cassert>
#include <vector>

using namespace proofline::transformation;
using Policy = RetentionPolicy;
using Decision = RetentionDecision;
using Reason = RetentionReason;

namespace {
PrimalCandidate
candidate(PrimalId id, double work, std::int64_t size) {
    return {
        .tensor_id = primal_value_id(id),
        .producer_kernel = "K",
        .consumer_bwd_kernels = {"B"},
        .shape = {size / 2},
        .bytes = size,
        .is_cheap = true,
        .recompute_w = work,
        .recompute_f = 1000.,
        .owner_fk_idx = 0,
        .dag_pid = id
    };
}

ReplayOp
node(PrimalId id, std::vector<PrimalId> parents = {}) {
    return {
        .id = id,
        .parents = std::move(parents),
        .work = 8.,
        .bytes = 16.,
        .owner = 0,
        .replayable = true
    };
}
} // namespace

int
main() {
    // Shared inputs, weights and intermediate work count once per replay
    // closure. A side-effecting producer becomes an obligatory anchor.
    std::vector<ReplayOp> ops{node(0), node(1, {0}), node(2, {1}), node(3, {1}), node(4, {2, 3})};
    ops[0].replayable = false;
    ops[1].parameters = {{9, 32}};
    ops[2].parameters = {{9, 64}};
    ops[3].fallback_parameters = 4;
    ops[2].inputs = {{"x", {8}, 16}, {"buf0", {2}, 4, true, "index"}};
    ops[3].inputs = ops[2].inputs;
    PrimalPlan primals{};
    primals.candidates = {candidate(4, 8, 16)};
    const RetentionBudget cheap{Policy::Cheap, std::nullopt, 1000, 2000, 1000};
    const RetentionPlan folded(ops, primals, cheap);
    assert(folded.entries.size() == 3);
    const auto closure = folded.closure(4);
    assert(closure.ok && closure.ops.size() == 4 && closure.work == 32);
    assert(closure.param_bytes == 68 && closure.buf_bytes == 4 && closure.anchors.size() == 2);
    assert(folded.entries[0].decision == Decision::Recompute);
    assert(folded.entries[1].candidate.tensor_id == "x");
    assert(folded.entries[2].candidate.is_mandatory);
    assert(folded.entries[2].reason == Reason::RequiredAnchor);
    const RetentionPlan retain(ops, primals, {Policy::Auto, 32, 1000, 2000, 1000});
    assert(retain.entries.size() == 1 && retain.entries[0].reason == Reason::Uneconomical);
    assert(!retain.exceeded);
    // Saving 16 bytes by introducing 32 bytes of anchors loses capacity.
    const RetentionPlan shortfall(ops, primals, {Policy::Auto, 8, 1000, 2000, 1000});
    assert(shortfall.exceeded && shortfall.entries[0].decision == Decision::Save);

    // Demoting t1 in the first kernel reveals t0 to t2 across a boundary.
    // The local gain (16 bytes) must not be used as the new live total.
    ops = {node(0), node(1, {0}), node(2, {1})};
    ops[2].owner = 1;
    primals.candidates = {candidate(1, 1024, 16), candidate(2, 8, 64)};
    primals.producers[0] = {"K1", "triton_fused", true, false, 8., 1000.};
    const RetentionPlan transitive(ops, primals, {Policy::Auto, 1., 1000, 1000, 1000});
    assert(transitive.exceeded && transitive.entries.size() == 3);
    assert(transitive.entries[2].candidate.tensor_id == "t0");
    assert(transitive.entries[2].decision == Decision::Save);
    primals.producers.clear();

    // Replayed ancestors are deduplicated and a newly demoted anchor changes
    // the closure of a previously selected dependent. The dependency chain
    // intentionally exceeds a typical language recursion limit.
    ops.clear();
    constexpr PrimalId depth = 4096;
    for (PrimalId i = 0; i < depth; ++i) {
        auto op = node(i);
        if (i > 0)
            op.parents = {i - 1};
        ops.push_back(std::move(op));
    }
    primals.candidates = {candidate(depth - 1, 1024, 16), candidate(0, 1024, 16)};
    const RetentionPlan deep(ops, primals, {Policy::Auto, 0., 1000, 1000, 1000});
    assert(!deep.exceeded && deep.entries[0].reason == Reason::Demotion);
    assert(deep.entries[0].work == depth * 8 && deep.closure(depth - 1).ops.size() == depth);
    assert(deep.entries[1].reason == Reason::Demotion);
    const RetentionPlan store(ops, primals, {Policy::StoreAll, 0., 1000, 1000, 1000});
    assert(store.exceeded && store.entries[1].reason == Reason::StoreAll);
}
