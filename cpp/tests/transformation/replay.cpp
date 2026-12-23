#include "proofline/transformation/replay.hpp"

#include <cassert>
#include <vector>

int
main() {
    using namespace proofline::transformation;
    // x -> norm -> GEMM -> gelu. The GEMM requires its input as a
    // materialized replay, even though norm itself is a light operation.
    ReplayOp norm{
        .id = 0,
        .name = "norm",
        .work = 8.,
        .bytes = 8.,
        .inputs = {{"x", {4}, 8., false}},
        .replayable = true
    };
    ReplayOp gemm{
        .id = 1,
        .parents = {0},
        .name = "mm",
        .heavy = true,
        .gemm = true,
        .tc = true,
        .work = 32.,
        .bytes = 8.,
        .parameters = {{2, 32.}},
        .replayable = true
    };
    ReplayOp
        gelu{.id = 2, .parents = {1}, .name = "gelu", .work = 4., .bytes = 8., .replayable = true};
    const PrimalCandidate candidate{
        .tensor_id = "t2",
        .consumer_bwd_kernels = {"B_proj_dw", "B_point_dx"},
        .shape = {4},
        .bytes = 8,
        .is_cheap = true,
        .recompute_w = 44.,
        .recompute_f = 1e12,
        .dag_pid = 2
    };
    const PrimalPlan primals{.candidates = {candidate}};
    const RetentionBudget budget{RetentionPolicy::Cheap, {}, 1e9, 1e12, 1e11};
    const RetentionPlan retention({norm, gemm, gelu}, primals, budget);
    const ReplayRates rates{1e9, 1e12, 1e11, 1e-6, 64};
    const std::vector<ReplaySource> sources{
        {.id = "K1", .dx = "B_point_dx", .fused_bytes = 8., .unfused_bytes = 12.},
        {.id = "K2", .dw = "B_proj_dw", .cublas = true}
    };
    const ReplayPlan plan = plan_replay(retention, sources, rates);
    assert(plan.stages.size() == 3);
    assert(plan.stages[0].output == 0 && plan.stages[0].critical);
    assert(plan.stages[1].cublas && plan.stages[1].critical);
    assert(plan.stages[1].traffic == 48.);
    assert(!plan.stages[2].critical && plan.stages[2].members == std::vector<PrimalId>{2});
    assert(plan.stages[2].traffic == 16.);
    assert(plan.consumers.at("B_point_dx").work == 4.);
    assert(plan.consumers.at("B_proj_dw").work == 0.);
    assert(plan.edges.size() == 4);
    assert(
        plan.edges.front().source == "B_replay_t0" && plan.edges.front().consumer == "B_replay_t1"
    );
    assert(plan.entries[0].work == 48.);
    assert(plan.entries[1].consumers == std::vector<std::string>{"B_replay_t0"});

    // Two cheap tensor consumers share one prefix, parameter root and buffer.
    // The local backward stage pays only once even with two replay requests.
    norm.parameters = {{4, 8.}};
    norm.inputs.push_back({"buf0", {2}, 4., true, "mask"});
    gelu.parents = {0};
    gelu.parameters = {{4, 16.}};
    gelu.inputs = norm.inputs;
    PrimalCandidate first = candidate;
    first.consumer_bwd_kernels = {"B_point_dx"};
    PrimalCandidate second = first;
    second.tensor_id = "t0";
    second.dag_pid = 0;
    const PrimalPlan common{.candidates = {first, second}};
    const RetentionPlan inline_plan({norm, gelu}, common, budget);
    const ReplayPlan shared = plan_replay(inline_plan, sources, rates);
    const auto& reader = shared.consumers.at("B_point_dx");
    assert(shared.stages.empty() && shared.edges.empty());
    assert(reader.work == 12. && reader.parameters == 16.);
    assert(reader.recomputed.size() == 2);
    assert(reader.buffers.size() == 1 && reader.buffer_bytes == 4.);
    assert(reader.reads.size() == 1 && reader.read_bytes == 8.);

    // Forward stores are attributable to exactly one kernel. The baseline
    // already writes internal intermediates, except native attention extras.
    PrimalPlan saved;
    saved.candidates.push_back(
        {.tensor_id = "t0",
         .bytes = 8,
         .is_mandatory = true,
         .is_internal = true,
         .owner_fk_idx = 0}
    );
    const RetentionPlan retained({norm}, saved, budget);
    const ReplayPlan costs = plan_replay(retained, sources, rates, 2.);
    assert(costs.stages.empty() && costs.entries.front().write == 0);
    assert(costs.fused_bytes == 16 && costs.unfused_bytes == 14);
    assert(costs.fused_us == 0.016 && costs.unfused_us == 0.);
}
