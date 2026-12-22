#include "proofline/transformation/replay.hpp"
#include <array>
#include <cassert>

using namespace proofline::transformation;

int
main() {
    // A selected operand must retain its position even when both point
    // to the same parent. The product derivative requests the other factor.
    PrimalOperation multiply;
    multiply.id = 1;
    multiply.name = "mul";
    multiply.operands = {{.parent = 0}, {.parent = 0, .parameter = true}};
    multiply.need_dx = multiply.need_dw = true;
    multiply.producer = 0;
    multiply.work = 8;
    assert(adjoint_requirements(multiply, true, false).activations.empty());
    assert(adjoint_requirements(multiply, false, true).activations == std::vector<std::size_t>{0});
    PrimalOperation sigmoid;
    sigmoid.name = "sigmoid";
    sigmoid.work = 4;
    sigmoid.operands = {{}};
    sigmoid.external = {{"x", 1, false, {4}, 16}};
    sigmoid.producer = 0;
    sigmoid.primary_bytes = 16;
    sigmoid.need_dx = true;
    PrimalKernel kernel{"K1", "triton_fused", 12, {0, 1}, {0, 1}, "dX", "dW"};
    const PrimalRates rates{4, 1e12, 5e12};
    const PrimalPlan plan = collect_primals({sigmoid, multiply}, std::array{kernel}, rates);
    assert(plan.candidates.size() == 1);
    const auto& shared = plan.candidates.front();
    assert(shared.tensor_id == "t0" && shared.is_internal && shared.bytes == 16);
    assert((shared.consumer_bwd_kernels == std::vector<std::string>{"dX", "dW"}));
    assert(plan.producers.at(1).work == 12 && plan.producers.at(0).work == 4);
    multiply.inplace = true;
    assert(
        collect_primals({sigmoid, multiply}, std::array{kernel}, rates).producers.at(0).mandatory
    );

    PrimalOperation attention;
    attention.name = "sdpa";
    attention.producer = 0;
    attention.external = {{"x", 1, false, {2, 16, 8}, 1024}, {"x", 1, false, {2, 16, 8}, 1024}};
    kernel = {
        "F",
        "flash_attention",
        256,
        {0},
        {0},
        "bwd",
        "",
        "prep",
        AttentionPrimals{0, 1, 2, 2, 16, 16, 8, {}, true}
    };
    const auto fa = collect_primals({attention}, std::array{kernel}, rates);
    assert(fa.writes.size() == 2 && fa.candidates.size() == 4);
    assert(fa.candidates[0].bytes == 128 && fa.candidates[0].score_matrix_bytes == 2048);
    assert(fa.candidates[1].bytes == 16 && fa.candidates[1].is_mandatory);
    assert(fa.candidates[2].consumer_bwd_kernels.size() == 2 && fa.candidates[2].bytes == 1024);
    assert(fa.candidates[3].tensor_id == "x");
    const std::array costs{ForwardCharge{16384, 16384, 1., 1.}};
    const auto combined = plan_activations(
        {attention},
        std::array{kernel},
        costs,
        {RetentionPolicy::Auto, {}, 1e9, 5e12, 1e12, 4},
        1e-6,
        128
    );
    assert(combined.primals.writes.size() == 2);
    assert(combined.retention.entries.size() == 4);
    assert(combined.retention.entries[0].decision == RetentionDecision::Compact);
    assert(combined.replay.fused_bytes == 16384 + 128 + 16);
    assert(combined.replay.unfused_bytes == 16384);

    PrimalOperation mask;
    mask.id = 0;
    mask.name = "where";
    mask.operands = {{.root = 5, .buffer = true}};
    mask.external = {{"buf0", 5, true, {32}, 32}};
    mask.need_dx = true;
    auto clone = mask;
    clone.id = 1;
    kernel = {"K", "triton_fused", 1, {0, 1}, {0, 1}, "dx"};
    const auto buffers = collect_primals({mask, clone}, std::array{kernel}, rates);
    assert(buffers.reads.size() == 1 && buffers.reads.front().bytes == 32);
}
