#include "proofline/kernels/schedule_signatures.hpp"

#include <cassert>
#include <limits>
#include <stdexcept>

using namespace proofline::kernels::signatures;
using namespace proofline::semantics;

int
main() {
    const Shape shape{4, 128};
    const auto node = [&](Id id, std::string name, std::vector<Id> inputs = {}) {
        Instruction op{};
        op.id = id;
        op.name = std::move(name);
        op.inputs = std::move(inputs);
        op.shape = shape;
        return op;
    };
    Region region(
        {node(42, "gemm"),
         node(2, "relu", {42}),
         node(23, "scatter_add", {2}),
         node(10, "gemm"),
         node(4, "gemm"),
         node(12, "relu", {4}),
         node(8, "conv"),
         node(14, "layer_norm"),
         node(15, "sdpa"),
         node(16, "sdpa")},
        {23, 10, 12, 8, 14, 15, 16}
    );
    const Dense dense{1, 4, 128, 64};
    const Convolution conv{1, 4, 1, 128, 64, 1, 1, 1, {1}, {0, 0}, false, false};
    const double huge = std::numeric_limits<double>::max();
    const AttentionFacts attention{{1, 8, 2, 4, 4, 32, 32}, false, false, true, 0.0};
    std::vector<OperationFacts> facts{
        {42, dense, false, huge / 2},
        {2, Pointwise{}},
        {23, Pointwise{}},
        {10, dense, false, huge},
        {4, dense, false, huge / 2},
        {12, Pointwise{}},
        {8, conv, false, huge / 2},
        {14, {}, false, 0., {{}, {128}, false}},
        {15, attention},
        {16, attention}
    };
    const Batch batch = prepare(region, facts, {2, 1, 1});
    assert(batch.gemms.size() == 2);
    assert(batch.gemms[0].instances == std::vector<Id>({10, 8}));
    assert(batch.gemms[1].instances == std::vector<Id>({42, 4}));
    assert(batch.gemms[1].epilogue == std::vector<std::string>{"relu"});
    assert(batch.assignments[1].id == 42 && batch.assignments[3].id == 8);
    assert(batch.attention.size() == 1 && batch.attention[0].instances.size() == 2);
    assert(
        batch.reductions.size() == 1
        && batch.reductions[0].rows == 4
        && batch.reductions[0].width == 128
    );
    const Coverage covered = batch.coverage({true, false});
    assert(
        covered.attempted_shapes == 1 && covered.feasible_shapes == 1 && covered.work_percent == 60.
    );
    facts[0].work.reset();
    std::get<Convolution>(facts[6].operation).depthwise = true;
    std::get<AttentionFacts>(facts[8].operation).masked = true;
    const Batch limited = prepare(region, facts, {1, 0, 1});
    assert(limited.skipped_convolutions == std::vector<Id>{8});
    assert(limited.exclusions.size() == 2);
    assert(limited.exclusions[0].reason == "custom_attn_mask_not_modeled_in_standard_flash_solver");
    assert(limited.exclusions[1].reason == "exceeded_unique_attention_cap");
    assert(!limited.coverage({true}).work_percent);
    bool caught = false;
    try {
        (void)limited.coverage({});
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    assert(caught);
}
