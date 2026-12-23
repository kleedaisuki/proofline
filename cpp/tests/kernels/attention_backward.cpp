#include "proofline/kernels/attention_backward.hpp"

#include <cassert>

int
main() {
    using namespace proofline;
    using namespace kernels::flash;
    const Shape shape{2, 16, 8, 2, 4, 32, 192, 64, 32, 2.};
    const Machine
        device{3e14, 4e13, 1e13, 2e12, 1.e-6, 1.e6, 1.e6, 164. * 1024, 65536, 255, 108, 32, 64};
    const Policy
        policy{.85, .1, 64, 32, 32, 32, 30, 30, 32, 128, 128, 192, 32, 2, 16, 32, 64, 36, .75, 1.5};
    const fusion::TileSpace tiles({{32, 64, 128}});
    const performance::Formula read(
        "pairs",
        {"pairs"},
        std::array{expression::Instruction{"load", 0.}}
    );
    const performance::Formula scalar(
        "softmax",
        {"softmax"},
        std::array{expression::Instruction{"load", 0.}}
    );
    const performance::AttentionAccounting work(read, read, read, read, scalar);
    BackwardRequest input{};
    input.shape = shape;
    input.key_heads = 4;
    input.value_heads = 8;
    input.query_bytes = 16 * 32 * 64 * 2;
    input.key_bytes = 4 * 192 * 64 * 2;
    input.value_bytes = 8 * 192 * 32 * 2;
    input.output_bytes = 16 * 32 * 32 * 2;
    input.mask = true;
    input.floating_mask = true;
    input.mask_shape = {32, 1};
    input.mask_bytes = 64;
    input.requested = {true, true, false, true};
    const auto plan = [&] { return plan_backward(input, device, policy, tiles, work, 128, 2.5); };
    const BackwardPlan result = plan();
    assert(result.blocks == 3 && result.ctas == 48);
    assert(result.tensor == 16 * 32 * 192);
    assert(result.partial.query && result.partial.key && !result.partial.value);
    assert(result.partial.mask && result.mask_writers == 48);
    assert((result.broadcast_axes == std::vector<unsigned>{0, 1, 3}));
    assert(result.mask_part == 48 * 32 * 4 && result.mask_merge.adds == 47 * 32);
    assert(result.key_part == 16 * 192 * 64 * 4 && result.kv_merge.adds == 3 * 4 * 192 * 64);
    assert(result.query_merge.adds == 2 * 16 * 32 * 64);
    assert(result.baseline_traffic > result.traffic);

    input.native_baseline = true;
    input.shape.hv = 2;
    input.mask_shape = {2, 2, 1, 192};
    input.requested.query = false;
    const BackwardPlan symmetric = plan();
    assert(!symmetric.partial.mask && !symmetric.partial.key && !symmetric.partial.query);
    assert(symmetric.ctas == 12 && symmetric.baseline_us == symmetric.duration_us);
    input.shape.nkv = 0;
    input.key_bytes = input.value_bytes = 0;
    assert(plan().empty && plan().empty_write_bytes == input.mask_bytes);
    input.packed = true;
    input.requested.query = true;
    assert(plan().empty_write_bytes == input.query_bytes + input.mask_bytes);
}
