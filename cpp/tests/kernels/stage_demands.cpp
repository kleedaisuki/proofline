#include "proofline/kernels/stage_demands.hpp"
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::kernels;
    const StageMachine<double> machine{{16, 64, 32, 32, 64, 128, 64, 128, 16}, 8, 2, 2, 1e6, 1e6};
    StageWork<double> dense{};
    dense.grid.family = StageFamily::Gemm;
    dense.grid.rows = 129;
    dense.grid.columns = 65;
    dense.grid.batch = 1;
    dense.storage.elements = 128;
    dense.storage.output_bytes = 2;
    dense.storage.origin = WeightOrigin::Projection;
    dense.storage.inner = 64;
    dense.storage.columns = 2;
    dense.storage.batch = 1;
    dense.traffic = 384;
    dense.tiled_traffic = 576;
    dense.flops = 100;
    StageWork<double> missing{};
    missing.flops = 32;
    const StageWork<double> input[]{dense, missing};
    const auto plans = prepare_stages(machine, input);
    assert(plans[0].blocks == 9 && plans[0].active_us == 576 && plans[0].tail_us == 448);
    assert(plans[0].output_bytes == 192 && plans[0].load_us == 192 && plans[0].read_us == 0);
    assert(plans[1].blocks == 1 && plans[1].tail_us == 14);
    StageGrid grid{};
    grid.family = StageFamily::Attention;
    grid.elements = 2048;
    grid.query_count = 2;
    grid.query_length = 64;
    assert(known_blocks(grid, machine.tiles) == 4);
    grid.elements = 0;
    assert(known_blocks(grid, machine.tiles) == 0);
}
