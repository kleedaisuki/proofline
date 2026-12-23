#include "proofline/distributed.hpp"
#include <cassert>
#include <cmath>

using namespace proofline::distributed;

int
main() {
    // All-gather: 3/4 of 4 MB locally, 1/2 of 4 MB striped over four uplinks.
    const Fabric fabric{4, 100, 25, 2, 4, 1, true, true, true};
    const Transfer transfer = collective(Operation::partition, 4e6, 8, fabric, false, 1);
    assert(transfer.bytes == 3.5e6);
    assert(transfer.bandwidth_us == 50);
    assert(transfer.latency_us == 7);
    for (const Layout& layout : layouts(12, 5, 4, 12, 4, 6, true)) {
        assert(layout.tp * layout.dp * layout.cp * layout.pp == 12);
        assert(6 % layout.ep == 0);
        assert((12 / layout.pp) % layout.ep == 0);
        assert(((5 + layout.dp - 1) / layout.dp) % layout.microbatches == 0);
    }
    const Module module{480, 240, 64, 80, 80, 16, 40, 320, 640, 960};
    const Placement placement{2, 2, 2, 1, 2, 2, 2, 2, 1, true};
    const Partition rank = partition(module, placement);
    assert(rank.static_bytes == 74);
    assert(rank.activation_bytes == 32);
    assert(rank.traffic == 200);
    assert(rank.model_work == 240);
    assert(rank.optimizer_work == 120);
    const Step step = price(rank, placement, 240, 120, 0.5, 100, 100, 5, 1);
    assert(step.compute_us == 4 && step.hbm_us == 3);
    assert(step.busy_us == 5 && step.elapsed_us == 9);
    assert(step.bubble_fraction == 1. / 3.);
    // The KV row count saturates at the mask budget; index lookups continue to grow.
    const Wave wave{0, 0, 0, 0, 0, 100, 2, 4, 2};
    const Capacity capacity{1, 1, 100, 0, 1, 1, 1};
    const Trajectory tokens = trajectory(wave, capacity, {}, 3, 4);
    assert(tokens.elapsed_us == 2 + 3 + 3 + 4);
    assert(tokens.bottleneck == "hbm_memory");
}
