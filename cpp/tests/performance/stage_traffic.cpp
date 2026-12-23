#include "proofline/performance/stage_traffic.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::performance;
    // Two disjoint views of a parameter, then the gap between them and
    // neighbouring elements: only half the second read is a cache hit.
    const std::array views{
        StageRead{0, 8, OperandRead{7, 32, {}, true, ByteRange{0, 8}, {}}},
        StageRead{0, 8, OperandRead{7, 32, {}, true, ByteRange{16, 24}, {}}},
        StageRead{1, 16, OperandRead{7, 32, {}, true, ByteRange{4, 20}, {}}},
        StageRead{1, 16, OperandRead{7, 32, {}, true, ByteRange{4, 20}, {}}},
        StageRead{1, 4, OperandRead{8, 8, 0, false, {}, {}}},
        StageRead{1, 8, OperandRead{8, 8, 0, false, {}, {}}}
    };
    const std::array<StorageBytes, 2> outputs{{{{8, 4}}, {{9, 16}}}};
    const StageTraffic first = account_stages(views, outputs);
    assert(first.cache_hits[1] == 8 && first.max_reuse == 2);
    assert(first.unique_parameters == 24 && first.external_inputs.at(7) == 24);
    assert(first.traffic[0] == 24 && first.traffic[1] == 40 && first.peak_activations == 24);
    const std::array strided{
        StageRead{0, 4, OperandRead{7, 32, {}, true, {}, 42}},
        StageRead{0, 10, {}},
        StageRead{0, 4, OperandRead{8, 8, {}, false, {}, {}}},
        StageRead{1, 8, OperandRead{7, 32, {}, true, {}, 42}},
        StageRead{1, 8, OperandRead{7, 32, {}, true, {}, 43}},
        StageRead{1, 4, OperandRead{8, 8, 1, false, {}, {}}}
    };
    const StageTraffic second = account_stages(strided, outputs);
    assert(second.cache_hits[1] == 4 && second.reads[0] == 14 && second.reads[1] == 16);
    assert(second.unique_parameters == 16 && second.max_reuse == 2);
}
