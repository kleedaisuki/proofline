#include "proofline/planning/encoding.hpp"

#include <cassert>

int
main() {
    using namespace proofline::planning::deployment;
    Encoding q{"w4a16", "bf16", "supports_fp4", true, 2, 2, .125, 1.05, true};
    assert(q.effective_cache(false) == "fp16");
    q.explicit_cache = true;
    assert(q.effective_cache(false) == "bf16");
    q.group_size = 128;
    assert(q.weight_bytes(.5) == .515625);
    q.sparse = true;
    assert(q.weight_bytes(.5) == .390625);
}
