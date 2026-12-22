#include "proofline/dependencies.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::dependencies;
    // Predication preserves previous writers. Multiple uses are edges,
    // while near_loads counts distinct producing instructions.
    const std::array flow{
        Instruction{{"a"}, {"addr"}, false, true, false, {}},
        Instruction{{"a"}, {"pred"}, true, true, false, {}},
        Instruction{{"b"}, {"a", "a"}, false, false, true, {}},
        Instruction{{"c"}, {"b"}, false, false, false, {}}
    };
    const BlockSummary full = analyze(flow, 2);
    assert(full.depth == 3 && full.near_edges == 4 && full.closest_use == 1);
    assert((full.near_loads == std::vector<std::size_t>{0, 1}));
    const BlockSummary close = analyze(flow, 1);
    assert(close.near_edges == 2 && close.near_loads.front() == 1);

    // Prior dependence of either multiplier on the accumulator invalidates
    // reduction even when its operands are syntactically distinct.
    const Instruction update{{"a"}, {"x", "y", "a"}, false, false, true, Registers{"x", "y"}};
    const std::array recurrence{
        update,
        update,
        Instruction{{"x"}, {"a"}, false, false, false, {}},
        update,
        update
    };
    const BlockSummary summary = analyze(recurrence, 2);
    assert(summary.arithmetic.length == 4 && summary.arithmetic.last_register == "a");
    assert(summary.reduction.length == 2 && summary.reduction.last_register == "a");
    assert(summary.depth == 5);
    assert(!analyze({}, 0).closest_use.has_value());
}
