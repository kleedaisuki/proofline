#include <array>
#include <cassert>
#include <proofline/kernels/bank_repair.hpp>

int
main() {
    using namespace proofline;
    using namespace proofline::kernels;
    constexpr BankGeometry banks{32, 4, 32, 4};
    assert(bank_phase_lanes(32, 16, 4) == 8);
    constexpr std::array<layout::Swizzle, 4> choices{{{5, 2, 4}, {5, 1, 6}, {5, 2, 5}, {5, 2, 5}}};
    const BankRepair transpose =
        repair_banks({32, 32, 4, 32, 4}, layout::Axis::column, banks, choices);
    assert(transpose.baseline->degree == 32);
    assert(transpose.padding->degree == 1 && transpose.padding->elements == 1);
    assert(transpose.swizzle->index == 2 && transpose.swizzle->degree == 1);
    const BankRepair diagonal =
        repair_banks({8, 31, 4, 31, 16}, layout::Axis::diagonal, banks, choices);
    assert(diagonal.padding->elements == 4 && diagonal.padding->degree == 1);
    assert(!diagonal.swizzle);
    const BankRepair unaligned =
        repair_banks({8, 4, 4, 33, 16}, layout::Axis::column, banks, choices);
    assert(!unaligned.baseline && !unaligned.swizzle);
    assert(unaligned.padding->elements == 3 && unaligned.padding->degree == 1);
    const BankRepair partial =
        repair_banks({12, 68, 4, 68, 4}, layout::Axis::column, banks, choices);
    assert(!partial.swizzle);
    const BankRepair row = repair_banks({32, 32, 4, 32, 4}, layout::Axis::row, banks, choices);
    assert(row.baseline->degree == 1 && !row.padding && !row.swizzle);
}
