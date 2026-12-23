#pragma once

#include <proofline/evidence/ptx_registers.hpp>

namespace proofline::ptx::registers {

struct GuardedEdge {
    Block source, target;
    std::string predicate;
    bool truth;
};

struct Induction {
    Site update, comparison;
    std::string variable;
    Constant step, bound;
    bool inclusive, signed_32_range;
};

// One candidate per loop in control-flow order. An absent candidate
// means no uniquely updated counter matched a loop-controlling predicate.
[[nodiscard]] std::vector<std::optional<Induction>> loop_inductions(
    const SiteProgram& program,
    std::span<const Instruction> code,
    const Constants& constants,
    const Reaching& reaching,
    std::span<const GuardedEdge> edges
);
} // namespace proofline::ptx::registers
