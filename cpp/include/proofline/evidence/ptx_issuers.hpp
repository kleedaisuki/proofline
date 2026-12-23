#pragma once

#include <proofline/evidence/ptx_registers.hpp>
#include <proofline/evidence/ptx_sync.hpp>

#include <array>

namespace proofline::ptx {

struct LaneCondition {
    registers::Test predicate;
    bool truth;
};

struct LaunchDomain {
    std::optional<Integer> max_threads;
    std::optional<Integer> required_threads;
    std::optional<std::array<Integer, 3>> dimensions;
};

struct IssuerFacts {
    Leader leader;
    // x=1, y=2, z=4. Zero means no stable individual issuer identity.
    unsigned zero_axes;
    Integer minimum;
    std::optional<Integer> maximum;
    // Participant limit visible from guards alone, independent of CTA bounds.
    std::optional<Integer> participant_limit;
};

// Uniform branches are assumed taken. Dead sites should be excluded by
// the enclosing pass before accounting for issuer multiplicity.
[[nodiscard]] IssuerFacts
analyze_issuers(std::span<const LaneCondition> guards, const LaunchDomain& launch);

} // namespace proofline::ptx
