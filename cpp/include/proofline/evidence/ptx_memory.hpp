#pragma once

#include <proofline/evidence/ptx_registers.hpp>
#include <proofline/evidence/ptx_sync.hpp>

#include <variant>

namespace proofline::ptx {

struct LaneCollision {
    std::uint32_t first_thread, second_thread;
    std::uint64_t begin, end;
    bool operator==(const LaneCollision&) const = default;
};

// Expand only swizzled shared accesses under an exact one-dimensional launch.
// The register solver and ordinary affine accesses keep compact symbolic facts.
class LaneFootprint {
public:
    LaneFootprint(
        const registers::LaneBits& layout,
        std::uint32_t threads,
        std::int32_t displacement
    );
    [[nodiscard]] bool isolated(std::size_t width) const;

    struct Unresolved {};

    struct Disjoint {};

    using Overlap = std::variant<Unresolved, Disjoint, LaneCollision>;
    [[nodiscard]] Overlap
    overlap(std::size_t width, const LaneFootprint& other, std::size_t other_width) const;

private:
    // Sorted (start byte relative to shared symbol, thread).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> starts_;
    std::uint64_t gap_{std::uint64_t{1} << 32};
};

struct MemoryTarget {
    SharedAccess range;
    // Ranges can be coordinate compressed. Width and stride stay in bytes.
    std::optional<std::int64_t> lane_stride;
    std::optional<LaneFootprint> footprint;
};

enum class MemoryOp { Load, Store, Atomic, Barrier };

// A sparse program-order projection. Number identities per kernel; equal
// issuer tokens mean the very same lane, not just two singleton guard sets.
struct MemorySite {
    std::size_t instruction;
    MemoryOp op;
    std::vector<MemoryTarget> targets;
    std::size_t width;
    bool single_thread;
    std::optional<std::size_t> issuer;
    std::optional<std::size_t> stored_value;
    std::optional<std::string> commutative_op;
    std::vector<std::pair<Block, bool>> divergent_arms;
};

enum class MemoryEvent { SameValue, Reduction, ThreadConflict, Raw, War, Waw };

struct MemoryFinding {
    MemoryEvent event;
    std::size_t instruction;
    std::optional<std::size_t> previous;
    // Present only for concurrent accesses on opposite branch arms.
    std::optional<std::size_t> phase;
    // Address-level witness under the specified launch. Guard feasibility and
    // equality of the stored data are separate questions.
    std::optional<LaneCollision> collision;
};

struct MemoryReport {
    std::vector<MemoryFinding> findings;
    std::size_t steps;
    bool converged;
};

[[nodiscard]] MemoryReport check_shared_memory(
    const SiteProgram& program,
    std::span<const MemorySite> accesses,
    std::size_t budget
);

} // namespace proofline::ptx
