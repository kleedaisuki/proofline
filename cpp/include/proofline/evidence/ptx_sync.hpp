#pragma once

#include <proofline/evidence/ptx_program.hpp>

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace proofline::ptx {

enum class SyncOp {
    Other,
    Dead,
    MbarInit,
    MbarInval,
    Publish,
    MbarArrive,
    MbarWait,
    ClusterArrive,
    ClusterWait,
    Write,
    AsyncCopy,
    Read,
    Bulk,
    TmaLoad,
    TmaStore,
    SharedFence,
    Barrier,
    Wgmma,
    Commit,
    Wait,
    WgmmaFence,
    TcgenMma,
    TcgenCommit,
    Load,
    Store,
    WaitLoad,
    WaitStore
};

// Tokens identify (predicate, reaching definition) pairs within one program.
// An unresolved definition can split execution but cannot disprove overlap.
struct Predicate {
    std::size_t token;
    bool truth;
    bool resolved;
    bool uniform;
    auto operator<=>(const Predicate&) const = default;
};

struct GuardedEdge {
    Block from;
    Block to;
    Predicate predicate;
};

// Only interval ordering matters. A decoder can use compressed coordinates
// for byte endpoints outside int64. Missing endpoints represent unknown offsets.
struct SharedAccess {
    std::string symbol;
    std::optional<std::pair<std::int64_t, std::int64_t>> extent;
    bool lane_relative;

    [[nodiscard]] bool overlaps(const SharedAccess& other) const noexcept;
};

enum class Leader { Proven, Assumed1D, Violated, Dead };

struct SyncSite {
    SyncOp op{SyncOp::Other};
    std::optional<Predicate> guard;
    std::vector<std::string> reads, writes, pending;
    std::vector<SharedAccess> accesses;
    bool full_barrier{};
    unsigned keep{};
    std::vector<std::size_t> barriers;
    Leader leader{Leader::Violated};
    std::optional<std::size_t> issuer;
    bool conditional_leader{};
    bool thread_selector{};
};

enum class Hazard {
    LoadUse,
    LoadSync,
    StoreClobber,
    StoreSync,
    WgmmaUse,
    WgmmaSync,
    Bulk,
    Proxy,
    NonUnique,
    DeadInit,
    Assumed1D,
    Reinit,
    Uninitialized,
    Unpublished,
    Nested
};

struct SyncFinding {
    Hazard hazard;
    std::size_t site;
    // The issuing site, or absent when widening lost its identity.
    std::optional<std::size_t> origin;
    std::optional<std::size_t> barrier;
    std::vector<std::string> registers;
};

struct SyncReport {
    std::vector<SyncFinding> findings;
    std::size_t steps{};
    bool converged{};
};

[[nodiscard]] SyncReport check_synchronization(
    const SiteProgram& program,
    std::span<const SyncSite> sites,
    std::span<const GuardedEdge> branches,
    bool single_thread,
    std::size_t budget
);

} // namespace proofline::ptx
