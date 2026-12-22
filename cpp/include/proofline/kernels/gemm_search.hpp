#pragma once

#include <proofline/layout.hpp>
#include <proofline/schedule.hpp>

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace proofline::kernels {
using GemmSize = schedule::Count;

// A typed projection of a device and its selected precision. Policies are
// independent of target names, so custom hardware and calibrated rates replay.
struct GemmTarget {
    schedule::Machine machine;
    std::array<GemmSize, 3> atom;
    double element_bytes, mma_rate, l2_rate, l2_bytes, tmem_per_sm;
    bool tmem, async_copy, tma, grouped_mma, dynamic_registers;
    layout::Bytes banks, bank_width;
};

struct BankPolicy {
    layout::Bytes alignment, max_vector_bytes, phase_lane_bytes;
    std::vector<std::pair<std::string, layout::Swizzle>> permutations;
};

struct GemmPolicy {
    using Axis = std::vector<GemmSize>;
    using Pairs = std::vector<std::pair<GemmSize, GemmSize>>;
    using Thresholds = std::vector<std::pair<GemmSize, double>>;
    Pairs tiles;
    Axis block_k, sync_stages, async_stages, warps, specialized_warps, split_k;
    std::vector<schedule::Kind> modes;
    GemmSize oversize_floor, oversize_multiple, specialize_min_stages, specialize_n_cap,
        pipeline_min_stages;
    double async_efficiency, group_shallow_efficiency, group_deep_efficiency;
    Thresholds issue_by_area, loop_by_bytes;
    Pairs reference_m, reference_n;
    GemmSize default_m, default_n;
    std::vector<schedule::Metric> ranking;
    schedule::Locality locality;
    schedule::RegisterCosts registers;
    GemmSize max_split_waves, barrier_bytes;
    double bandwidth_floor, workspace_fraction;
    std::size_t reject_limit;
    double dominance_epsilon_us;
};

struct GemmRequest {
    GemmSize m, n, k, batch;
    GemmSize max_registers;
    std::size_t top_k;
    bool split = true;
    bool stream = true;
    bool specialize = true;
    bool exhaustive = false;
};

struct BankAudit {
    GemmSize k;
    std::string mode;
    GemmSize padding;
    layout::Bytes vector_bytes, before, after;
};

struct GemmPlan {
    schedule::Search ranking;
    schedule::Reference reference;
    GemmSize reference_m, reference_n;
    // Witnesses index the shortlist. Only latency-first policies may justify
    // discarding a two-stage split in favor of a faster zero-workspace launch.
    std::optional<std::pair<std::size_t, std::size_t>> dominated_split;
};

// Exact-domain questions carry their own acceptance criteria. A recommendation
// can prioritize workspace, but a certificate minimizes latency and then
// maximizes occupancy over all permitted rows, including complete ties.
struct GemmConstraints {
    double minimum_occupancy_pct;
    double floor_us;
    std::optional<double> target_us{};
};

struct GemmDomain {
    schedule::Search enumeration;
    std::optional<std::size_t> witness;
};

class GemmPlanner {
public:
    GemmPlanner(GemmTarget target, GemmPolicy policy, const BankPolicy& layout);
    [[nodiscard]] GemmPlan search(const GemmRequest& request) const;
    [[nodiscard]] GemmDomain
    feasibility(GemmRequest request, const GemmConstraints& constraints) const;

    [[nodiscard]] const std::vector<BankAudit>&
    audits() const noexcept {
        return audits_;
    }

private:
    GemmTarget target_;
    GemmPolicy policy_;
    std::vector<schedule::Block> blocks_;
    std::vector<schedule::InnerTile> inner_;
    std::vector<schedule::Strategy> strategies_;
    std::vector<BankAudit> audits_;
};
} // namespace proofline::kernels
