#pragma once

#include <proofline/fleet.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace proofline::planning {

enum class CheckpointPath { synchronous_fs, synchronous_object, async_nvme, async_fs };

struct CheckpointStorage {
    double fs_per_rank_gbs, fs_cap_gbs, fs_open_seconds;
    double object_per_rank_gbs, object_cap_gbs, object_open_seconds;
    double nvme_per_node_gbs, snapshot_seconds;
};

struct TrainingRecovery {
    fleet::Tail stragglers;
    double gpu_afr, node_afr, restart_min;
    std::optional<double> interval_min;
    double min_interval, max_interval;
    CheckpointStorage storage;
    CheckpointPath path;
};

struct TrainingSearch {
    std::vector<fleet::Count> tp, pp, cp, ep;
    std::vector<fleet::Pipeline> schedules;
    std::vector<int> zero;
    std::vector<bool> overlap, sequence_parallel;
};

struct TrainingChanges {
    double compute_scale, target_skew;
    double upgrade_above, upgrade_below, target_derate, target_penalty;
    double jitter_threshold, jitter_scale, recovery_threshold_min, target_recovery_min;
};

enum class TrainingChange {
    compute,
    dual_pipeline,
    overlap,
    router,
    spine,
    jitter,
    checkpoint,
    recovery
};

struct TrainingImpact {
    TrainingChange change;
    double gain_pct, mfu_pct, saved_usd;
    bool fits;
};

struct TrainingEstimate {
    fleet::Layout layout;
    fleet::Step step;
    bool fits;
    double days_per_trillion, fleet_hourly_usd, usd_per_trillion;
    // Compute, memory, TP, EP, CP, PP, DP, tail, fault/checkpoint.
    std::array<double, 9> breakdown_ms;
    std::size_t dominant;
};

struct TrainingRanking {
    std::size_t evaluated{}, fitting{};
    std::vector<TrainingEstimate> top;
    std::vector<TrainingImpact> impacts;
};

// A study snapshots hardware, training policy and tariff. Each call reads those
// facts without retaining candidates or mutating the checkpoint profile.
struct ClusterTraining {
    fleet::Model model;
    fleet::Device device;
    fleet::Network network;
    fleet::Training run;
    TrainingRecovery reliability;
    double hourly_usd;

    // dp == 0 requests inference from the other degrees and world size.
    [[nodiscard]] TrainingEstimate analyze(fleet::Layout layout) const;
    [[nodiscard]] std::pair<TrainingEstimate, std::vector<TrainingImpact>>
    analyze(fleet::Layout layout, const std::optional<TrainingChanges>& changes) const;
    [[nodiscard]] TrainingRanking recommend(
        const TrainingSearch& search,
        std::size_t limit,
        const TrainingChanges& changes
    ) const;

private:
    [[nodiscard]] std::vector<TrainingImpact>
    compare_changes(const TrainingEstimate& baseline, const TrainingChanges& changes) const;
    [[nodiscard]] fleet::Recovery checkpoint() const;
    [[nodiscard]] TrainingEstimate estimate(const fleet::Layout&, const fleet::Step&) const;
};
} // namespace proofline::planning
