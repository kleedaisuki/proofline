#pragma once

#include "proofline/storage.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace proofline::graph {

// Costs count FLOPs, bytes and dependent steps. Rates use seconds throughout.
struct Costs {
    double work{};
    double dx{};
    double dw{};
    double traffic{};
    double store_traffic{};
    double remat_traffic{};
    double tiled_traffic{};
    double tiled_backward{};
    double saved_bytes{};
    double recompute_work{};
    double steps{1};
    double gradient_steps{1};
    bool gradient_input{true};
    bool gradient_parameter{true};
};

using Id = std::int64_t;

struct Node {
    Id id;
    Costs costs;
    std::vector<Id> parents;
};

struct Boundary {
    double inputs{};
    double parameters{};
    double outputs{};
};

struct Machine {
    double throughput;
    double bandwidth;
    double step_seconds;
    double dispatch_seconds;
};

enum class Phase { Forward, TrainStore, TrainRemat, PersistentForward, PersistentTrain };

struct Estimate {
    double forward_work{};
    double backward_work{};
    double forward_steps{};
    double backward_steps{};
    double forward_floor{};
    double forward_stages{};
    double forward_eager{};
    double work{};
    double steps{};
    double compulsory{};
    double minimum_io{};
    double stage_traffic{};
    double floor{};
    double stages{};
    double compute_seconds{};
    double memory_seconds{};
    double tiled_seconds{};
    double serial_seconds{};
    std::size_t preferred_recomputations{};
};

// An immutable numerical snapshot. The dependency graph is reduced to its
// critical chains at compile time, so evaluating another machine needs no edges.
class Plan {
public:
    Plan(
        std::span<const Node> nodes,
        Boundary boundary,
        StorageScale scale = {},
        std::span<const double> parameter_reads = {}
    );
    [[nodiscard]] Estimate evaluate(const Machine& machine, Phase phase) const;
    [[nodiscard]] std::vector<Estimate> sweep(std::span<const Machine> machines, Phase phase) const;

private:
    std::vector<Costs> stages_;
    Boundary boundary_;
    double forward_work_{};
    double backward_work_{};
    double persistent_backward_work_{};
    double forward_steps_{};
    double backward_steps_{};
    double forward_traffic_{};
    double store_traffic_{};
    double remat_traffic_{};
    double forward_compulsory_{};
    double forward_minimum_{};
    double store_minimum_{};
    double remat_minimum_{};
    double remat_compulsory_{};
    double persistent_forward_{};
    double persistent_train_{};
};

[[nodiscard]] double gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept;
[[nodiscard]] double sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept;
} // namespace proofline::graph
