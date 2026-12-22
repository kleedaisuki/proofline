#pragma once

#include "proofline/transformation/retention.hpp"

#include <span>

namespace proofline::transformation {

// Source contracts in forward order. Prep and dX are on the reverse
// dependency chain; dW can overlap and may need a distinct replay backend.
struct ReplaySource {
    std::string id, dx, dw, prep;
    bool cublas{}, native_attention{};
    double fused_bytes{}, unfused_bytes{}, fused_us{}, unfused_us{}, auxiliary_writes{};
};

struct ReplayRates {
    double bandwidth, tensor, alu, launch_seconds;
    std::size_t register_limit;
};

struct ReplayRead {
    std::string tensor;
    double bytes;
    bool buffer{};
};

struct ReplayStage {
    PrimalId output;
    std::string kernel_id, source;
    bool critical{}, cublas{}, spill{};
    std::size_t registers{};
    double occupancy{};
    std::vector<PrimalId> members;
    std::vector<ReplayRead> reads;
    std::vector<std::string> recomputed;
    double parameters{}, tensor_work{}, alu_work{}, traffic{}, us{}, output_bytes{};
};

struct ReplayEdge {
    std::string source, consumer, tensor;
    PrimalShape shape;
    double bytes;
};

struct ReplayConsumer {
    std::vector<ReplayRead> reads;
    double read_bytes{}, store_all_bytes{}, work{}, parameters{}, buffer_bytes{};
    std::vector<std::string> recomputed;
    std::vector<std::string> buffers;
};

struct ReplayEntry {
    std::vector<std::string> consumers;
    std::optional<double> work;
    std::optional<std::size_t> write;
};

struct ReplayPlan {
    std::vector<ReplayStage> stages;
    std::vector<ReplayEdge> edges;
    std::unordered_map<std::string, ReplayConsumer> consumers;
    std::vector<ReplayEntry> entries;
    std::vector<ReplaySource> forward;
    double fused_bytes{}, unfused_bytes{}, fused_us{}, unfused_us{};
};

// Rebind direct readers to actual stages; account for forward writes and
// replayed intermediate transfers using the same final retention decisions.
[[nodiscard]] ReplayPlan plan_replay(
    const RetentionPlan& retention,
    std::span<const ReplaySource> forward,
    ReplayRates rates,
    double cached_traffic = 0.0
);

struct ForwardCharge {
    double fused_bytes, unfused_bytes, fused_us, unfused_us;
};

struct ActivationPlan {
    PrimalPlan primals;
    RetentionPlan retention;
    ReplayPlan replay;
};

// One backward-planning use case. Kernel IDs, consumers, hardware rates and
// auxiliary writes are bound once and shared across all three decisions.
[[nodiscard]] ActivationPlan plan_activations(
    std::vector<PrimalOperation> operations,
    std::span<const PrimalKernel> kernels,
    std::span<const ForwardCharge> costs,
    const RetentionBudget& budget,
    double launch_seconds,
    std::size_t register_limit,
    double cached_traffic = 0.
);

} // namespace proofline::transformation
