#include "proofline/kernels/stage_demands.hpp"
#include <cmath>
#include <stdexcept>

namespace proofline::kernels {
namespace {
struct Floating {
    double
    number(StageSize n) const {
        return static_cast<double>(n);
    }

    double
    ceil(double n) const {
        return std::ceil(n);
    }
};

StageSize
groups(StageSize n, StageSize tile) {
    if (!tile)
        throw std::invalid_argument("stage tile width must be positive");
    return n / tile + (n % tile != 0);
}
} // namespace

std::optional<StageSize>
known_blocks(const StageGrid& g, const StageTiles& t) {
    constexpr StageSize limit = 1000000000000000000ULL;
    if (g.family == StageFamily::Gemm && g.rows && g.columns && g.batch) {
        const StageSize m = *g.rows, n = *g.columns, b = *g.batch;
        if (!m || !n || !b)
            return 0;
        const StageSize rows =
            groups(m, m <= t.gemm_small_rows ? t.gemm_small_rows : t.gemm_large_rows);
        const StageSize cols = groups(n, t.gemm_columns);
        if (b <= limit / rows / cols)
            return b * rows * cols;
    }
    if (!g.elements)
        return std::nullopt;
    const StageSize elements = *g.elements;
    if (!elements)
        return 0;
    switch (g.family) {
    case StageFamily::Attention:
        if (g.query_length && g.query_count)
            return *g.query_count * groups(*g.query_length, t.attention_rows);
        break;
    case StageFamily::Reduction:
        if (g.reduction_blocks)
            return *g.reduction_blocks;
        return groups(elements, t.reduction_elements);
    case StageFamily::Convolution:
        return groups(elements, t.convolution_elements);
    default:
        break;
    }
    return groups(elements, t.elementwise_elements);
}

std::vector<StageDemand<double>>
prepare_stages(const StageMachine<double>& machine, std::span<const StageWork<double>> stages) {
    if (!(machine.processors > 0
          && machine.bytes_per_second > 0
          && machine.flops_per_second > 0
          && machine.tiles.unknown_dense_elements > 0
          && machine.tiles.unknown_other_elements > 0))
        throw std::invalid_argument(
            "stage machine requires positive processors, rates and fallback widths"
        );
    const StageLedger<double, Floating> ledger(machine, Floating{});
    std::vector<StageDemand<double>> output;
    output.reserve(stages.size());
    for (const auto& stage : stages)
        output.push_back(ledger.price(stage));
    return output;
}
} // namespace proofline::kernels
