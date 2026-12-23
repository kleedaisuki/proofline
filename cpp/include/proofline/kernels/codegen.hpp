#pragma once

#include <cstdint>
#include <proofline/resources/profile.hpp>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace proofline::kernels {

// A projection of the expression IR: the frontend establishes operand typing,
// aliases and effects. The target checks opcode coverage and numerical policy.
struct KernelSpec {
    std::string family, backend, dtype, semantics;
    std::vector<std::string> ops;
    std::vector<double> constants{};
};

// Inclusive extent, elements per block (tile edge for GEMM), warps.
// Extent is numel for pointwise, row width for reductions and M for GEMM.
using LaunchBucket = std::tuple<std::int64_t, int, int>;

struct Guard {
    bool supported{};
    std::string reason;
    int max_width{}; // zero denotes no row-width constraint
    int block{}, warps{};
    int min_sm{};
    // Reserve room for masked tails up to the widest tile before the
    // signed 32-bit pointer offset limit.
    static constexpr std::int64_t max_elements = (std::int64_t{1} << 31) - 8192;
    std::vector<LaunchBucket> buckets;
};

// Empty shape requests a dispatch table. For a known nonempty shape the
// selected launch and the bucket lookup for that shape always agree.
[[nodiscard]] Guard plan_kernel(const KernelSpec& spec, std::span<const std::int64_t> shape);

// The FX backend uses a two-pass reduction when a row exceeds its tile.
// Unlike the specialized one-pass backend it supports rows wider than 8192.
[[nodiscard]] std::pair<int, int> fx_pointwise_launch(std::int64_t elements);
[[nodiscard]] std::pair<int, int> fx_reduction_launch(std::int64_t width);

// Only known target limitations exclude a version. Unknown ISA details
// stay in the generated device guard and are checked at execution time.
[[nodiscard]] std::string target_restriction(const resources::ResourceProfile&, const Guard&);

class GemmPlanner;

struct FxGemmLaunch {
    std::int64_t m, n, k, warps, stages;
};

// The FX emitter flattens leading axes into M and owns the grid layout.
// A missing planner represents an unavailable schedule for this target.
[[nodiscard]] FxGemmLaunch fx_gemm_launch(
    const GemmPlanner* planner,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    std::int64_t max_registers,
    FxGemmLaunch defaults,
    bool fp8_epilogue
);

} // namespace proofline::kernels
