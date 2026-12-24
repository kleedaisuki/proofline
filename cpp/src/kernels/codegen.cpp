#include "proofline/kernels/codegen.hpp"
#include "opcodes.hpp"

#include "proofline/kernels/gemm_search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace proofline::kernels {
namespace {

constexpr std::int64_t largest = Guard::max_elements;

// Pointwise grids mask their tails; row reductions need the entire row to
// fit one power-of-two block. The two-pass emitter reuses the same schedule
// through the 4096 bucket, then repeats that tile for each chunk.
constexpr std::array<LaunchBucket, 5> pointwise{
    {{64, 64, 4}, {128, 128, 4}, {256, 256, 4}, {512, 512, 4}, {largest, 1024, 8}}
};
constexpr std::array<LaunchBucket, 10> reductions{{
    {16, 16, 4},
    {32, 32, 4},
    {64, 64, 4},
    {128, 128, 4},
    {256, 256, 4},
    {512, 512, 4},
    {1024, 1024, 4},
    {2048, 2048, 8},
    {4096, 4096, 8},
    {8192, 8192, 8},
}};

// Each warp needs a distinct 16x8 output fragment. On a 16x16 product,
// Triton lowering with four warps can make threads t and t+64 store to
// the same shared-memory word when redistributing MMA accumulators.
constexpr int
dot_warp_limit(std::int64_t rows, std::int64_t columns) {
    // At most eight warps compete for a generated tile. Saturate the axes
    // independently so even very large user-supplied tiles stay in range.
    const unsigned vertical = static_cast<unsigned>(std::clamp<std::int64_t>(rows / 16, 1, 8));
    const unsigned horizontal = static_cast<unsigned>(std::clamp<std::int64_t>(columns / 8, 1, 8));
    return static_cast<int>(std::bit_floor(vertical * horizontal));
}

constexpr LaunchBucket
product_bucket(std::int64_t limit, int edge) {
    return {limit, edge, std::min(4, dot_warp_limit(edge, edge))};
}

constexpr std::array<LaunchBucket, 2> products{product_bucket(16, 16), product_bucket(largest, 32)};
constexpr std::array<LaunchBucket, 3> triton_products{
    product_bucket(16, 16), product_bucket(32, 32), product_bucket(largest, 64)
};

std::pair<int, int>
launch(std::span<const LaunchBucket> table, std::int64_t extent) {
    // All callers establish the backend extent bound first.
    for (const auto& [limit, block, warps] : table) {
        if (extent <= limit)
            return {block, warps};
    }
    throw std::out_of_range("kernel launch extent exceeds planner domain");
}

using operations::Semantics;

// Eager scalar arithmetic may promote a literal to FP32 before an
// operation. A fused low-precision kernel can round it earlier. Only an
// exactly representable literal guarantees identical rounding either way.
bool
representable(double value, std::string_view dtype) {
    if (value == 0.)
        return true;
    const bool half = dtype == "fp16";
    const int bits = half ? 11 : 8;
    const int min_exponent = half ? -14 : -126;
    const int max_exponent = half ? 15 : 127;
    const int exponent = std::max(std::ilogb(value), min_exponent);
    if (exponent > max_exponent)
        return false;
    const double units = std::ldexp(value, bits - 1 - exponent);
    return units == std::trunc(units);
}

Guard
unsupported(std::string reason) {
    Guard guard;
    guard.reason = std::move(reason);
    return guard;
}
} // namespace

std::string
target_restriction(const resources::ResourceProfile& target, const Guard& guard) {
    std::string vendor = target.device().vendor;
    for (char& c : vendor)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    if (vendor != "nvidia")
        return "target uses portable implementation";
    const std::string_view isa = target.device().architecture;
    if (isa.starts_with("sm") || isa.starts_with("SM")) {
        int sm = 0;
        const auto parsed = std::from_chars(isa.data() + 2, isa.data() + isa.size(), sm);
        if (parsed.ec == std::errc{} && sm < guard.min_sm)
            return "kernel requires sm" + std::to_string(guard.min_sm) + " or newer";
    }
    return {};
}

std::pair<int, int>
fx_pointwise_launch(std::int64_t elements) {
    return launch(pointwise, std::min(elements, largest));
}

std::pair<int, int>
fx_reduction_launch(std::int64_t width) {
    return launch(reductions, std::min<std::int64_t>(width, 4096));
}

Guard
plan_kernel(const KernelSpec& spec, std::span<const std::int64_t> shape) {
    if (spec.backend != "cuda" && spec.backend != "triton")
        return unsupported("Unsupported kernel backend: " + spec.backend);
    if (spec.dtype != "fp32" && spec.dtype != "fp16" && spec.dtype != "bf16")
        return unsupported("Unsupported kernel precision: " + spec.dtype);

    Semantics allowed;
    if (spec.semantics == "exact")
        allowed = Semantics::Exact;
    else if (spec.semantics == "algebraic")
        allowed = Semantics::Algebraic;
    else if (spec.semantics == "numerical")
        allowed = Semantics::Numerical;
    else
        return unsupported("Unknown numerical policy: " + spec.semantics);

    std::int64_t elements = 1;
    for (const std::int64_t size : shape) {
        if (size <= 0)
            return unsupported("Empty or symbolic shape uses the reference path");
        if (size > largest / elements)
            return unsupported("Element count exceeds signed 32-bit kernel indexing");
        elements *= size;
    }

    std::int64_t extent;
    std::span<const LaunchBucket> table;
    Guard guard;
    if (spec.family == "pointwise") {
        if (spec.ops.empty())
            return unsupported("Pointwise expressions require at least one operation");
        table = pointwise;
        extent = elements;
    } else if (spec.family == "softmax" || spec.family == "rmsnorm") {
        table = reductions;
        guard.max_width = static_cast<int>(std::get<0>(reductions.back()));
        extent = shape.empty() ? guard.max_width : shape.back();
        if (extent > guard.max_width)
            return unsupported("Row exceeds the single-block reduction width");
    } else if (spec.family == "gemm") {
        if (!shape.empty() && shape.size() < 2)
            return unsupported("Matrix specialization requires at least two input axes");
        table = spec.backend == "triton" ? std::span<const LaunchBucket>(triton_products)
                                         : std::span<const LaunchBucket>(products);
        // A shared right operand makes every leading left axis part of M.
        extent = shape.empty() ? largest : elements / shape.back();
    } else
        return unsupported("Unsupported kernel family: " + spec.family);

    if (spec.family != "pointwise" && allowed == Semantics::Exact)
        return unsupported(
            spec.family
            + " reassociates floating-point reductions; request algebraic or numerical semantics"
        );
    for (const std::string& op : spec.ops) {
        const operations::Signature* instruction = operations::find(op);
        if (!instruction)
            return unsupported("Unsupported kernel operation: " + op);
        if (instruction->requires_policy > allowed)
            return unsupported(op + " requires numerical semantics");
    }

    for (const double value : spec.constants) {
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            return unsupported("Literal exceeds the FP32 scalar domain");
        if (allowed == Semantics::Exact
            && spec.dtype != "fp32"
            && !representable(value, spec.dtype))
            return unsupported("Literal is not exactly representable in " + spec.dtype);
    }

    guard.supported = true;
    guard.min_sm = spec.dtype == "bf16" ? 80 : 70;
    guard.buckets.assign(table.begin(), table.end());
    // CUDA assigns one lane per pointwise element, and eight rows of
    // threads per matrix tile. Triton assigns elements to a warp team.
    if (spec.backend == "cuda" && (spec.family == "pointwise" || spec.family == "gemm")) {
        const int rows = spec.family == "gemm" ? 8 : 1;
        for (auto& [limit, block, warps] : guard.buckets)
            warps = (rows * block) / 32;
    }
    std::tie(guard.block, guard.warps) =
        launch(guard.buckets, shape.empty() ? std::get<0>(table.back()) : extent);
    return guard;
}

FxGemmLaunch
fx_gemm_launch(
    const GemmPlanner* planner,
    GemmSize m,
    GemmSize n,
    GemmSize k,
    GemmSize max_registers,
    FxGemmLaunch defaults,
    bool fp8_epilogue
) {
    FxGemmLaunch selected = defaults;
    if (planner) {
        const GemmPlan plan = planner->search(
            {std::max<GemmSize>(1, m),
             std::max<GemmSize>(1, n),
             std::max<GemmSize>(1, k),
             1,
             max_registers,
             1}
        );
        if (!plan.ranking.candidates.empty()) {
            const schedule::Tile& tile = plan.ranking.candidates.front().tile;
            selected = {tile.m, tile.n, tile.k, tile.strategy.warps, tile.strategy.stages};
        }
        selected.m = std::max<GemmSize>(16, selected.m);
        selected.n = std::max<GemmSize>(16, selected.n);
        selected.k = std::max<GemmSize>(16, selected.k);
        selected.warps = std::clamp<GemmSize>(selected.warps, 2, 8);
        selected.stages = std::clamp<GemmSize>(selected.stages, 2, 5);
    } else {
        if (m < defaults.m)
            selected.m = std::min<GemmSize>(32, defaults.m);
        if (n < defaults.n)
            selected.n = std::min<GemmSize>(32, defaults.n);
    }
    // A blockwise FP8 scale column has exactly one CTA writer even on
    // short rows. Use a single masked tile for N < 128.
    if (fp8_epilogue)
        selected.n = std::bit_ceil(static_cast<unsigned>(std::clamp<GemmSize>(n, 16, 128)));
    selected.warps = std::min<GemmSize>(selected.warps, dot_warp_limit(selected.m, selected.n));
    return selected;
}
} // namespace proofline::kernels
