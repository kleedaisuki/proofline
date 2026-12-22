#include "proofline/kernels/moe_catalog.hpp"
#include "proofline/kernels/kernel_catalog.hpp"

#include <algorithm>

namespace proofline::kernels {
namespace {
#include "moe_defaults.inc"

std::vector<nongemm::Count>
axis(std::span<const nongemm::Count> values) {
    return {values.begin(), values.end()};
}
} // namespace

MoeSearch
builtin_moe(
    const resources::ResourceProfile& profile,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    if (weight_dtype.empty())
        weight_dtype = default_weight;
    const KernelTarget target = builtin_kernel_target(profile, dtype);
    const bool async = target.architecture.has_cp_async || target.architecture.has_tma;
    return {
        target.machine,
        target.limits,
        axis(block_m),
        axis(block_n),
        axis(block_k),
        axis(warps),
        async ? axis(async_stages) : axis(sync_stages),
        register_reserve,
        std::min<occupancy::Count>(max_regs, target.limits.max_registers_per_thread),
        target.element_bytes,
        weight_dtype.empty() ? target.element_bytes
                             : builtin_kernel_target(profile, weight_dtype).element_bytes
    };
}

MoePlan
search_moe(
    const resources::ResourceProfile& profile,
    const MoeProblem& problem,
    std::optional<std::size_t> count,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    return search_moe(builtin_moe(profile, dtype, weight_dtype), problem, count.value_or(top_k));
}
} // namespace proofline::kernels
