#pragma once

#include <proofline/kernels/dispatch.hpp>
#include <proofline/kernels/gemm_search.hpp>
#include <proofline/nongemm.hpp>
#include <proofline/resources/architecture.hpp>
#include <proofline/resources/catalog.hpp>

namespace proofline::kernels {

// Project the bundled hardware and ISA catalogs once. Explicitly prepared
// planners remain available for user-provided machine and policy snapshots.
struct KernelTarget {
    nongemm::Machine machine;
    occupancy::Limits limits;
    double element_bytes;
    resources::BuiltinArchitecture architecture;
};

[[nodiscard]] std::string_view builtin_kernel_dtype();
[[nodiscard]] KernelTarget
builtin_kernel_target(const resources::ResourceProfile&, std::string_view format = {});
[[nodiscard]] const BankPolicy& builtin_bank_policy();
[[nodiscard]] const GemmPolicy& builtin_gemm_policy();
[[nodiscard]] GemmPlanner
builtin_gemm(const resources::ResourceProfile&, std::string_view format = {});
[[nodiscard]] LaunchPlan builtin_launch(const resources::ResourceProfile&, const LaunchRequest&);
} // namespace proofline::kernels
