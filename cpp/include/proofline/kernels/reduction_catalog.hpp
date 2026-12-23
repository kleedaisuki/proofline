#pragma once

#include <proofline/kernels/reduction_search.hpp>
#include <proofline/resources/profile.hpp>

namespace proofline::kernels {

// Resolve the packaged search domain and row dataflow into a standalone
// request. Customize the returned policy before reusing it for many shapes.
[[nodiscard]] ReductionRequest builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation = {},
    std::string_view dtype = {}
);

[[nodiscard]] ReductionPlan schedule_reduction(
    const resources::ResourceProfile& target,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation = {},
    std::string_view dtype = {}
);

} // namespace proofline::kernels
