#pragma once

#include "proofline/kernels/codegen.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::transformation {

using InputShape = std::vector<std::int64_t>;

struct Scenario {
    InputShape shape;
    double weight{1};
    std::optional<double> reference_us;
    std::optional<double> kernel_us;
};

enum class Specialize { Aot, Jit, Hybrid };

struct DispatchPolicy {
    Specialize mode;
    bool dynamic;
    double bandwidth; // bytes/s
    double launch_us;
    double dispatch_us{};
    double setup_us{}; // Incremental preparation cost per selected shape.
    std::size_t reuse{1};
    std::size_t max_variants{8};
    std::size_t hot_threshold{4};
};

struct Variant {
    InputShape shape; // The empty key denotes the generic implementation.
    kernels::Guard guard;
};

struct Portfolio {
    std::vector<Variant> variants;
    std::vector<InputShape> excluded_shapes;
    std::string reason;
    std::optional<double> baseline_us;
    std::optional<double> expected_us;
    std::size_t hot_threshold;
    bool adaptive;
    std::size_t max_variants;
};

// One portfolio per region, in request order. Each shape keys a mutually
// exclusive path; repeated observations of that shape share one setup cost.
// A target-independent study leaves ISA checks to the generated guard. A
// pinned study excludes implementations already known to be inapplicable.
[[nodiscard]] std::vector<Portfolio> plan_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const resources::ResourceProfile* target = nullptr
);

} // namespace proofline::transformation
