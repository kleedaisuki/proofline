#pragma once

#include "proofline/transformation/deployment.hpp"
#include "proofline/transformation/graph_fusion.hpp"

#include <stdexcept>

namespace proofline::transformation::graph_fusion {

[[nodiscard]] inline std::string_view
contract(rewrites::Numerics policy) {
    switch (policy) {
    case rewrites::Numerics::Exact:
        return "exact";
    case rewrites::Numerics::Algebraic:
        return "algebraic";
    case rewrites::Numerics::Numerical:
        return "numerical";
    }
    throw std::invalid_argument("Unknown graph fusion numerics");
}

struct DeviceSite {
    std::vector<deploy::Helper> helpers;
    std::string callable;

    [[nodiscard]] std::string
    alias() const {
        return callable.substr(0, callable.rfind('.'));
    }

    [[nodiscard]] std::string
    sidecar() const {
        for (const auto& helper : helpers)
            if (!helper.sidecar.empty())
                return helper.sidecar;
        throw std::logic_error("A GPU site needs a kernel module");
    }
};

// Each call supplies a reference thunk, the ordered tensor operands, then
// (only for a dynamic RMSNorm) the original scalar epsilon. Helpers include
// the import, a shared runtime, a content-addressed launcher and its binding.
[[nodiscard]] std::optional<DeviceSite> emit_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude = nullptr,
    bool dynamic_epsilon = false
);

// Pack the prelude's P equal-width operands into one [..., P*K] tensor.
// The replacement consumes that tensor, the matrix, then an optional bias.
[[nodiscard]] std::optional<DeviceSite> emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
);

[[nodiscard]] std::optional<DeviceSite>
emit_rotary_site(const deploy::Context& context, std::size_t file, const std::string& key);

} // namespace proofline::transformation::graph_fusion
