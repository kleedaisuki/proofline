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

struct Companion {
    std::string alias, sidecar;
};

[[nodiscard]] Companion companion(const deploy::Context&, std::size_t file);
[[nodiscard]] std::string loader(const Companion&);

// A source occurrence and its executable have different identities. Keep
// the ports in Python evaluation order until the winning graph is linked.
struct DeviceSite : Companion {
    std::string key;
    Kernel kernel;
    kernels::Guard guard;
    std::optional<kernels::KernelProgram> prelude;
    bool dynamic_epsilon{}, packed{}, rotary{}, linear{};

    semantics::SourceSpan span;
    std::optional<Id> result;
    std::vector<std::string> arguments;
    std::vector<std::pair<std::string, std::string>> bindings;
    std::string reference, assignment;
    bool reverse{}, captured{};

    [[nodiscard]] std::string expression(const deploy::Context&) const;
    [[nodiscard]] std::string original() const;
    [[nodiscard]] std::string fast(std::string result) const;
};

using Device = std::shared_ptr<DeviceSite>;
[[nodiscard]] Device emit_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude = nullptr,
    bool dynamic_epsilon = false
);

// Pack the prelude's P equal-width operands into one [..., P*K] tensor.
// The replacement consumes that tensor, the matrix, then an optional bias.
[[nodiscard]] Device emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
);

[[nodiscard]] Device
emit_rotary_site(const deploy::Context& context, std::size_t file, const std::string& key);

[[nodiscard]] std::string
join(std::span<const std::string> expressions, std::string_view separator = ", ");
} // namespace proofline::transformation::graph_fusion
