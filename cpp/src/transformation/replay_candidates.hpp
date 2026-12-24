#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

struct ReplayEntry {
    const semantics::python::FunctionDecl* declaration;
    // Keep an optional target-bearing branch with host effects in Python.
    bool single_input{};
    std::optional<ReplayCost> cost;
};

[[nodiscard]] std::vector<ReplayEntry> replay_candidates(const Context&, const Plan&);

} // namespace proofline::transformation::deploy::detail
