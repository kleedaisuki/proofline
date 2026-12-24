#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::decoding {

// The original caller owns sampling and the full history. The decoder sees
// either that history or a suffix, whose offset must be tracked separately.
struct Generation {
    const Node* loop;
    const Node* call;
    const Node* tokens;
    std::string sequence, steps, window;
    bool selects_last{};
};

[[nodiscard]] std::optional<Generation> generation(const Context&, const semantics::Function&);

} // namespace proofline::transformation::deploy::decoding
