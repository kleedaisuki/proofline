#pragma once

#include <string>
#include <string_view>

namespace proofline::transformation::deploy::decoding {

// Extend the request-local compact cache with a one-token CUDA graph.
// A half target also offers native variable-length FlashAttention. The
// generated model selects the live kernel after seeing its actual tensors.
[[nodiscard]] std::string graph_runtime(std::string_view prefix, std::string_view dtype = {});

} // namespace proofline::transformation::deploy::decoding
