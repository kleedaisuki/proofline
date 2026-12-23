#pragma once

#include <algorithm>

namespace proofline {
// A trace counts bytes at the arithmetic dtype. Project parameter reads and
// other traffic separately so a packed weight does not also shrink the input.
struct StorageScale {
    double weights{1.};
    double activations{1.};

    [[nodiscard]] double
    bytes(double traffic, double parameter_reads) const noexcept {
        return traffic * activations + (weights - activations) * std::min(traffic, parameter_reads);
    }
};
} // namespace proofline
