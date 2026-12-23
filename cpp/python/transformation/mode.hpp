#pragma once
#include "proofline/transformation/specialization.hpp"
#include <stdexcept>

namespace proofline::bindings {
inline transformation::Specialize
specialization_mode(const std::string& mode) {
    if (mode == "aot")
        return transformation::Specialize::Aot;
    if (mode == "jit")
        return transformation::Specialize::Jit;
    if (mode == "hybrid")
        return transformation::Specialize::Hybrid;
    throw std::invalid_argument("specialization mode must be aot, jit or hybrid");
}
} // namespace proofline::bindings
