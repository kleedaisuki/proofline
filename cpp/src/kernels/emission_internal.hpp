#pragma once

#include <proofline/kernels/emission.hpp>

namespace proofline::kernels::emission {
[[nodiscard]] std::string scalar(double value);
[[nodiscard]] bool comparison(Op op);
[[nodiscard]] std::string triton(const KernelProgram& kernel, const std::string& key);
[[nodiscard]] std::string cuda(const KernelProgram& kernel, const std::string& key);
[[nodiscard]] std::string cuda_prelude();
} // namespace proofline::kernels::emission
