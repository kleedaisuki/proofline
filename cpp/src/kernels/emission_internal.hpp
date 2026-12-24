#pragma once

#include <proofline/kernels/emission.hpp>

namespace proofline::kernels::emission {
enum class TritonForm { Standard, TiledGemm, PackedGemm, DynamicNorm };

[[nodiscard]] std::string scalar(double value);
[[nodiscard]] bool comparison(Op op);
[[nodiscard]] std::string triton(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr
);
[[nodiscard]] std::string cuda(const KernelProgram& kernel, const std::string& key);
[[nodiscard]] std::string cuda_prelude();
// Static source sites bind and retain a launch for each validated input
// domain. These entry points keep legacy launchers and their ABI intact.
[[nodiscard]] std::string triton_graph_runtime();
[[nodiscard]] std::string triton_offset(const std::string& index, const std::string& indent);
[[nodiscard]] std::string triton_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr
);
[[nodiscard]] std::string cuda_graph_runtime();
[[nodiscard]] std::string cuda_graph_launcher(const KernelProgram& kernel, const std::string& key);
} // namespace proofline::kernels::emission
