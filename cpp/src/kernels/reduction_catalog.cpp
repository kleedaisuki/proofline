#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/kernels/reduction_catalog.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace proofline::kernels {
namespace {
struct RowEntry {
    std::string_view name;
    RowOperation operation;
};

#include "reduction_defaults.inc"

RowOperation
lookup(std::string_view name) {
    constexpr std::string_view whitespace = " \t\n\r\v\f";
    const std::size_t begin = name.find_first_not_of(whitespace);
    if (begin == std::string_view::npos)
        throw std::invalid_argument("Expected a row operation");
    name = name.substr(begin, name.find_last_not_of(whitespace) - begin + 1);
    for (const RowEntry& entry : operations)
        if (entry.name == name)
            return entry.operation;
    // The host accepts conventional capitalizations such as RMSNorm.
    std::string key(name);
    for (char& c : key)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    for (const RowEntry& entry : operations)
        if (entry.name == key)
            return entry.operation;
    throw std::invalid_argument("Unknown row operation: " + key);
}
} // namespace

ReductionRequest
builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation,
    std::string_view dtype
) {
    const KernelTarget hardware = builtin_kernel_target(target, dtype);
    if (hardware.element_bytes < 1.)
        throw std::invalid_argument("Sub-byte packed reduction dtype is not supported directly");
    return {
        hardware.element_bytes,
        hardware.machine,
        hardware.limits,
        target.cache_capacity(),
        std::min(default_limit, hardware.limits.max_registers_per_thread),
        default_top_k,
        lookup(operation.empty() ? default_operation : operation),
        default_policy()
    };
}

ReductionPlan
schedule_reduction(
    const resources::ResourceProfile& target,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation,
    std::string_view dtype
) {
    return schedule_reduction(builtin_reduction(target, operation, dtype), rows, width);
}
} // namespace proofline::kernels
