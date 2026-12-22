#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <span>

namespace proofline::bindings {
inline std::span<const double>
contiguous_doubles(const pybind11::buffer_info& info) {
    if (info.ndim != 1
        || !info.item_type_is_equivalent_to<double>()
        || info.strides[0] != sizeof(double)
        || reinterpret_cast<std::uintptr_t>(info.ptr) % alignof(double) != 0) {
        throw pybind11::value_error("expected an aligned contiguous one-dimensional double buffer");
    }
    return {static_cast<const double*>(info.ptr), static_cast<std::size_t>(info.size)};
}

} // namespace proofline::bindings
