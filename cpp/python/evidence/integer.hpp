#pragma once

#include <proofline/evidence/ptx_integer.hpp>
#include <pybind11/pybind11.h>

namespace pybind11::detail {
template <>
struct type_caster<proofline::ptx::Integer> {
    using Integer = proofline::ptx::Integer;

    PYBIND11_TYPE_CASTER(Integer, const_name("int"));

    bool
    load(handle source, bool) {
        if (!PyLong_Check(source.ptr()))
            return false;
        int overflow = 0;
        const long long compact = PyLong_AsLongLongAndOverflow(source.ptr(), &overflow);
        if (!overflow) {
            value = Integer(compact);
            return true;
        }
        const int_ number = reinterpret_borrow<int_>(source);
        const std::size_t bits = number.attr("bit_length")().cast<std::size_t>();
        const bytes data = number.attr("to_bytes")(bits / 8 + 1, "little", arg("signed") = true);
        value = Integer::from_bytes(data.cast<std::string>());
        return true;
    }

    static handle
    cast(const Integer& value, return_value_policy, handle) {
        if (value.bytes().size() <= 8)
            return int_(static_cast<std::int64_t>(value.low())).release();
        return type::of(int_(0))
            .attr("from_bytes")(bytes(value.bytes()), "little", arg("signed") = true)
            .release();
    }
};
} // namespace pybind11::detail
