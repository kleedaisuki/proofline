#pragma once
#include "proofline/evidence.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
inline std::vector<evidence::Event>
read_samples(const pybind11::sequence& rows) {
    using Row = std::tuple<double, double, std::size_t, bool>;
    std::vector<evidence::Event> events;
    events.reserve(rows.size());
    for (const pybind11::handle row : rows) {
        const auto [start, end, label, selected] = row.cast<Row>();
        events.push_back({{start, end}, label, selected});
    }
    return events;
}
} // namespace proofline::bindings
