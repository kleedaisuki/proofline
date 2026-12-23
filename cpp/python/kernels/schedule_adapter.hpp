#pragma once
#include <proofline/schedule.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings::schedule_adapter {
namespace py = pybind11;
using schedule::Count;
using schedule::Machine;

template <class T>
T
field(py::handle source, const char* name) {
    return source.attr(name).cast<T>();
}

inline Machine
machine(py::handle m) {
    return {
        field<occupancy::Limits>(m, "limits"),
        field<Count>(m, "sms"),
        field<double>(m, "bandwidth"),
        field<double>(m, "dram_latency"),
        field<double>(m, "alu_rate"),
        field<double>(m, "launch")
    };
}

inline py::tuple
frontier(const schedule::Frontier& result) {
    py::list points, rejected;
    for (const auto& r : result.points) {
        points.append(
            py::make_tuple(
                r.tile.extent,
                r.tile.channels,
                r.tile.warps,
                r.tile.smem_bytes,
                r.registers,
                r.resident,
                r.ctas,
                r.occupancy,
                r.wave_efficiency,
                r.hiding_ratio,
                r.latency_us
            )
        );
    }
    for (const auto& t : result.rejected) {
        rejected.append(py::make_tuple(t.extent, t.channels, t.warps, t.smem_bytes));
    }
    return py::make_tuple(points, rejected);
}
} // namespace proofline::bindings::schedule_adapter
