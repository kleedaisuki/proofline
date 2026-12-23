#include "gemm_adapter.hpp"
#include <proofline/schedule.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::schedule;
using namespace py::literals;
using BlockSpec = std::tuple<Count, Count, double, bool>;
using InnerSpec = std::tuple<Count, Count, double>;
using StrategySpec = std::tuple<std::string, Count, Count, Count, double, double>;
using ExtentSpec = std::tuple<Count, Count, Count, Count, Count, double, double>;

using schedule_adapter::field;
using schedule_adapter::machine;

using namespace gemm_adapter;

Domain
domain(py::handle spec, py::handle p) {
    Domain d{};
    for (const auto& [m, n, eff, ws] : field<std::vector<BlockSpec>>(spec, "blocks")) {
        d.blocks.push_back({m, n, eff, ws});
    }
    for (const auto& [k, pad, eff] : field<std::vector<InnerSpec>>(spec, "inner")) {
        d.inner.push_back({k, pad, eff});
    }
    for (const auto& [kind, split, warps, stages, eff, single] :
         field<std::vector<StrategySpec>>(spec, "strategies")) {
        d.strategies.push_back({lookup<Kind>(kinds, kind), split, warps, stages, eff, single});
    }
    for (const auto& name : field<std::vector<std::string>>(p, "ranking")) {
        d.ranking.push_back(lookup<Metric>(metrics, name));
    }
    d.locality = locality(p);
    d.registers = registers(p);
    d.max_registers = field<Count>(spec, "max_registers");
    d.max_split_waves = field<Count>(p, "max_split_waves");
    d.barrier_bytes = field<Count>(spec, "barrier_bytes");
    d.bandwidth_floor = field<double>(p, "bandwidth_floor");
    d.workspace_fraction = field<double>(p, "l2_workspace_fraction");
    d.reject_limit = field<std::size_t>(p, "sample_limit");
    d.exhaustive = field<bool>(spec, "exhaustive");
    return d;
}

py::tuple
evaluate(
    py::handle problem,
    py::handle hardware,
    py::handle axes,
    py::handle policy,
    std::size_t top_k
) {
    const Machine m = machine(hardware);
    const auto p = Gemm{
        field<Count>(problem, "m"),
        field<Count>(problem, "n"),
        field<Count>(problem, "k"),
        field<Count>(problem, "batch"),
        field<double>(problem, "element_bytes"),
        field<double>(problem, "mma_rate"),
        field<double>(problem, "l2_rate"),
        field<double>(problem, "l2_bytes"),
        field<double>(problem, "tmem_per_sm"),
        field<bool>(problem, "has_tmem")
    };
    const Domain d = domain(axes, policy);
    const auto [bm, bn] = field<std::pair<Count, Count>>(axes, "reference");
    Search results;
    Reference baseline;
    {
        py::gil_scoped_release release;
        results = search(p, m, d, top_k);
        baseline = reference(p, m, bm, bn);
    }
    return report(results, baseline);
}

py::tuple
spatial_frontier(
    std::array<Count, 5> dimensions,
    double width,
    Count max_registers,
    py::handle hardware,
    py::handle policy,
    const std::vector<ExtentSpec>& rows
) {
    const auto [h, w, c, batch, buffers] = dimensions;
    const Machine m = machine(hardware);
    const Spatial p{
        h,
        w,
        c,
        batch,
        buffers,
        width,
        max_registers,
        field<double>(policy, "bandwidth_floor"),
        field<double>(policy, "occupancy_floor"),
        field<double>(policy, "saturation_pct"),
        field<std::size_t>(policy, "sample_limit")
    };
    const auto channels = field<std::vector<Count>>(policy, "channels");
    const auto warps = field<std::vector<Count>>(policy, "warps");
    std::vector<Extent> extents;
    for (const auto& [th, tw, rh, rw, regs, halo, work] : rows) {
        extents.push_back({th, tw, rh, rw, regs, halo, work});
    }
    Frontier result;
    {
        py::gil_scoped_release release;
        result = spatial(p, m, extents, channels, warps);
    }
    return schedule_adapter::frontier(result);
}
} // namespace

void
bind_schedule(py::module_& m) {
    m.def("search", &evaluate);
    m.def("spatial", &spatial_frontier);
    m.def(
        "partitions",
        [](Count tiles, Count iterations, Count workers) {
            const auto parts = partition(tiles, iterations, workers);
            return std::tuple(parts.partials, parts.balance, parts.max_partials);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "grouped_reuse",
        [](Count rows, Count cols, double a, double b, Count sms, double cache, py::handle policy) {
            const Locality spec = locality(policy);
            py::gil_scoped_release release;
            const auto choice = grouped_reuse(rows, cols, a, b, sms, cache, spec);
            return std::pair(choice.group, choice.ratio);
        }
    );
}
} // namespace proofline::bindings
