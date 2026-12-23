#include "proofline/kernels/reduction_search.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;

RowPattern
pattern(const std::string& value) {
    if (value == "normalized")
        return RowPattern::normalized;
    if (value == "paired_residual")
        return RowPattern::paired_residual;
    if (value == "exponential")
        return RowPattern::exponential;
    if (value == "scalar_loss")
        return RowPattern::scalar_loss;
    throw py::value_error("unknown reduction pattern: " + value);
}

ReductionRequest
request(
    const nongemm::Machine& machine,
    const occupancy::Limits& limits,
    py::handle operation,
    py::handle policy,
    double element_bytes,
    double l2_bytes,
    occupancy::Count register_limit,
    std::size_t top_k
) {
    using Count = nongemm::Count;
    using Size = occupancy::Count;
    return {
        element_bytes,
        machine,
        limits,
        l2_bytes,
        register_limit,
        top_k,
        {pattern(operation.attr("pattern").cast<std::string>()),
         operation.attr("alu_per_element").cast<double>(),
         operation.attr("parameter_vectors").cast<double>(),
         operation.attr("saved_vectors").cast<double>()},
        {policy.attr("threads").cast<std::vector<Size>>(),
         policy.attr("split_min_width").cast<Count>(),
         policy.attr("splits").cast<std::vector<Count>>(),
         policy.attr("register_reserve").cast<Size>(),
         policy.attr("shared_reserve").cast<Size>(),
         policy.attr("online_reserve").cast<Size>(),
         policy.attr("looped_reserve").cast<Size>(),
         policy.attr("split_reserve").cast<Size>(),
         policy.attr("fast_vector_bytes").cast<Count>(),
         policy.attr("narrow_bandwidth_fraction").cast<double>(),
         policy.attr("bandwidth_floor_fraction").cast<double>(),
         policy.attr("cache_fraction").cast<double>(),
         policy.attr("cache_traffic_fraction").cast<double>()}
    };
}
} // namespace

void
bind_reduction_search(py::module_& m) {
    using namespace proofline::kernels;
    using Row = ReductionSchedule;
    using Plan = ReductionPlan;
    py::class_<Row>(m, "Schedule")
        .def_property_readonly(
            "strategy",
            [](const Row& x) { return static_cast<int>(x.strategy); }
        )
        .def_readonly("threads", &Row::threads)
        .def_readonly("split", &Row::split)
        .def_readonly("chunk", &Row::chunk)
        .def_readonly("vector", &Row::vector_elements)
        .def_readonly("shared_bytes", &Row::shared_bytes)
        .def_readonly("registers", &Row::registers)
        .def_readonly("reread", &Row::reread)
        .def_readonly("cache_hit", &Row::cache_hit)
        .def_property_readonly("ctas", [](const Row& x) { return x.occupancy.resident_ctas; })
        .def_property_readonly("occupancy", [](const Row& x) { return x.occupancy.occupancy_pct; })
        .def_property_readonly("cliff", [](const Row& x) { return x.occupancy.next_reg_cliff; })
        .def_property_readonly("seconds", [](const Row& x) { return x.cost.seconds; })
        .def_property_readonly("binding", [](const Row& x) { return x.cost.binding; })
        .def("limiter", [](const Row& x, const occupancy::Limits& limits) {
            return occupancy::primary_limiter(limits, x.occupancy);
        });
    py::class_<Plan>(m, "Plan")
        .def_readonly("ranked", &Plan::ranked)
        .def_readonly("winners", &Plan::winners)
        .def_readonly("vector", &Plan::vector_elements)
        .def_readonly("attempted", &Plan::attempted)
        .def_readonly("feasible", &Plan::feasible)
        .def_readonly("rejections", &Plan::rejections)
        .def_readonly("traffic", &Plan::traffic)
        .def_readonly("avoided_bytes", &Plan::avoided_bytes)
        .def_readonly("alu", &Plan::alu)
        .def_readonly("first_scalar", &Plan::first_scalar)
        .def_readonly("second_scalar", &Plan::second_scalar)
        .def_readonly("floor_seconds", &Plan::floor_seconds)
        .def_property_readonly("capacity", [](const Plan& p) {
            return std::pair{p.capacity.register_elements, p.capacity.shared_elements};
        });
    py::class_<ReductionRequest>(m, "Request")
        .def(py::init(&request))
        .def(
            "search",
            [](const ReductionRequest& r, nongemm::Count rows, nongemm::Count width) {
                py::gil_scoped_release release;
                return schedule_reduction(r, rows, width);
            }
        )
        .def(
            "projected",
            [](const ReductionRequest& r,
               double rows,
               double width,
               double elements,
               nongemm::Count vector,
               const std::vector<std::tuple<
                   nongemm::Count,
                   std::optional<nongemm::Count>,
                   nongemm::Count,
                   nongemm::WaveShape,
                   double
               >>& shards) {
                py::gil_scoped_release release;
                ReductionGrid grid{rows, width, elements, vector, {}};
                for (const auto& [split, chunk, v, geometry, parallel] : shards)
                    grid.shards.push_back({split, chunk, v, geometry, parallel});
                return schedule_reduction(r, grid);
            }
        );
}
} // namespace proofline::bindings
