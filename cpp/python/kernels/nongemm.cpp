#include "proofline/nongemm.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
using namespace proofline::nongemm;

void
bind_nongemm(py::module_& m) {
    m.def(
        "capacity",
        [](const occupancy::Limits& limits,
           occupancy::Count threads,
           occupancy::Count register_limit,
           occupancy::Count reserve,
           occupancy::Count shared_registers,
           double scratch,
           double bytes_per_element) {
            const auto result = capacity(
                limits,
                threads,
                register_limit,
                reserve,
                shared_registers,
                scratch,
                bytes_per_element
            );
            return std::pair{result.register_elements, result.shared_elements};
        }
    );
    m.def(
        "admit",
        [](const occupancy::Limits& limits,
           occupancy::Count registers,
           occupancy::Count threads,
           double bytes) {
            const occupancy::Result r = occupancy::evaluate(limits, {registers, threads, bytes});
            return std::tuple{
                !r.infeasible,
                r.resident_ctas,
                r.occupancy_pct,
                occupancy::primary_limiter(limits, r),
                r.next_reg_cliff
            };
        }
    );
    m.def(
        "causal_floor",
        [](Count query,
           Count keys,
           Count rows,
           Count columns,
           Count splits,
           Count groups,
           Count processors) -> std::optional<std::pair<Count, Count>> {
            const auto result =
                causal_floor(query, keys, rows, columns, splits, groups, processors);
            if (!result)
                return std::nullopt;
            return std::pair{result->tiles, result->scalar_ops};
        },
        py::call_guard<py::gil_scoped_release>()
    );
    py::class_<WaveShape>(m, "WaveShape").def(py::init<double, double, double, double, double>());
    py::class_<Work>(m, "Work").def(
        py::init<double, double, double, double, double, double, double, double, double>()
    );
    py::class_<Projection>(m, "Projection").def(py::init<double, double, double, double, double>());
    py::class_<Machine>(m, "Machine")
        .def(py::init<double, double, double, double, double, double>())
        .def(
            "overlap",
            [](const Machine& machine,
               double tensor,
               double scalar,
               double local_tensor,
               double local_scalar,
               double efficiency,
               double imbalance,
               double exposed) {
                const auto time = overlap(
                    machine,
                    {tensor, scalar, local_tensor, local_scalar, efficiency, imbalance, exposed}
                );
                return std::tuple{time.seconds, time.tensor, time.scalar};
            }
        )
        .def(
            "grouped",
            [](const Machine& machine,
               const std::vector<Projection>& projections,
               const std::vector<std::size_t>& order,
               double up,
               double down) {
                auto result = grouped(machine, projections, order, up, down);
                return std::tuple{std::move(result.durations), result.efficiency, result.binding};
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "reduction",
            [](const Machine& machine,
               const WaveShape& shape,
               const Work& local,
               const std::optional<Work>& merge,
               bool scalar) {
                const auto result = reduction(machine, shape, local, merge, scalar);
                return std::pair{result.seconds, result.binding};
            }
        );
}
} // namespace proofline::bindings
