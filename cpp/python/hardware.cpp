#include "proofline/hardware.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>

namespace py = pybind11;

namespace proofline::bindings {

void
bind_hardware(py::module_& m) {
    using namespace proofline::hardware;
    py::class_<RateRule>(m, "RateRule")
        .def(py::init<std::string, double, std::string, std::string, bool>());
    py::class_<RatePlan>(m, "RatePlan")
        .def(py::init<decltype(RatePlan::options)>())
        .def("evaluate", &RatePlan::evaluate, py::call_guard<py::gil_scoped_release>());
    m.def(
        "score",
        [](double work,
           double traffic,
           double steps,
           double throughput,
           double bandwidth,
           double step_seconds) {
            return evaluate({work, traffic, steps, throughput}, bandwidth, step_seconds).seconds;
        }
    );
    m.def(
        "bound_by",
        [](double work,
           double traffic,
           double steps,
           double throughput,
           double bandwidth,
           double step_seconds) {
            return binding(evaluate({work, traffic, steps, throughput}, bandwidth, step_seconds));
        }
    );
    m.def(
        "rank",
        [](const std::vector<std::array<double, 4>>& rows, double bandwidth, double step_seconds) {
            std::vector<Demand> demands;
            demands.reserve(rows.size());
            for (const auto& [work, traffic, steps, rate] : rows) {
                demands.push_back({work, traffic, steps, rate});
            }
            std::vector<std::tuple<std::size_t, double, std::string_view, double>> output;
            output.reserve(rows.size());
            for (const Candidate& candidate : rank(demands, bandwidth, step_seconds)) {
                output.emplace_back(
                    candidate.index,
                    candidate.bound.seconds,
                    binding(candidate.bound),
                    candidate.relative
                );
            }
            return output;
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "fit_dispatch",
        [](const std::vector<double>& counts, const std::vector<double>& residuals, double prior) {
            const auto model = fit_dispatch(counts, residuals, prior);
            return std::pair{model.slope, model.intercept};
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("fit_nonnegative", &fit_nonnegative, py::call_guard<py::gil_scoped_release>());
}

} // namespace proofline::bindings
