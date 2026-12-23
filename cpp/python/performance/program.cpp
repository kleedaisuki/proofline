#include "proofline/program.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_program(py::module_& module) {
    using namespace proofline::program;
    using py::arg;
    py::class_<Capacity>(module, "Capacity")
        .def(
            py::init([](std::string name, Expression amount, bool seconds_per_unit) {
                return Capacity{
                    std::move(name),
                    std::move(amount),
                    seconds_per_unit ? Unit::SecondsPerUnit : Unit::PerSecond
                };
            }),
            arg("name"),
            arg("amount"),
            arg("seconds_per_unit") = false
        );
    module.def(
        "result_names",
        [](const std::vector<std::string>& resources, const std::vector<std::string>& stages) {
            return result_names(resources, stages);
        },
        arg("resources"),
        arg("stages")
    );
    py::class_<Stage>(module, "Stage")
        .def(
            py::init<
                std::string,
                std::vector<Index>,
                std::vector<std::pair<Index, Expression>>,
                std::optional<Expression>,
                std::optional<Expression>,
                std::optional<Expression>
            >(),
            arg("name"),
            arg("after"),
            arg("demand"),
            arg("latency"),
            arg("repeat"),
            arg("when")
        );
    py::class_<Record>(module, "Record")
        .def_readonly("id", &Record::id)
        .def_readonly("frame", &Record::frame)
        .def_readonly("violations", &Record::violations)
        .def_readonly("critical_path", &Record::critical_path)
        .def_readonly("binding_resource", &Record::binding_resource)
        .def_readonly("stage_bindings", &Record::stage_bindings);
    py::class_<Solution>(module, "Solution")
        .def_readonly("evaluated", &Solution::evaluated)
        .def_readonly("feasible", &Solution::feasible)
        .def_readonly("rejected", &Solution::rejected)
        .def_readonly("frontier", &Solution::frontier)
        .def_readonly("rows", &Solution::rows);
    py::class_<Plan>(module, "Plan")
        .def(
            py::init([](Index parameters,
                        std::vector<Formula> definitions,
                        std::vector<Formula> requirements,
                        std::vector<Capacity> rates,
                        std::vector<Stage> stages,
                        std::vector<Formula> metrics,
                        std::vector<Formula> constraints,
                        const std::vector<std::pair<Index, bool>>& objectives) {
                Model model{
                    parameters,
                    std::move(definitions),
                    std::move(requirements),
                    std::move(rates),
                    std::move(stages),
                    std::move(metrics),
                    std::move(constraints),
                    {}
                };
                for (const auto& [slot, maximize] : objectives)
                    model.objectives.push_back({slot, maximize});
                return Plan(std::move(model));
            }),
            arg("parameters"),
            arg("definitions"),
            arg("requirements"),
            arg("rates"),
            arg("stages"),
            arg("metrics"),
            arg("constraints"),
            arg("objectives")
        )
        .def(
            "run",
            [](const Plan& plan,
               const std::vector<Axis>& contexts,
               const std::vector<Axis>& axes,
               bool frontier_only) { return plan.run(contexts, axes, frontier_only); },
            arg("contexts"),
            arg("axes"),
            arg("frontier_only") = false,
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
