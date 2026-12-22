#include "proofline/performance/analysis.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_analysis(py::module_& m) {
    using namespace proofline::performance;
    using Release = py::call_guard<py::gil_scoped_release>;

    m.def("dag_target", &dag_target, py::arg("profile"), py::arg("format"));
    m.def("stage_target", &stage_target, py::arg("profile"), py::arg("format"));

    py::class_<Analysis>(m, "Analysis")
        .def_readonly("estimate", &Analysis::estimate)
        .def_readonly("binding", &Analysis::binding)
        .def_readonly("backward_to_forward_work", &Analysis::backward_to_forward_work)
        .def_readonly("maximum_throughput", &Analysis::maximum_throughput)
        .def_readonly("stage_throughput", &Analysis::stage_throughput);
    m.def(
        "analyze",
        &analyze,
        py::arg("plan"),
        py::arg("machine"),
        py::arg("phase"),
        py::arg("sram_ratio"),
        Release()
    );
    m.def(
        "sweep",
        [](const graph::Plan& plan,
           const std::vector<graph::Machine>& machines,
           graph::Phase phase,
           double ratio) { return sweep(plan, machines, phase, ratio); },
        py::arg("plan"),
        py::arg("machines"),
        py::arg("phase"),
        py::arg("sram_ratio"),
        Release()
    );

    py::class_<TraceCheck>(m, "TraceCheck")
        .def_readonly("estimate", &TraceCheck::estimate)
        .def_readonly("trace_error", &TraceCheck::trace_error)
        .def_readonly("stage_count", &TraceCheck::stage_count)
        .def_readonly("fusion_gain", &TraceCheck::fusion_gain)
        .def_property_readonly("complete", &TraceCheck::complete);
    m.def(
        "check",
        &check,
        py::arg("trace"),
        py::arg("machine"),
        py::arg("policy"),
        py::arg("trace_error") = py::none(),
        Release()
    );
    m.def(
        "check_targets",
        [](const stages::Trace& trace,
           const std::vector<stages::Machine>& machines,
           const stages::Policy& policy,
           const std::optional<std::string>& error) {
            return check_targets(trace, machines, policy, error);
        },
        py::arg("trace"),
        py::arg("machines"),
        py::arg("policy"),
        py::arg("trace_error") = py::none(),
        Release()
    );

    py::enum_<RankingMetric>(m, "RankingMetric")
        .value("FORWARD", RankingMetric::Forward)
        .value("TRAIN", RankingMetric::Train)
        .value("EAGER", RankingMetric::Eager)
        .value("ABSOLUTE", RankingMetric::Absolute);
    py::class_<RankedCheck>(m, "RankedCheck")
        .def_readonly("index", &RankedCheck::index)
        .def_readonly("result", &RankedCheck::result)
        .def_readonly("seconds", &RankedCheck::seconds)
        .def_readonly("relative_to_best", &RankedCheck::relative_to_best);
    using Capture = std::tuple<stages::Trace, stages::Machine, std::optional<std::string>>;
    m.def(
        "check_models",
        [](const std::vector<Capture>& captures,
           const stages::Policy& policy,
           RankingMetric metric) {
            std::vector<CheckInput> inputs;
            inputs.reserve(captures.size());
            for (const auto& [trace, machine, error] : captures)
                inputs.push_back({trace, machine, error});
            return check_models(inputs, policy, metric);
        },
        py::arg("captures"),
        py::arg("policy"),
        py::arg("metric") = RankingMetric::Forward,
        Release()
    );
}
} // namespace proofline::bindings
