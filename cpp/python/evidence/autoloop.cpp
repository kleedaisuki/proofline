#include <proofline/evidence/autoloop.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_autoloop(py::module_& m) {
    using namespace proofline::evidence::autoloop;
    py::class_<Incumbent>(m, "Incumbent")
        .def_readonly("speedup", &Incumbent::speedup)
        .def(
            py::init<Metric, bool, double, double, Metric>(),
            py::arg("baseline_us"),
            py::arg("is_baseline"),
            py::arg("speedup"),
            py::arg("upper_bound"),
            py::arg("candidate_us")
        );
    py::class_<Measurement>(m, "Measurement")
        .def(
            py::init<
                bool,
                bool,
                std::optional<bool>,
                bool,
                Metric,
                Metric,
                Metric,
                std::optional<Interval>
            >(),
            py::arg("verified_timing"),
            py::arg("require_parity"),
            py::arg("parity"),
            py::arg("distinguishable"),
            py::arg("baseline_us"),
            py::arg("candidate_us"),
            py::arg("speedup"),
            py::arg("interval")
        );
    py::enum_<Verdict>(m, "Verdict")
        .value("INVALID", Verdict::Invalid)
        .value("MISSING_PARITY", Verdict::MissingParity)
        .value("PARITY_FAILURE", Verdict::ParityFailure)
        .value("UNCHECKED", Verdict::Unchecked)
        .value("PROMOTE", Verdict::Promote)
        .value("RETAIN", Verdict::Retain);
    py::class_<Judgment>(m, "Judgment")
        .def_readonly("verdict", &Judgment::verdict)
        .def_readonly("pin_baseline", &Judgment::pin_baseline)
        .def_readonly("speedup", &Judgment::speedup)
        .def_readonly("interval", &Judgment::interval)
        .def_property_readonly("trusted", &Judgment::trusted);
    py::class_<Demand>(m, "Demand")
        .def(
            py::init<Metric, Metric, Metric>(),
            py::arg("work"),
            py::arg("traffic"),
            py::arg("operations")
        );
    py::enum_<Bottleneck>(m, "Bottleneck")
        .value("OTHER", Bottleneck::Other)
        .value("LAUNCH", Bottleneck::Launch)
        .value("MEMORY", Bottleneck::Memory)
        .value("COMPUTE", Bottleneck::Compute);
    py::class_<Baseline>(m, "Baseline")
        .def(
            py::init<double, Demand, Bottleneck>(),
            py::arg("estimated_us"),
            py::arg("demand"),
            py::arg("bound")
        );
    py::class_<Estimate>(m, "Estimate")
        .def(
            py::init<std::string, double, Metric, Metric, std::optional<Demand>>(),
            py::arg("id"),
            py::arg("estimated_us"),
            py::arg("memory_mb"),
            py::arg("budget_mb"),
            py::arg("module")
        );
    py::class_<Screening>(m, "Screening")
        .def(
            py::init<std::size_t, double, double, bool, bool>(),
            py::arg("top_k"),
            py::arg("min_speedup"),
            py::arg("reduction_ratio"),
            py::arg("require_bottleneck_gain"),
            py::arg("prune_dominated")
        );
    py::enum_<Exclusion>(m, "Exclusion")
        .value("NONE", Exclusion::None)
        .value("UNKNOWN_MEMORY", Exclusion::UnknownMemory)
        .value("OVER_BUDGET", Exclusion::OverBudget)
        .value("OFF_BOTTLENECK", Exclusion::OffBottleneck)
        .value("BELOW_SPEEDUP", Exclusion::BelowSpeedup)
        .value("DOMINATED", Exclusion::Dominated)
        .value("OVERFLOW", Exclusion::Overflow);
    py::class_<Assessment>(m, "Assessment")
        .def_readonly("calibrated_us", &Assessment::calibrated_us)
        .def_readonly("speedup", &Assessment::speedup)
        .def_readonly("exclusion", &Assessment::exclusion)
        .def_readonly("optimal", &Assessment::optimal)
        .def_readonly("less_work", &Assessment::less_work)
        .def_readonly("less_traffic", &Assessment::less_traffic);
    py::class_<Shortlist>(m, "Shortlist")
        .def_readonly("baseline_us", &Shortlist::baseline_us)
        .def_readonly("assessments", &Shortlist::assessments)
        .def_readonly("ranked", &Shortlist::ranked);
    py::enum_<Stop>(m, "Stop")
        .value("CONTINUE", Stop::Continue)
        .value("RECALIBRATE", Stop::Recalibrate)
        .value("EFFICIENT", Stop::Efficient)
        .value("HEADROOM", Stop::Headroom)
        .value("PATIENCE", Stop::Patience);
    py::class_<Goal>(m, "Goal").def(
        py::init<double, double, double, std::size_t>(),
        py::arg("floor_ratio"),
        py::arg("target_efficiency"),
        py::arg("min_headroom"),
        py::arg("patience")
    );
    py::class_<Progress>(m, "Progress")
        .def_readonly("floor_us", &Progress::floor_us)
        .def_readonly("reference_us", &Progress::reference_us)
        .def_readonly("gap_us", &Progress::gap_us)
        .def_readonly("efficiency", &Progress::efficiency)
        .def_readonly("headroom", &Progress::headroom)
        .def_readonly("reason", &Progress::reason);
    m.def("adjudicate", &adjudicate);
    m.def("assess_progress", &assess_progress);
    m.def(
        "shortlist",
        [](const Baseline& baseline,
           const std::vector<Estimate>& candidates,
           const Screening& policy,
           const std::optional<evidence::ResidualModel>& model) {
            return shortlist(baseline, candidates, policy, model);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
