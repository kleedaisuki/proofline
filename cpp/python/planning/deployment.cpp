#include "proofline/planning/deployment.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_deployment(py::module_& m) {
    using namespace proofline::planning::deployment;
    py::class_<Scenario>(m, "Scenario")
        .def(
            py::init<Count, Count, double, double, double, inference::Routing>(),
            py::arg("prompt"),
            py::arg("generated"),
            py::arg("prefix_hit"),
            py::arg("ttft_ms"),
            py::arg("tpot_ms"),
            py::arg("routing")
        )
        .def_readonly("prompt", &Scenario::prompt)
        .def_readonly("generated", &Scenario::generated)
        .def_readonly("prefix_hit", &Scenario::prefix_hit)
        .def_readonly("ttft_ms", &Scenario::ttft_ms)
        .def_readonly("tpot_ms", &Scenario::tpot_ms);
    py::class_<Policy>(m, "Policy")
        .def(
            py::init<
                std::vector<Count>,
                double,
                Count,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                bool
            >(),
            py::arg("tp_degrees"),
            py::arg("batch_growth"),
            py::arg("frontier_steps"),
            py::arg("prefix_hit_cap"),
            py::arg("kv_pool_util"),
            py::arg("min_link_gbs"),
            py::arg("fallback_link_gbs"),
            py::arg("fast_link_gbs"),
            py::arg("fast_collective_us"),
            py::arg("slow_collective_us"),
            py::arg("pd_min_speedup"),
            py::arg("chunked_prefill"),
            py::arg("allow_pd_disagg")
        );
    py::class_<Offer>(m, "Offer")
        .def(
            py::init<inference::Machine, inference::Precision, Count, double, double, double>(),
            py::arg("machine"),
            py::arg("precision"),
            py::arg("devices"),
            py::arg("usable_bytes"),
            py::arg("link_gbs"),
            py::arg("hourly_usd")
        )
        .def_readonly("devices", &Offer::devices)
        .def_readonly("machine", &Offer::machine)
        .def_readonly("precision", &Offer::precision)
        .def_readonly("usable_bytes", &Offer::usable_bytes);
    py::class_<Rate>(m, "Rate")
        .def_readonly("tokens_per_second", &Rate::tokens_per_second)
        .def_readonly("usd_per_million", &Rate::usd_per_million);
    py::class_<Batch>(m, "Batch")
        .def_readonly("latency", &Batch::latency)
        .def_readonly("meets_slo", &Batch::meets_slo)
        .def_readonly("output", &Batch::output)
        .def_readonly("total", &Batch::total);
    py::class_<Split>(m, "Split")
        .def_readonly("degree", &Split::degree)
        .def_readonly("prefill_replicas", &Split::prefill_replicas)
        .def_readonly("decode_replicas", &Split::decode_replicas)
        .def_readonly("decode", &Split::decode)
        .def_readonly("output", &Split::output);
    py::enum_<Mode>(m, "Mode")
        .value("infeasible", Mode::Infeasible)
        .value("prefill_only", Mode::Prefill)
        .value("colocated", Mode::Colocated)
        .value("pd_disaggregated", Mode::Disaggregated);
    py::class_<Outcome>(m, "Outcome")
        .def_readonly("degree", &Outcome::degree)
        .def_readonly("replicas", &Outcome::replicas)
        .def_readonly("max_batch", &Outcome::max_batch)
        .def_readonly("fits_vram", &Outcome::fits_vram)
        .def_readonly("mode", &Outcome::mode)
        .def_readonly("objective", &Outcome::objective)
        .def_readonly("colocated", &Outcome::colocated)
        .def_readonly("disaggregated", &Outcome::disaggregated)
        .def_readonly("grid", &Outcome::grid)
        .def_readonly("weights_bytes", &Outcome::weights_bytes)
        .def_readonly("cache_bytes", &Outcome::cache_bytes)
        .def_readonly("fleet_hourly_usd", &Outcome::fleet_hourly_usd)
        .def_property_readonly("meets_slo", &Outcome::meets_slo);
    py::class_<Comparison>(m, "Comparison")
        .def_readonly("offer", &Comparison::offer)
        .def_readonly("outcome", &Comparison::outcome);
    py::class_<Recommendation>(m, "Recommendation")
        .def_readonly("primary", &Recommendation::primary)
        .def_readonly("sweep", &Recommendation::sweep)
        .def_readonly("economics", &Recommendation::economics)
        .def_readonly("evaluate_expert_offload", &Recommendation::evaluate_expert_offload);
    py::class_<Study>(m, "Study")
        .def(
            py::init<inference::Architecture, inference::Coefficients, Scenario, Policy>(),
            py::arg("model"),
            py::arg("costs"),
            py::arg("scenario"),
            py::arg("policy")
        )
        .def("assess", &Study::assess, py::arg("offer"), py::call_guard<py::gil_scoped_release>())
        .def(
            "sweep",
            [](const Study& study, const std::vector<Offer>& precisions) {
                py::gil_scoped_release release;
                return study.sweep(precisions);
            },
            py::arg("precisions")
        )
        .def(
            "compare",
            [](const Study& study, const std::vector<Offer>& offers) {
                py::gil_scoped_release release;
                return study.compare(offers);
            },
            py::arg("offers")
        )
        .def(
            "fit",
            [](const Study& study,
               const Offer& primary,
               const std::vector<Offer>& precisions,
               const std::vector<Offer>& comparisons) {
                py::gil_scoped_release release;
                return study.fit(primary, precisions, comparisons);
            },
            py::arg("primary"),
            py::arg("precisions"),
            py::arg("comparisons")
        );
}
} // namespace proofline::bindings
