#include "proofline/evidence/diagnosis.hpp"
#include "proofline/evidence/intervention.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::evidence::diagnosis;

std::vector<Index>
indexes(std::span<const Index> values) {
    return {values.begin(), values.end()};
}
} // namespace

void
bind_diagnosis(py::module_& m) {
    using namespace proofline::evidence::diagnosis;
    using Flag = std::optional<bool>;
    using Metric = std::optional<double>;

    py::class_<Replays>(m, "Replays")
        .def(
            py::init<Flag, Flag, Flag, Flag, bool, bool>(),
            py::arg("reference"),
            py::arg("baseline"),
            py::arg("candidate"),
            py::arg("promoted"),
            py::arg("opaque"),
            py::arg("repeats_match")
        );
    py::class_<Contrast>(m, "Contrast")
        .def(
            py::init<bool, bool, bool, bool, bool, bool, bool, bool, bool, bool, bool>(),
            py::arg("vs_reference"),
            py::arg("vs_baseline"),
            py::arg("vs_promoted"),
            py::arg("structural"),
            py::arg("shared_nonfinite"),
            py::arg("reference_nonfinite"),
            py::arg("candidate_nonfinite"),
            py::arg("nonfinite_mismatch"),
            py::arg("only_underflow"),
            py::arg("promoted_reference_nonfinite"),
            py::arg("independent_promoted_mismatch")
        );
    m.def(
        "diagnose",
        [](Replays runs,
           Contrast contrast,
           bool bound_exceeded,
           bool high,
           bool incomplete,
           bool tf32_confirmed,
           bool tf32_failed,
           bool allow_matching_nonfinite) {
            const Tf32Probe tf32 = tf32_confirmed ? Tf32Probe::Confirmed
                                   : tf32_failed  ? Tf32Probe::Failed
                                                  : Tf32Probe::Unconfirmed;
            const Diagnosis result = diagnose(
                {runs, contrast, {bound_exceeded, high, incomplete}, tf32, allow_matching_nonfinite}
            );
            static constexpr std::array names{
                "reference_instability",
                "candidate_instability",
                "promotion_instability",
                "opaque",
                "mutation",
                "unresolved_promotion",
                "formula",
                "structure",
                "tf32",
                "indeterminate_tf32",
                "unresolved_reference",
                "overflow",
                "underflow",
                "precision",
                "baseline_instability",
                "baseline_drift",
                "shared_nonfinite",
                "static_bound",
                "static_incomplete"
            };
            std::vector<const char*> causes;
            for (Cause cause : result.causes)
                causes.push_back(names.at(static_cast<std::size_t>(cause)));
            return std::tuple(result.passed, causes, static_cast<std::size_t>(result.witness));
        },
        py::arg("runs"),
        py::arg("contrast"),
        py::arg("bound_exceeded"),
        py::arg("high"),
        py::arg("incomplete"),
        py::arg("tf32_confirmed"),
        py::arg("tf32_failed"),
        py::arg("allow_matching_nonfinite")
    );

    py::class_<Error>(m, "Error")
        .def(
            py::init<Metric, double, std::size_t, std::size_t>(),
            py::arg("magnitude"),
            py::arg("violation"),
            py::arg("nonfinite"),
            py::arg("finite")
        );
    py::enum_<Control>(m, "Control")
        .value("DIRECT", Control::Direct)
        .value("UPSTREAM", Control::Upstream)
        .value("INVALID_INPUT", Control::InvalidInput)
        .value("UNSTABLE_REFERENCE", Control::UnstableReference)
        .value("CONFOUNDED", Control::Confounded);
    py::class_<Intervention>(m, "Intervention")
        .def(
            py::init<Error, double, bool>(),
            py::arg("original"),
            py::arg("threshold_pct"),
            py::arg("exact")
        )
        .def("bypass", &Intervention::bypass)
        .def(
            "substitute",
            [](const Intervention& intervention, const Error& after, bool passed, bool structural) {
                const Effect result = intervention.substitute(after, passed, structural);
                return std::tuple(result.verified, result.reduction, result.nonfinite);
            }
        )
        .def("input", &Intervention::input)
        .def("quantized", &Intervention::quantized);

    py::class_<Layer>(m, "Layer")
        .def(
            py::init<Index, bool, bool, bool, bool, bool, bool, bool, bool, Metric, Metric>(),
            py::arg("order"),
            py::arg("root"),
            py::arg("unpaired"),
            py::arg("inputs_passed"),
            py::arg("inputs_match"),
            py::arg("outputs_passed"),
            py::arg("outputs_changed"),
            py::arg("captured_arguments"),
            py::arg("reference_available"),
            py::arg("amplification"),
            py::arg("change")
        );
    py::class_<Probe>(m, "Probe")
        .def(
            py::init<Index, bool, bool, bool, bool, Metric, Metric>(),
            py::arg("invocation"),
            py::arg("verified"),
            py::arg("upstream"),
            py::arg("failed"),
            py::arg("substitution_failed_parity"),
            py::arg("reduction"),
            py::arg("nonfinite_reduction")
        );
    py::class_<ProbePlan>(m, "ProbePlan")
        .def(py::init<std::vector<Layer>, std::size_t>(), py::arg("layers"), py::arg("budget"))
        .def_property_readonly("first", &ProbePlan::first)
        .def_property_readonly("amplifier", &ProbePlan::amplifier)
        .def_property_readonly(
            "bypasses",
            [](const ProbePlan& plan) { return indexes(plan.bypasses()); }
        )
        .def(
            "substitutions",
            [](const ProbePlan& plan, std::size_t used) {
                return indexes(plan.substitutions(used));
            }
        )
        .def(
            "backtrack",
            [](const ProbePlan& plan, std::size_t used, const std::vector<Probe>& probes) {
                return plan.backtrack(used, probes);
            }
        )
        .def(
            "locate",
            [](const ProbePlan& plan,
               std::optional<Index> first,
               const std::vector<Probe>& probes) {
                static constexpr std::array names{
                    "unknown",
                    "substitution",
                    "first_divergence_layer",
                    "upstream_unhooked_op",
                    "worst_amplifier_layer"
                };
                const Localization result = plan.locate(first, probes);
                return std::pair(names.at(static_cast<std::size_t>(result.source)), result.index);
            }
        );
}
} // namespace proofline::bindings
