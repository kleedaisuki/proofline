#include "proofline/evidence/paired.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string_view>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::evidence::paired;
using std::string_view;

constexpr std::array parity_names{
    "SKIPPED",
    "FAILED",
    "PASSED_SAME_DTYPE_ONLY",
    "PASSED_BASELINE_FP32_DRIFT",
    "PASSED"
};
constexpr std::array verdict_names{
    "FASTER",
    "SLOWER",
    "INCONCLUSIVE_NOISE",
    "CONFLICTING_METRICS",
    "INVALID_TIMING",
    "INSUFFICIENT_SAMPLES",
    "UNBALANCED_ODD_ITERS",
    "PARITY_FAILED",
    "REGRESSION_EXCEEDED"
};
constexpr std::array gate_names{
    "NOT_SET",
    "INVALID_TIMING",
    "PASS_POINT_ONLY",
    "FAIL_POINT_ONLY",
    "PASS",
    "FAIL",
    "INCONCLUSIVE"
};
constexpr std::array tiers{
    "MEASURED_UNVERIFIED_PARITY",
    "MEASURED_PARITY_FAILED",
    "MEASURED_INVALID_TIMING",
    "MEASURED_UNISOLATED_CALLABLE",
    "MEASURED_UNBOUND_WORKLOAD",
    "MEASURED_BASELINE_ONLY_BOUND",
    "MEASURED_SAME_DTYPE_ONLY",
    "MEASURED_BASELINE_FP32_DRIFT",
    "MEASURED"
};
constexpr std::array reasons{
    "",
    "cross_device_async_work_or_output_escaped_target_device",
    "cross_device_audit_probe_failed_or_incomplete",
    "side_stream_work_escaped_timed_stream",
    "delayed_historical_input_mutation_detected",
    "current_input_mutation_detected_during_timing",
    "compact_history_audit_unverified_storage_or_container_lifecycle",
    "rng_isolation_boundary_crossed_or_restore_failed"
};

bool
distinguishable(Verdict verdict) {
    return verdict == Verdict::Faster || verdict == Verdict::Slower;
}

Parity
parse_parity(string_view value) {
    for (std::size_t i = 0; i < parity_names.size(); ++i)
        if (value == parity_names[i])
            return static_cast<Parity>(i);
    throw py::value_error("unknown parity status");
}

Reference
parse_reference(string_view status) {
    if (status == "UNSUPPORTED" || status == "INTERNAL_DOWNCAST_UNVERIFIED")
        return Reference::Unavailable;
    if (status == "FAILED" || status == "ERROR")
        return Reference::Failed;
    return Reference::Verified;
}

py::dict
record(const Decision& decision) {
    using namespace py::literals;
    return py::dict(
        "regression_gate_status"_a = gate_names[static_cast<std::size_t>(decision.gate)],
        "point_estimate_regression_ok"_a = decision.point_ok,
        "confidence_regression_ok"_a = decision.confidence_ok,
        "performance_verdict"_a = verdict_names[static_cast<std::size_t>(decision.performance)],
        "verdict"_a = verdict_names[static_cast<std::size_t>(decision.verdict)],
        "evidence_tier"_a = tiers[static_cast<std::size_t>(decision.tier)],
        "speedup_valid"_a = decision.speedup_valid,
        "point_gate_passed"_a = decision.point_passed,
        "confidence_gate_passed"_a = decision.confidence_passed,
        "gate_passed"_a = decision.passed,
        "statistically_distinguishable"_a = distinguishable(decision.performance)
    );
}
} // namespace

void
bind_paired(py::module_& m) {
    using namespace proofline::evidence::paired;
    m.attr("minimum_blocks") = minimum_blocks;
    m.attr("minimum_pairs") = minimum_pairs;
    m.def(
        "probability",
        [](std::size_t positive, std::size_t negative) {
            return Signs{positive, negative, 0}.probability();
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "sign_test",
        [](const std::vector<double>& baseline, const std::vector<double>& candidate) {
            const Signs signs = block_signs(baseline, candidate);
            return std::tuple(signs.positive, signs.negative, signs.tied, signs.probability());
        },
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "parity",
        [](bool same, bool warm, bool timed, bool effects, string_view reference, bool drift) {
            const Parity grade =
                classify_parity({same, warm, timed, effects, parse_reference(reference), drift});
            return std::pair(
                grade != Parity::Failed,
                parity_names[static_cast<std::size_t>(grade)]
            );
        }
    );
    m.def(
        "exclusion",
        [](bool escaped,
           bool device_audit,
           bool stream,
           bool delayed,
           bool timed,
           bool history_audit,
           bool rng) {
            const Exclusion reason =
                exclusion({escaped, device_audit, stream, delayed, timed, history_audit, rng});
            return reasons[static_cast<std::size_t>(reason)];
        }
    );
    m.def("evidence_tier", [](string_view parity, bool isolated, bool unbound, bool baseline_only) {
        const Binding binding = unbound         ? Binding::Unbound
                                : baseline_only ? Binding::Baseline
                                                : Binding::Both;
        return tiers[static_cast<std::size_t>(
            classify({parse_parity(parity), isolated, binding}, true)
        )];
    });

    py::class_<Confidence>(m, "Confidence")
        .def(
            py::init<Bounds, Bounds, double, std::size_t, std::size_t, bool>(),
            py::arg("speedup"),
            py::arg("mean_delta"),
            py::arg("sign_p"),
            py::arg("positive"),
            py::arg("negative"),
            py::arg("conflicting") = false
        )
        .def_property_readonly("significant", &Confidence::significant)
        .def_property_readonly(
            "conflict",
            [](const Confidence& c) { return interpret(c) == Verdict::Conflicting; }
        )
        .def_property_readonly("distinguishable", [](const Confidence& c) {
            return distinguishable(interpret(c));
        });
    py::class_<Regression>(m, "Regression")
        .def(py::init<double, std::optional<Bounds>>(), py::arg("point"), py::arg("interval"));
    m.def(
        "assess_pair",
        [](std::size_t count,
           string_view parity,
           bool isolated,
           bool bound,
           const std::optional<Regression>& regression,
           const std::optional<Confidence>& confidence,
           std::optional<double> max_regression) {
            const Provenance origin{
                parse_parity(parity),
                isolated,
                bound ? Binding::Both : Binding::Unbound
            };
            return record(assess_pair({origin, count, regression, confidence, max_regression}));
        },
        py::arg("count"),
        py::arg("parity"),
        py::arg("isolated"),
        py::arg("bound"),
        py::arg("regression"),
        py::arg("confidence"),
        py::arg("max_regression")
    );
}
} // namespace proofline::bindings
