#include "proofline/performance/comparison.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::performance;

Reading
reading(py::handle value) {
    if (py::isinstance<py::bool_>(value))
        return {};
    if (py::isinstance<py::float_>(value))
        return Reading(value.cast<double>());
    if (!py::isinstance<py::int_>(value))
        return {};
    int overflow = 0;
    const long long compact = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (!overflow)
        return Reading(compact);
    const py::int_ absolute = py::reinterpret_steal<py::int_>(PyNumber_Absolute(value.ptr()));
    if (!absolute)
        throw py::error_already_set();
    const std::size_t bits = absolute.attr("bit_length")().cast<std::size_t>();
    const std::string bytes =
        absolute.attr("to_bytes")((bits + 7) / 8, "little").cast<std::string>();
    return Reading(
        Magnitude(bytes.begin(), bytes.end()),
        py::reinterpret_borrow<py::object>(value) < py::int_(0)
    );
}

// Cache the catalog and Python field names per configuration. An invalid
// raw field takes precedence over a valid rounded display field.
struct Column {
    std::string key, label;
    std::size_t priority;
    bool higher;
    py::str field, raw;

    std::optional<Reading>
    extract(const py::dict& report) const {
        if (report.contains(raw))
            return reading(report[raw]);
        if (report.contains(field))
            return reading(report[field]);
        return std::nullopt;
    }
};

using Definition = std::tuple<std::string, std::string, std::size_t, bool>;

struct Policy {
    std::vector<Column> columns;

    explicit Policy(const std::vector<Definition>& definitions) {
        columns.reserve(definitions.size());
        for (const auto& [key, label, priority, higher] : definitions)
            columns.push_back({key, label, priority, higher, py::str(key), py::str(key + "_raw")});
    }
};

py::int_
decode(const Magnitude& digits) {
    if (digits.size() <= sizeof(std::uint64_t)) {
        std::uint64_t result = 0;
        for (auto i = digits.rbegin(); i != digits.rend(); ++i)
            result = (result << 8) | *i;
        return py::int_(result);
    }
    return py::type::of(py::int_(0))
        .attr("from_bytes")(
            py::bytes(reinterpret_cast<const char*>(digits.data()), digits.size()),
            "little"
        );
}

py::object
fraction(const SignedRatio& ratio) {
    const py::object numerator = decode(ratio.numerator);
    const py::object fraction_type = py::module_::import("fractions").attr("Fraction");
    return fraction_type(ratio.negative ? -numerator : numerator, decode(ratio.denominator));
}

py::object
optional_fraction(const std::optional<SignedRatio>& ratio) {
    return ratio ? fraction(*ratio) : py::none();
}

const char*
status(GateReason reason, bool passed, bool gated) {
    switch (reason) {
    case GateReason::IncompleteTrace:
        return "UNEVALUABLE_INCOMPLETE_TRACE";
    case GateReason::Comparable:
        return !gated ? "NO_GATE" : passed ? "PASS" : "FAIL_REGRESSION_EXCEEDED";
    case GateReason::MissingPrimary:
        return gated ? "UNEVALUABLE_MISSING_PRIMARY_METRIC" : "NO_GATE_MISSING_PRIMARY_METRIC";
    case GateReason::InvalidPrimary:
        return gated ? "UNEVALUABLE_INVALID_PRIMARY_METRIC" : "NO_GATE_INVALID_PRIMARY_METRIC";
    case GateReason::NoMetrics:
        return gated ? "UNEVALUABLE_NO_COMPARABLE_METRICS" : "NO_GATE_NO_COMPARABLE_METRICS";
    case GateReason::ZeroBaseline:
        return gated ? "UNEVALUABLE_ZERO_BASELINE" : "NO_GATE_ZERO_BASELINE_UNDEFINED";
    case GateReason::Overflow:
        return gated ? "UNEVALUABLE_NONFINITE_DERIVED_METRIC" : "NO_GATE_NONFINITE_DERIVED_METRIC";
    }
    throw std::logic_error("Unknown gate reason");
}
} // namespace

void
bind_comparison(py::module_& m) {
    using namespace proofline::performance;
    py::class_<MetricChange>(m, "Change")
        .def_readonly("index", &MetricChange::index)
        .def_property_readonly("delta", [](const MetricChange& c) { return fraction(c.delta); })
        .def_property_readonly(
            "percent",
            [](const MetricChange& c) { return optional_fraction(c.percent); }
        )
        .def_property_readonly("status", [](const MetricChange& c) {
            return c.status == ChangeStatus::Defined        ? "ok"
                   : c.status == ChangeStatus::ZeroBaseline ? "zero_baseline"
                                                            : "nonfinite_derived_percentage";
        });
    py::class_<ComparisonResult>(m, "Result")
        .def_readonly("changes", &ComparisonResult::changes)
        .def_readonly("rejected", &ComparisonResult::rejected)
        .def_readonly("primary", &ComparisonResult::primary)
        .def_readonly("passed", &ComparisonResult::passed)
        .def_readonly("ordering", &ComparisonResult::ordering)
        .def_property_readonly(
            "status",
            [](const ComparisonResult& c) { return status(c.reason, c.passed, c.gated); }
        )
        .def_property_readonly("regression_pct", [](const ComparisonResult& c) {
            return optional_fraction(c.regression_pct);
        });
    py::class_<Policy>(m, "Policy")
        .def(py::init<const std::vector<Definition>&>())
        .def(
            "compare",
            [](const Policy& policy,
               const py::dict& baseline,
               const py::dict& candidate,
               const py::object& limit,
               const std::optional<std::string>& primary,
               const std::optional<std::string>& baseline_error,
               const std::optional<std::string>& candidate_error) {
                ComparisonRequest request;
                request.primary = primary;
                request.baseline_error = baseline_error;
                request.candidate_error = candidate_error;
                if (!limit.is_none())
                    request.limit_pct = reading(limit);
                request.metrics.reserve(policy.columns.size());
                for (const Column& column : policy.columns) {
                    request.metrics.push_back(
                        {column.key,
                         column.label,
                         column.priority,
                         column.higher,
                         column.extract(baseline),
                         column.extract(candidate)}
                    );
                }
                py::gil_scoped_release release;
                return compare(request);
            }
        );
}
} // namespace proofline::bindings
