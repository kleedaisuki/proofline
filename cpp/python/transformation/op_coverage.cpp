#include "proofline/transformation/op_coverage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <unordered_map>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation;
using Id = semantics::Id;
using Set = std::unordered_set<Id>;

// Compact opaque Python IDs at the boundary, including historical reports
// whose IDs exceed int64. Snapshot in one pass instead of round-tripping
// every group through Python lists, then return the inverse map for diagnostics.
class OperationIds {
public:
    std::optional<Set>
    scope(const py::object& ids) {
        if (ids.is_none())
            return std::nullopt;
        Set result;
        result.reserve(py::len(ids));
        for (const py::handle id : ids)
            result.insert(intern(id));
        return result;
    }

    OperationGroups
    groups(const py::list& entries, bool cached) {
        OperationGroups result;
        result.reserve(entries.size());
        for (const py::handle entry : entries) {
            auto& refs = result.emplace_back();
            if (!py::isinstance<py::dict>(entry))
                continue;
            const auto group = py::reinterpret_borrow<py::dict>(entry);
            py::object members = group.contains(ops_) ? py::object(group[ops_]) : py::none();
            if (cached && !py::isinstance<py::list>(members) && group.contains(nodes_))
                members = group[nodes_];
            if (!py::isinstance<py::list>(members))
                continue;
            refs.reserve(py::len(members));
            for (const py::handle id : members) {
                if (!PyLong_Check(id.ptr()) || PyBool_Check(id.ptr()) || id < zero_) {
                    refs.emplace_back();
                    break;
                }
                refs.emplace_back(intern(id));
            }
        }
        return result;
    }

    py::list
    original() const {
        return py::list(ids_);
    }

private:
    Id
    intern(py::handle value) {
        // This dictionary is private to one call and append-only. Every
        // value is an owned, exact Python integer in the current index range.
        PyObject* existing = PyDict_GetItemWithError(ids_.ptr(), value.ptr());
        if (existing)
            return static_cast<Id>(PyLong_AsSsize_t(existing));
        if (PyErr_Occurred())
            throw py::error_already_set();
        const Id index = static_cast<Id>(ids_.size());
        ids_[value] = index;
        return index;
    }

    py::int_ zero_{0};
    py::dict ids_;
    py::str ops_{"op_ids"};
    py::str nodes_{"node_ids"};
};

std::pair<OperationCoverage, py::list>
read_coverage(
    bool has_work,
    bool allow_hoist,
    std::optional<std::size_t> declared,
    const py::object& required,
    const py::object& universe,
    const py::list& cached,
    const py::list& forward
) {
    OperationIds ids;
    const CoverageScope
        scope{has_work, allow_hoist, declared, ids.scope(required), ids.scope(universe)};
    const OperationGroups cache = ids.groups(cached, true);
    const OperationGroups kernels = ids.groups(forward, false);
    return {assess_coverage(scope, cache, kernels), ids.original()};
}

// Kernel manifests have two historical latency spellings, each with a
// display and an optional raw field. Decode each row once while holding the
// host reference; the native schedule then sees only valid observations.
bool
display_agrees(double raw, double display) {
    return (raw == 0.) == (display == 0.)
           && std::abs(raw - display) <= std::max(0.015, 1e-3 * std::max(raw, display));
}

std::optional<double>
cost(py::handle value) {
    if (!value
        || PyBool_Check(value.ptr())
        || (!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr())))
        return {};
    const double v = PyFloat_AsDouble(value.ptr());
    if (v == -1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError))
            throw py::error_already_set();
        PyErr_Clear();
        return {};
    }
    return v >= 0. && std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
}

struct KernelLedger {
    std::vector<std::string> errors;
    std::vector<double> timings;
    std::vector<double> raw;
    std::size_t infeasible{};
};

struct LedgerReader {
    struct Field {
        py::str raw;
        py::str display;
    };

    const std::array<Field, 2> names{
        {{py::str("T_fused_us_raw"), py::str("T_fused_us")},
         {py::str("t_est_us_raw"), py::str("t_est_us")}}
    };
    const py::str kernel_id{"kernel_id"};
    const py::str infeasible{"infeasible"};

    struct Latency {
        std::optional<double> value;
        bool raw{};
    };

    static py::object
    field(const py::dict& row, const py::str& key) {
        return row.contains(key) ? py::object(row[key]) : py::object();
    }

    Latency
    latency(
        const py::dict& row,
        std::size_t index,
        const std::string& phase,
        std::vector<std::string>& errors
    ) const {
        const auto error = [&](const char* reason, const char* suffix = "") {
            errors.push_back(
                reason + phase + "_kernel_latency" + suffix + "[" + std::to_string(index) + "]"
            );
            return Latency{};
        };
        bool null_raw = false;
        Latency result{};
        for (const Field& name : names) {
            const py::object raw = field(row, name.raw);
            const py::object display = field(row, name.display);
            const bool displayed = display && !display.is_none();
            if (raw && raw.is_none()) {
                if (displayed)
                    return error("null_raw_with_display_");
                null_raw = true;
                continue;
            }
            if (!raw && !displayed)
                continue;
            const auto v = cost(raw ? raw : display);
            if (!v)
                return error("invalid_", raw ? "_raw" : "");
            if (raw && displayed) {
                const auto d = cost(display);
                if (!d)
                    return error("invalid_");
                if (!display_agrees(*v, *d))
                    return error("conflicting_", "_raw_vs_display");
            }
            if (result.value && !null_raw) {
                if (raw && result.raw) {
                    if (*result.value != *v)
                        return error("conflicting_", "_raw");
                } else if (!display_agrees(*result.value, *v))
                    return error("conflicting_");
            }
            if (!result.value || raw)
                result = {v, static_cast<bool>(raw)};
        }
        return null_raw ? error("invalid_or_null_") : result;
    }

    KernelLedger
    read(
        const py::list& rows,
        const std::string& phase,
        py::set seen,
        const std::unordered_map<std::size_t, std::string>& failures
    ) const {
        KernelLedger ledger;
        ledger.timings.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const py::object item = rows[i];
            if (!py::isinstance<py::dict>(item) || !py::len(item)) {
                ledger.errors.push_back(
                    "corrupt_or_empty_" + phase + "_kernel_entry[" + std::to_string(i) + "]"
                );
                continue;
            }
            const py::dict row = py::reinterpret_borrow<py::dict>(item);
            const py::object id = field(row, kernel_id);
            const py::object name =
                id && PyUnicode_Check(id.ptr()) ? id.attr("strip")() : py::none();
            if (name.is_none() || !py::len(name))
                ledger.errors.push_back(
                    "missing_" + phase + "_kernel_id[" + std::to_string(i) + "]"
                );
            else if (seen.contains(name))
                ledger.errors.push_back(
                    "duplicate_" + phase + "_kernel_id(" + name.cast<std::string>() + ")"
                );
            else
                seen.add(name);
            const py::object flag = field(row, infeasible);
            if (!flag || !PyBool_Check(flag.ptr()))
                ledger.errors.push_back(
                    "missing_or_nonbool_" + phase + "_infeasible_flag[" + std::to_string(i) + "]"
                );
            else if (flag.ptr() == Py_True)
                ++ledger.infeasible;
            const auto timing = latency(row, i, phase, ledger.errors);
            if (timing.value) {
                ledger.timings.push_back(*timing.value);
                if (timing.raw)
                    ledger.raw.push_back(*timing.value);
            }
            if (const auto it = failures.find(i); it != failures.end())
                ledger.errors.push_back(it->second);
        }
        return ledger;
    }
};
} // namespace

void
bind_op_coverage(py::module_& m) {
    using namespace proofline::transformation;
    py::enum_<CoverageError>(m, "CoverageError")
        .value("EMPTY", CoverageError::Empty)
        .value("INVALID", CoverageError::Invalid)
        .value("OUTSIDE_GRAPH", CoverageError::OutsideGraph)
        .value("DUPLICATE", CoverageError::Duplicate);
    py::class_<GroupFailure>(m, "GroupFailure")
        .def_readonly("group", &GroupFailure::group)
        .def_readonly("reason", &GroupFailure::reason)
        .def_readonly("operation", &GroupFailure::operation);
    py::class_<OperationCoverage>(m, "OperationCoverage")
        .def_readonly("cached_errors", &OperationCoverage::cached_errors)
        .def_readonly("forward_errors", &OperationCoverage::forward_errors)
        .def_readonly("overlap", &OperationCoverage::overlap)
        .def_readonly("missing", &OperationCoverage::missing)
        .def_readonly("cache_forbidden", &OperationCoverage::cache_forbidden)
        .def_readonly("missing_forward", &OperationCoverage::missing_forward)
        .def_readonly("missing_declaration", &OperationCoverage::missing_declaration)
        .def_readonly("size_mismatch", &OperationCoverage::size_mismatch)
        .def_readonly("covered", &OperationCoverage::covered)
        .def_property_readonly("complete", &OperationCoverage::complete);
    m.def("read_coverage", &read_coverage);
    py::class_<KernelLedger>(m, "KernelLedger")
        .def_readonly("errors", &KernelLedger::errors)
        .def_readonly("timings", &KernelLedger::timings)
        .def_readonly("raw", &KernelLedger::raw)
        .def_readonly("infeasible", &KernelLedger::infeasible);
    m.def("display_agrees", &display_agrees);
    m.def(
        "read_ledger",
        [reader = LedgerReader{}](
            const py::list& rows,
            const std::string& phase,
            py::set seen,
            const std::unordered_map<std::size_t, std::string>& errors
        ) { return reader.read(rows, phase, seen, errors); }
    );
    m.def(
        "kernel_latency",
        [reader = LedgerReader{}](const py::dict& row, std::size_t i, const std::string& phase) {
            std::vector<std::string> errors;
            const auto latency = reader.latency(row, i, phase, errors);
            return std::pair{latency.value, std::move(errors)};
        }
    );
}
} // namespace proofline::bindings
