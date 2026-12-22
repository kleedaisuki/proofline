#include "proofline/kernels/schedule_signatures.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "semantics/capture.hpp"

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels::signatures;

bool
sequence(py::handle value) {
    return value && (PyTuple_Check(value.ptr()) || PyList_Check(value.ptr()));
}

std::optional<Dimension>
integer(py::handle value) {
    if (value && PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr()))
        return value.cast<Dimension>();
    return {};
}

std::optional<bool>
flag(py::handle value) {
    if (value && PyBool_Check(value.ptr()))
        return value.is(py::bool_(true));
    return {};
}

std::optional<double>
cost(py::handle value) {
    if (value
        && !PyBool_Check(value.ptr())
        && (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr()))) {
        const double result = PyFloat_AsDouble(value.ptr());
        if (!PyErr_Occurred())
            return result;
        if (!PyErr_ExceptionMatches(PyExc_OverflowError))
            throw py::error_already_set();
        PyErr_Clear();
    }
    return {};
}

Shape
spatial(py::handle value) {
    if (const auto scalar = integer(value))
        return {*scalar};
    Shape result;
    if (sequence(value)) {
        for (const py::handle axis : py::reinterpret_borrow<py::sequence>(value)) {
            const auto part = integer(axis);
            if (!part)
                return {};
            result.push_back(*part);
        }
    }
    return result;
}

// Keep interned field references with this binding, never in the C++ plan.
struct ScheduleFields {
    CaptureFields capture;
    py::str Q_fwd{"Q_fwd"}, W_fwd{"W_fwd"}, batch{"batch"}, c_in{"c_in"}, c_out{"c_out"},
        d_qk{"d_qk"}, d_v{"d_v"}, dropout_p{"dropout_p"}, groups{"groups"}, h_kv{"h_kv"},
        h_out{"h_out"}, h_q{"h_q"}, has_attn_mask{"has_attn_mask"}, has_bias{"has_bias"},
        in_shapes{"in_shapes"}, inferred_h_kv{"inferred_h_kv"}, is_causal{"is_causal"},
        is_depthwise{"is_depthwise"}, is_last_dim{"is_last_dim"}, k{"k"}, kh{"kh"}, kind{"kind"},
        kw{"kw"}, m{"m"}, n{"n"}, n_kv{"n_kv"}, n_q{"n_q"}, normalized_shape{"normalized_shape"},
        padding{"padding"}, stride{"stride"}, transposed{"transposed"}, w_out{"w_out"};
};

OperationFacts
read(const ScheduleFields& keys, const py::dict& data, const std::string& kind) {
    OperationFacts facts{};
    const auto attr = [&](const py::str& key) -> py::handle {
        return py::handle(PyDict_GetItem(data.ptr(), key.ptr()));
    };
    if (kind == "gemm" || kind == "conv") {
        const py::handle bias = attr(keys.has_bias);
        facts.bias = bias && py::cast<bool>(bias);
        if (kind == "gemm") {
            if (attr(keys.m) && attr(keys.n) && attr(keys.k)) {
                facts.operation = Dense{
                    attr(keys.batch) ? attr(keys.batch).cast<Dimension>() : 1,
                    attr(keys.m).cast<Dimension>(),
                    attr(keys.n).cast<Dimension>(),
                    attr(keys.k).cast<Dimension>()
                };
            }
        } else {
            facts.operation = Convolution{
                integer(attr(keys.batch)),
                integer(attr(keys.h_out)),
                integer(attr(keys.w_out)),
                integer(attr(keys.c_out)),
                integer(attr(keys.c_in)),
                integer(attr(keys.groups)),
                integer(attr(keys.kh)),
                integer(attr(keys.kw)),
                spatial(attr(keys.stride)),
                spatial(attr(keys.padding)),
                flag(attr(keys.is_depthwise)),
                flag(attr(keys.transposed))
            };
        }
    } else if (kind == "sdpa") {
        py::handle hkv = attr(keys.inferred_h_kv);
        if (!hkv || hkv.is_none())
            hkv = attr(keys.h_kv);
        facts.operation = AttentionFacts{
            {integer(attr(keys.batch)).value_or(0),
             integer(attr(keys.h_q)).value_or(0),
             integer(hkv).value_or(0),
             integer(attr(keys.n_q)).value_or(0),
             integer(attr(keys.n_kv)).value_or(0),
             integer(attr(keys.d_qk)).value_or(0),
             integer(attr(keys.d_v)).value_or(0)},
            flag(attr(keys.is_causal)),
            flag(attr(keys.has_attn_mask)),
            static_cast<bool>(attr(keys.dropout_p)),
            cost(attr(keys.dropout_p))
        };
    } else if (kind == "pointwise" || kind == "elementwise") {
        facts.operation = Pointwise{};
    }
    const py::handle inputs = attr(keys.in_shapes);
    if (sequence(inputs) && py::len(inputs)) {
        const py::object first = py::reinterpret_borrow<py::sequence>(inputs)[0];
        if (sequence(first))
            facts.reduction.input_shape = spatial(first);
    }
    if (sequence(attr(keys.normalized_shape)))
        facts.reduction.normalized = spatial(attr(keys.normalized_shape));
    facts.reduction.last_axis = flag(attr(keys.is_last_dim)).value_or(false);
    return facts;
}
} // namespace

void
bind_schedule_signatures(py::module_& module) {
    using namespace proofline::kernels::signatures;
    py::class_<GemmJob>(module, "GemmJob")
        .def_readonly("dimensions", &GemmJob::dimensions)
        .def_readonly("epilogue", &GemmJob::epilogue)
        .def_readonly("instances", &GemmJob::instances);
    py::class_<AttentionJob>(module, "AttentionJob")
        .def_readonly("dimensions", &AttentionJob::dimensions)
        .def_readonly("causal", &AttentionJob::causal)
        .def_readonly("instances", &AttentionJob::instances);
    py::class_<ReductionJob>(module, "ReductionJob")
        .def_readonly("kind", &ReductionJob::kind)
        .def_readonly("rows", &ReductionJob::rows)
        .def_readonly("width", &ReductionJob::width)
        .def_readonly("instances", &ReductionJob::instances);
    py::class_<Coverage>(module, "Coverage")
        .def_readonly("eligible", &Coverage::eligible)
        .def_readonly("attempted_shapes", &Coverage::attempted_shapes)
        .def_readonly("feasible_shapes", &Coverage::feasible_shapes)
        .def_readonly("feasible_jobs", &Coverage::feasible_jobs)
        .def_readonly("feasible_instances", &Coverage::feasible_instances)
        .def_readonly("invalid", &Coverage::invalid)
        .def_readonly("work_percent", &Coverage::work_percent);
    py::class_<Batch>(module, "Batch")
        .def_readonly("gemms", &Batch::gemms)
        .def_readonly("attention", &Batch::attention)
        .def_readonly("reductions", &Batch::reductions)
        .def_readonly("skipped_convolutions", &Batch::skipped_convolutions)
        .def_property_readonly(
            "exclusions",
            [](const Batch& batch) {
                py::list rows;
                for (const auto& issue : batch.exclusions)
                    rows.append(py::make_tuple(issue.id, issue.reason));
                return rows;
            }
        )
        .def_property_readonly(
            "assignments",
            [](const Batch& batch) {
                py::list rows;
                for (const auto& link : batch.assignments)
                    rows.append(py::make_tuple(link.id, link.job));
                return rows;
            }
        )
        .def("coverage", &Batch::coverage, py::call_guard<py::gil_scoped_release>());
    py::class_<WorkLedger>(module, "WorkLedger")
        .def_readonly("all", &WorkLedger::all)
        .def_readonly("required", &WorkLedger::required)
        .def_readonly("invalid", &WorkLedger::invalid);
    module.def(
        "prepare",
        [keys = ScheduleFields{}](
            py::sequence nodes,
            bool schedule,
            std::size_t gemm,
            std::size_t attention,
            std::size_t reduction
        ) {
            WorkLedger work;
            work.all.reserve(nodes.size());
            semantics::Capture capture{};
            capture.slice = true;
            capture.outputs.emplace();
            std::vector<OperationFacts> facts;
            for (const py::handle node : nodes) {
                const auto flops = cost(py::getattr(node, keys.W_fwd, py::none()));
                const auto traffic = cost(py::getattr(node, keys.Q_fwd, py::none()));
                const std::string kind =
                    schedule ? node.attr(keys.kind).cast<std::string>() : std::string{};
                if (!schedule
                    || (facts.empty()
                        && !starts_schedule(
                            kind,
                            node.attr(keys.capture.name).cast<std::string>()
                        ))) {
                    work.record(node.attr(keys.capture.id).cast<semantics::Id>(), flops, traffic);
                    continue;
                }
                if (facts.empty()) {
                    capture.instructions.reserve(nodes.size());
                    facts.reserve(nodes.size());
                }
                const py::dict attrs = node.attr(keys.capture.attrs).cast<py::dict>();
                capture.instructions.push_back(keys.capture.read(node, attrs, capture.outputs));
                const semantics::Id id = capture.instructions.back().id;
                work.record(id, flops, traffic);
                facts.push_back(read(keys, attrs, kind));
                facts.back().id = id;
                facts.back().work = flops;
            }
            py::gil_scoped_release release;
            Batch batch;
            if (!facts.empty())
                batch = prepare(
                    semantics::prepare_region(std::move(capture)),
                    facts,
                    {gemm, attention, reduction}
                );
            return std::pair{std::move(work), std::move(batch)};
        },
        py::arg("nodes"),
        py::arg("schedule"),
        py::arg("gemm"),
        py::arg("attention"),
        py::arg("reduction")
    );
}
} // namespace proofline::bindings
