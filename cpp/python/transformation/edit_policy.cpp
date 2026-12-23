#include "proofline/transformation/edit_policy.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_edit_policy(py::module_& m) {
    using namespace proofline::transformation::rewrites;
    py::enum_<Numerics>(m, "Numerics")
        .value("EXACT", Numerics::Exact)
        .value("ALGEBRAIC", Numerics::Algebraic)
        .value("NUMERICAL", Numerics::Numerical);
    py::class_<RewritePolicy>(m, "Policy")
        .def(
            py::init<
                expression::Expression,
                double,
                std::size_t,
                Numerics,
                bool,
                bool,
                bool,
                bool,
                bool,
                bool
            >(),
            py::arg("contraction"),
            py::arg("write_cost"),
            py::arg("projection_min_count"),
            py::arg("numerics"),
            py::arg("identities"),
            py::arg("cse"),
            py::arg("matrix_chain"),
            py::arg("shared_input"),
            py::arg("eval_batch_norm"),
            py::arg("manual_sdpa")
        );
    py::class_<Verdict>(m, "Verdict")
        .def_readonly("apply", &Verdict::apply)
        .def_readonly("reason", &Verdict::reason);
    py::class_<ProductChoice>(m, "ProductChoice")
        .def_readonly("verdict", &ProductChoice::verdict)
        .def_readonly("original_work", &ProductChoice::original_work)
        .def_readonly("original_elements", &ProductChoice::original_elements)
        .def_readonly("original_score", &ProductChoice::original_score)
        .def_readonly("candidate_score", &ProductChoice::candidate_score)
        .def_readonly("candidate", &ProductChoice::candidate);
    py::class_<ChainSample>(m, "ChainSample").def(py::init<Shape, double>());
    py::class_<ChainVariant>(m, "ChainVariant")
        .def_readonly("shape", &ChainVariant::shape)
        .def_readonly("weight", &ChainVariant::weight)
        .def_readonly("weighted_gain", &ChainVariant::weighted_gain)
        .def_readonly("choice", &ChainVariant::choice);
    py::class_<Projection>(m, "Projection")
        .def(
            py::init<
                std::vector<std::size_t>,
                std::size_t,
                std::size_t,
                std::size_t,
                bool,
                bool,
                bool,
                bool
            >(),
            py::arg("widths"),
            py::arg("input_width"),
            py::arg("rows"),
            py::arg("element_bytes"),
            py::arg("has_bias"),
            py::arg("copy_outputs"),
            py::arg("pack_each_call"),
            py::arg("training")
        );
    py::class_<ProjectionChoice>(m, "ProjectionChoice")
        .def_readonly("verdict", &ProjectionChoice::verdict)
        .def_readonly("original_seconds", &ProjectionChoice::original_seconds)
        .def_readonly("packed_seconds", &ProjectionChoice::packed_seconds)
        .def_readonly("original_bytes", &ProjectionChoice::original_bytes)
        .def_readonly("packed_bytes", &ProjectionChoice::packed_bytes)
        .def_readonly("packing_bytes", &ProjectionChoice::packing_bytes)
        .def_readonly("copy_bytes", &ProjectionChoice::copy_bytes);
    m.def(
        "chain",
        [](const std::vector<compiler::Edge>& shapes,
           const std::vector<compiler::Edge>& steps,
           const RewritePolicy& policy) { return plan_chain(shapes, steps, policy); },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "chains",
        [](const std::vector<std::optional<Shape>>& operands,
           const std::vector<compiler::Edge>& steps,
           const std::vector<ChainSample>& samples,
           std::size_t max_variants,
           const RewritePolicy& policy) {
            return plan_chains(operands, steps, samples, max_variants, policy);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("projections", &plan_projection, py::call_guard<py::gil_scoped_release>());
    m.def("cse", &reuse);
    m.def("batch_norm", &fold);
    m.def("sdpa", [](const RewritePolicy& policy) { return admit(Rule::Attention, policy); });
    m.def(
        "select_edits",
        [](const std::vector<std::tuple<std::size_t, std::size_t, double>>& spans) {
            std::vector<Site> sites;
            sites.reserve(spans.size());
            for (const auto& [begin, end, gain] : spans)
                sites.push_back({begin, end, gain});
            return select_edits(sites);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
