#include "proofline/transformation/alternatives.hpp"
#include "projection_views.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation;

StageFacts
lower_stage(py::handle op, const AlternativePolicy& policy, ProjectionViews& views) {
    StageFacts result{
        {op.attr("W_fwd").cast<double>(),
         std::max(op.attr("Q_fwd").cast<double>(), op.attr("Q_hk_fwd").cast<double>()),
         op.attr("tau_fwd").cast<double>()},
        {},
        op.attr("act_save_bytes").cast<double>(),
        op.attr("remat_flops").cast<double>(),
        op.attr("requires_grad_in").cast<bool>() || op.attr("requires_grad_param").cast<bool>()
    };
    const py::dict attrs = op.attr("attrs").cast<py::dict>();
    const std::string kind = op.attr("kind").cast<std::string>();
    const auto flag = [&](const char* name) {
        return attrs.contains(name) && py::bool_(attrs[name]);
    };
    const auto dim = [&](const char* name) -> compiler::Dimension {
        return attrs.contains(name) ? py::int_(attrs[name]).cast<compiler::Dimension>() : 1;
    };
    const auto bytes = [&](const char* name) -> std::optional<double> {
        if (!attrs.contains(name) || attrs[name].is_none())
            return {};
        return attrs[name].cast<double>();
    };
    if (kind == "gemm" && (policy.matrix_chain || policy.shared_input)) {
        std::optional<semantics::Id> root;
        if (flag("is_linear")
            && attrs.contains("input_root_id")
            && !attrs["input_root_id"].is_none())
            root = py::int_(attrs["input_root_id"]).cast<semantics::Id>();
        const bool complete = attrs.contains("m") && attrs.contains("k") && attrs.contains("n");
        result.operation = MatrixStage{
            dim("batch"),
            dim("m"),
            dim("k"),
            dim("n"),
            root,
            complete && !flag("has_bias"),
            flag("has_fused_nonlinearity"),
            flag("has_fused_ext_merge"),
            bytes("act_in_bytes"),
            bytes("param_bytes"),
            bytes("out_bytes"),
            root ? views.identify(attrs) : 0
        };
    } else if (kind == "conv" && (policy.winograd || policy.fft)) {
        for (const char* key :
             {"batch", "c_in", "c_out", "h_out", "w_out", "kh", "kw", "stride_h", "stride_w"}) {
            if (!attrs.contains(key))
                return result;
        }
        result.operation = ConvolutionStage{
            dim("batch"),
            dim("c_in"),
            dim("c_out"),
            dim("h_out"),
            dim("w_out"),
            dim("kh"),
            dim("kw"),
            dim("stride_h") == 1 && dim("stride_w") == 1
        };
    }
    return result;
}

std::vector<AlternativeGroup>
enumerate(
    const semantics::Region& region,
    py::sequence nodes,
    double bytes,
    double sram,
    bool training,
    py::handle rules
) {
    const py::frozenset enabled = rules.attr("enabled").cast<py::frozenset>();
    const AlternativePolicy policy{
        enabled.contains("matrix_chain"),
        enabled.contains("shared_input"),
        enabled.contains("winograd"),
        enabled.contains("fft"),
        enabled.contains("rematerialization"),
        rules.attr("write_cost").cast<double>(),
        rules.attr("candidate_min_gain").cast<double>(),
        rules.attr("projection_min_count").cast<std::size_t>(),
        rules.attr("winograd_channel_tile").cast<compiler::Dimension>(),
        rules.attr("fft_min_kernel").cast<compiler::Dimension>(),
        rules.attr("fft_butterfly_cost").cast<double>(),
        rules.attr("complex_multiply_cost").cast<double>()
    };
    const py::object formula = rules.attr("contraction");
    const expression::Expression& contraction = formula.cast<const expression::Expression&>();
    std::vector<StageFacts> facts;
    facts.reserve(nodes.size());
    ProjectionViews views;
    for (const py::handle op : nodes)
        facts.push_back(lower_stage(op, policy, views));
    py::gil_scoped_release release;
    return enumerate_alternatives(region, facts, bytes, sram, training, policy, contraction);
}
} // namespace

void
bind_alternatives(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<StageCost>(m, "StageCost")
        .def_readonly("work", &StageCost::work)
        .def_readonly("traffic", &StageCost::traffic)
        .def_readonly("steps", &StageCost::steps);
    py::class_<Association>(m, "Association")
        .def_readonly("dimensions", &Association::dimensions)
        .def_readonly("original_score", &Association::original_score)
        .def_readonly("optimal_score", &Association::optimal_score)
        .def_readonly("improvement", &Association::improvement);
    py::class_<PackedColumns>(m, "PackedColumns")
        .def_readonly("root", &PackedColumns::root)
        .def_readonly("width", &PackedColumns::width)
        .def_readonly("packed", &PackedColumns::packed);
    py::class_<ConvolutionMethods>(m, "ConvolutionMethods")
        .def_readonly("kh", &ConvolutionMethods::kh)
        .def_readonly("kw", &ConvolutionMethods::kw)
        .def_readonly("winograd_work", &ConvolutionMethods::winograd_work)
        .def_readonly("fft_work", &ConvolutionMethods::fft_work)
        .def_readonly("tile_bytes", &ConvolutionMethods::tile_bytes);
    py::class_<Recompute>(m, "Recompute").def_readonly("work", &Recompute::work);
    py::class_<AlternativeGroup>(m, "AlternativeGroup")
        .def_readonly("members", &AlternativeGroup::members)
        .def_readonly("baseline", &AlternativeGroup::baseline)
        .def_readonly("choice", &AlternativeGroup::choice);
    m.def("enumerate_alternatives", &enumerate);
}
} // namespace proofline::bindings
