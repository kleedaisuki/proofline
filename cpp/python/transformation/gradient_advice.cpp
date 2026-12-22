#include "proofline/transformation/gradient_advice.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_gradient_advice(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<GradientStep>(m, "Step")
        .def(
            py::init<bool, double, double>(),
            py::arg("infeasible"),
            py::arg("activation_mb"),
            py::arg("fused_us")
        )
        .def_readonly("activation_mb", &GradientStep::activation_mb)
        .def_readonly("fused_us", &GradientStep::fused_us);
    py::class_<GradientAdvice>(m, "Advice")
        .def_readonly("infeasible", &GradientAdvice::infeasible)
        .def_readonly("joint_headroom_us", &GradientAdvice::joint_headroom_us)
        .def_readonly("saved_mb", &GradientAdvice::saved_mb)
        .def_readonly("dx_gflop", &GradientAdvice::dx_gflop)
        .def_readonly("dw_gflop", &GradientAdvice::dw_gflop)
        .def_readonly("dw_share", &GradientAdvice::dw_share)
        .def_readonly("recompute_us", &GradientAdvice::recompute_us)
        .def_readonly("step_delta_us", &GradientAdvice::step_delta_us)
        .def_readonly("hbm_us", &GradientAdvice::hbm_us)
        .def_readonly("compact_mb", &GradientAdvice::compact_mb)
        .def_readonly("avoided_mb", &GradientAdvice::avoided_mb)
        .def_readonly("checkpoint_saving_us", &GradientAdvice::checkpoint_saving_us)
        .def_readonly("overlap_saving_us", &GradientAdvice::overlap_saving_us)
        .def_readonly("attention_saving_us", &GradientAdvice::attention_saving_us)
        .def_readonly("spatial_saving_us", &GradientAdvice::spatial_saving_us)
        .def_readonly("compact_count", &GradientAdvice::compact_count)
        .def_readonly("infeasible_kernels", &GradientAdvice::infeasible_kernels)
        .def_readonly("spatial_kernels", &GradientAdvice::spatial_kernels);
    m.def(
        "advise",
        [](const GradientStep& store,
           const GradientStep& recompute,
           double unfused_us,
           double serial_us,
           double overlap_us,
           double extra_work,
           double flops,
           double bandwidth,
           std::size_t weight_count,
           std::size_t attention_count,
           const py::sequence& nodes,
           const py::sequence& kernels,
           const py::sequence& activations) {
            GradientStudy request{
                store,
                recompute,
                unfused_us,
                serial_us,
                overlap_us,
                extra_work,
                flops,
                bandwidth,
                weight_count,
                attention_count,
                {},
                {},
                {}
            };
            request.work.reserve(nodes.size());
            for (const py::handle node : nodes) {
                request.work.push_back(
                    {node.attr("id").cast<std::int64_t>(),
                     node.attr("W_bwd_dx").cast<double>(),
                     node.attr("W_bwd_dw").cast<double>()}
                );
            }
            request.kernels.reserve(kernels.size());
            for (const py::handle item : kernels) {
                const auto row = item.cast<py::dict>();
                const py::object get = row.attr("get");
                const py::object ids = get("op_ids");
                request.kernels.push_back(
                    {ids.is_none() ? std::vector<std::int64_t>{}
                                   : ids.cast<std::vector<std::int64_t>>(),
                     get("bwd_role").equal(py::str("remat")),
                     get("infeasible", false).cast<bool>(),
                     get("backend").equal(py::str("triton_spatial_dw_reduce")),
                     get("T_unfused_us", 0.).cast<double>(),
                     get("T_fused_us", 0.).cast<double>()}
                );
            }
            request.activations.reserve(activations.size());
            for (const py::handle item : activations) {
                const py::object get = item.attr("get");
                request.activations.push_back(
                    {get("decision").equal(py::str("lse_compact")),
                     get("bytes", 0.).cast<double>(),
                     get("hbm_saved_vs_store_all_bytes", 0.).cast<double>()}
                );
            }
            py::gil_scoped_release release;
            return advise_gradients(request);
        },
        py::kw_only(),
        py::arg("store"),
        py::arg("recompute"),
        py::arg("unfused_us"),
        py::arg("backward_serial_us"),
        py::arg("backward_overlap_us"),
        py::arg("recompute_gflop"),
        py::arg("fp32_flops_per_second"),
        py::arg("bandwidth_bytes_per_second"),
        py::arg("weight_kernels"),
        py::arg("collapsed_attention"),
        py::arg("nodes"),
        py::arg("kernels"),
        py::arg("activations")
    );
}
} // namespace proofline::bindings
