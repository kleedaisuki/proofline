#include "proofline/transformation/blueprint.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_blueprint(py::module_& module) {
    using namespace proofline::transformation;
    using Role = BlueprintRole;
    using Kind = BlueprintKind;
    using Id = fusion::Id;
    using Extent = std::uint64_t;
    py::enum_<Role>(module, "Role")
        .value("POINTWISE", Role::Pointwise)
        .value("NORM", Role::Norm)
        .value("GEMM", Role::Gemm)
        .value("ATTENTION", Role::Attention)
        .value("BARRIER", Role::Barrier)
        .value("FFT", Role::FFT)
        .value("DOWNSAMPLE", Role::Downsample)
        .value("UPSAMPLE", Role::Upsample)
        .value("STENCIL", Role::Stencil);
    py::class_<ProjectionKey>(module, "Projection")
        .def_static(
            "linear",
            [](Id view, Extent batch, Extent m, Extent k) {
                return ProjectionKey{view, {}, batch, LinearProjection{m, k}};
            }
        )
        .def_static("pointwise", [](Id view, Extent batch, Extent h, Extent w, Extent channels) {
            return ProjectionKey{view, {}, batch, PointProjection{h, w, channels}};
        });
    py::class_<BlueprintFacts>(module, "Facts")
        .def(
            py::init<
                Id,
                Role,
                bool,
                bool,
                bool,
                bool,
                bool,
                std::int64_t,
                double,
                std::optional<ProjectionKey>,
                fusion::Group
            >(),
            py::arg("id"),
            py::arg("role"),
            py::arg("pure_internal"),
            py::arg("invariant_source"),
            py::arg("trainable"),
            py::arg("layout_copy"),
            py::arg("point_projection"),
            py::arg("radius"),
            py::arg("output_bytes"),
            py::arg("projection"),
            py::arg("expansions")
        );
    py::class_<PartitionLimits>(module, "Limits")
        .def(
            py::init<double, double, std::int64_t, double, std::optional<std::int64_t>>(),
            py::arg("small_tensor_bytes"),
            py::arg("shared_kib"),
            py::arg("registers"),
            py::arg("overhead_pct"),
            py::arg("halo")
        );
    py::class_<BlueprintGroup>(module, "Group")
        .def_property_readonly(
            "kind",
            [](const BlueprintGroup& group) {
                switch (group.kind) {
                case Kind::Fused:
                    return "triton_fused";
                case Kind::Spatial:
                    return "triton_sram_2d_tile";
                case Kind::Barrier:
                    return "triton_global_barrier";
                case Kind::FFT:
                    return "triton_global_fft";
                case Kind::Cublas:
                    return "cublas";
                case Kind::Attention:
                    return "flash_attention";
                }
                throw std::logic_error("Unknown fusion kind");
            }
        )
        .def_readonly("members", &BlueprintGroup::members)
        .def_readonly("manual_attention", &BlueprintGroup::manual_attention)
        .def_readonly("expansions", &BlueprintGroup::expansions);
    py::class_<Blueprint>(module, "Blueprint")
        .def(
            py::init<semantics::Region, std::vector<BlueprintFacts>, bool, bool>(),
            py::arg("region"),
            py::arg("facts"),
            py::arg("evaluation"),
            py::arg("backward"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def_property_readonly(
            "active",
            [](const Blueprint& blueprint) {
                const auto active = blueprint.active();
                return fusion::Group(active.begin(), active.end());
            }
        )
        .def(
            "partition",
            [](const Blueprint& blueprint,
               const std::vector<fusion::Group>& patterns,
               const kernels::SpatialModel& spatial,
               const PartitionLimits& limits) {
                return blueprint.partition(patterns, spatial, limits);
            },
            py::arg("patterns"),
            py::arg("spatial"),
            py::arg("limits"),
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
