#include "proofline/evidence/attribution.hpp"
#include "events.hpp"

namespace proofline::bindings {
namespace py = pybind11;

void
bind_attribution(py::module_& module) {
    using namespace proofline::evidence;
    py::class_<KernelActivity>(module, "KernelActivity")
        .def_readonly("label", &KernelActivity::label)
        .def_readonly("calls_per_step", &KernelActivity::calls_per_step)
        .def_readonly("duration_us_per_step", &KernelActivity::duration_us_per_step)
        .def_readonly("share_pct", &KernelActivity::share_pct)
        .def_readonly("concurrency", &KernelActivity::concurrency);

    py::class_<CopyActivity>(module, "CopyActivity")
        .def_readonly("sample_indices", &CopyActivity::sample_indices)
        .def_readonly("clipped", &CopyActivity::clipped)
        .def_readonly("busy_us", &CopyActivity::busy_us)
        .def_readonly("overlap_us", &CopyActivity::overlap_us)
        .def_readonly("exclusive_us", &CopyActivity::exclusive_us);

    py::class_<TraceAttribution>(module, "TraceAttribution")
        .def_readonly("steps", &TraceAttribution::steps)
        .def_readonly("wall_us", &TraceAttribution::wall_us)
        .def_readonly("busy_us", &TraceAttribution::busy_us)
        .def_readonly("idle_us", &TraceAttribution::idle_us)
        .def_readonly("host_bubble_us", &TraceAttribution::host_bubble_us)
        .def_readonly("copies", &TraceAttribution::copies)
        .def_readonly("kernels", &TraceAttribution::kernels)
        .def_readonly("model_gap", &TraceAttribution::model_gap);

    module.def(
        "attribute_trace",
        [](const py::sequence& rows,
           Intervals windows,
           std::optional<std::size_t> steps,
           std::size_t limit,
           std::optional<std::pair<double, double>> floors) {
            const std::vector<Event> samples = read_samples(rows);
            std::optional<ModelFloors> model;
            if (floors)
                model = ModelFloors{floors->first, floors->second};
            py::gil_scoped_release release;
            return attribute_trace({samples, std::move(windows), steps, limit, model});
        },
        py::arg("samples"),
        py::arg("windows"),
        py::arg("steps"),
        py::arg("limit"),
        py::arg("floors")
    );

    py::class_<LiveAttribution>(module, "LiveAttribution")
        .def_readonly("dispatch_us", &LiveAttribution::dispatch_us)
        .def_readonly("model_gap", &LiveAttribution::model_gap);
    module.def(
        "attribute_live",
        [](double eager_us,
           std::optional<double> replay_us,
           double staged_us,
           double canonical_us) {
            return attribute_live({eager_us, replay_us, {staged_us, canonical_us}});
        },
        py::arg("eager_us"),
        py::arg("replay_us"),
        py::arg("staged_us"),
        py::arg("canonical_us")
    );

    py::class_<FusionGap>(module, "FusionGap")
        .def_readonly("extra_launches", &FusionGap::extra_launches)
        .def_readonly("launch_us", &FusionGap::launch_us)
        .def_readonly("spill_us", &FusionGap::spill_us)
        .def_property_readonly("total_us", &FusionGap::total_us);

    module.def(
        "estimate_fusion_gap",
        [](std::size_t launches,
           std::size_t canonical_nodes,
           double intermediate_mb,
           double canonical_traffic_mb,
           double launch_seconds,
           double bytes_per_second) {
            return estimate_fusion_gap(
                {launches,
                 canonical_nodes,
                 intermediate_mb,
                 canonical_traffic_mb,
                 launch_seconds,
                 bytes_per_second}
            );
        },
        py::arg("launches"),
        py::arg("canonical_nodes"),
        py::arg("intermediate_mb"),
        py::arg("canonical_traffic_mb"),
        py::arg("launch_seconds"),
        py::arg("bytes_per_second")
    );
}
} // namespace proofline::bindings
