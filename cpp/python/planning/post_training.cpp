#include "proofline/planning/post_training.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_post_training(py::module_& m) {
    using namespace planning::post_training;
    using py::arg;

    py::class_<Policy>(m, "Policy")
        .def(
            py::init<double, double, double, double, double, double, double, double>(),
            arg("quantized_threshold"),
            arg("fallback_fraction"),
            arg("remat_fraction"),
            arg("remat_streams"),
            arg("scratch_streams"),
            arg("saved_streams"),
            arg("full_update_ratio"),
            arg("rollout_threshold_pct")
        );
    py::class_<Adapter>(m, "Adapter")
        .def(
            py::init<Count, Count, Count, double, double, bool>(),
            arg("rank"),
            arg("target_modules"),
            arg("accumulation"),
            arg("base_bytes"),
            arg("activation_bytes"),
            arg("checkpointing")
        );
    py::class_<Device>(m, "Device")
        .def(
            py::init<double, double, double, double>(),
            arg("matrix_rate"),
            arg("bandwidth"),
            arg("launch_seconds"),
            arg("usable_bytes")
        );
    py::class_<Module>(m, "Module")
        .def(
            py::init<double, double, double, double, double, double>(),
            arg("parameters"),
            arg("linear_widths"),
            arg("forward_work"),
            arg("forward_traffic"),
            arg("saved"),
            arg("stages")
        );
    py::class_<AdapterEstimate>(m, "AdapterEstimate")
        .def_readonly("quantized", &AdapterEstimate::quantized)
        .def_readonly("fits", &AdapterEstimate::fits)
        .def_readonly("parameters", &AdapterEstimate::parameters)
        .def_readonly("trainable", &AdapterEstimate::trainable)
        .def_readonly("frozen_bytes", &AdapterEstimate::frozen_bytes)
        .def_readonly("adapter_bytes", &AdapterEstimate::adapter_bytes)
        .def_readonly("activation_bytes", &AdapterEstimate::activation_bytes)
        .def_readonly("total_bytes", &AdapterEstimate::total_bytes)
        .def_readonly("full_bytes", &AdapterEstimate::full_bytes)
        .def_readonly("step_seconds", &AdapterEstimate::step_seconds)
        .def_readonly("binding", &AdapterEstimate::binding);
    py::class_<Group>(m, "Group")
        .def(
            py::init<Count, Count, bool, Adapter>(),
            arg("prompts"),
            arg("size"),
            arg("resident_reference"),
            arg("update")
        );
    py::class_<GroupEstimate>(m, "GroupEstimate")
        .def_readonly("sequences", &GroupEstimate::sequences)
        .def_readonly("rollout_ms", &GroupEstimate::rollout_ms)
        .def_readonly("reference_ms", &GroupEstimate::reference_ms)
        .def_readonly("policy_ms", &GroupEstimate::policy_ms)
        .def_readonly("peak_gib", &GroupEstimate::peak_gib)
        .def_readonly("rollout_share", &GroupEstimate::rollout_share)
        .def_readonly("rollout_limited", &GroupEstimate::rollout_limited)
        .def_readonly("fits", &GroupEstimate::fits);
    py::class_<Diffusion>(m, "Diffusion")
        .def(
            py::init<double, double, double, double, double>(),
            arg("stage_us"),
            arg("floor_us"),
            arg("decoder_us"),
            arg("work_gflop"),
            arg("traffic_mb")
        );
    py::class_<GenerationEstimate>(m, "GenerationEstimate")
        .def_readonly("multiplier", &GenerationEstimate::multiplier)
        .def_readonly("step_ms", &GenerationEstimate::step_ms)
        .def_readonly("denoise_ms", &GenerationEstimate::denoise_ms)
        .def_readonly("floor_ms", &GenerationEstimate::floor_ms)
        .def_readonly("decoder_ms", &GenerationEstimate::decoder_ms)
        .def_readonly("work_tflop", &GenerationEstimate::work_tflop)
        .def_readonly("traffic_gb", &GenerationEstimate::traffic_gb);
    m.def(
        "lora",
        &lora,
        arg("base"),
        arg("policy"),
        arg("adapter"),
        arg("device"),
        arg("batch"),
        arg("sequence"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "grpo",
        &grpo,
        arg("rollout"),
        arg("ref_machine"),
        arg("ref_precision"),
        arg("device"),
        arg("policy"),
        arg("group"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("diffusion", &diffusion, arg("model"), arg("steps"), arg("guidance"));
}
} // namespace proofline::bindings
