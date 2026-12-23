#include <proofline/planning/launch_plan.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_launch_plan(py::module_& m) {
    using namespace planning::deployment;
    py::class_<OffloadPolicy>(m, "OffloadPolicy")
        .def(
            py::init<double, double, double, Count>(),
            py::arg("link_element_bytes"),
            py::arg("table_sync_rows"),
            py::arg("ssm_state_bytes"),
            py::arg("compressed_kv_stride")
        );
    py::class_<ExpertTiers>(m, "ExpertTiers")
        .def(py::init<routing::Footprint, routing::Cache, routing::Tiers>())
        .def_property_readonly("layers", [](const ExpertTiers& t) { return t.model.layers; })
        .def_property_readonly("experts", [](const ExpertTiers& t) { return t.model.experts; })
        .def_property_readonly("top_k", [](const ExpertTiers& t) { return t.model.top_k; })
        .def_property_readonly(
            "verified",
            [](const ExpertTiers& t) { return t.cache.generated ? t.model.verify_tokens : 0; }
        )
        .def_property_readonly(
            "expert_pool",
            [](const ExpertTiers& t) { return t.model.expert_pool; }
        )
        .def_property_readonly(
            "host_table",
            [](const ExpertTiers& t) { return t.model.host_table; }
        )
        .def(
            "place",
            [](const ExpertTiers& t) { return routing::place(t.model, t.cache, t.tiers); },
            py::call_guard<py::gil_scoped_release>()
        );
    m.def(
        "expert_tiers",
        &expert_tiers,
        py::arg("shape"),
        py::arg("precision"),
        py::arg("tiers"),
        py::arg("policy"),
        py::arg("prompt"),
        py::arg("generated"),
        py::arg("batch") = 1,
        py::arg("spec_tokens") = 0,
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "stored_tiers",
        [](py::handle header,
           const routing::Tiers& tiers,
           const OffloadPolicy& policy,
           Count prompt,
           Count generated,
           Count batch,
           Count spec_tokens) {
            const ExpertStorage storage{
                header.attr("layers").cast<Count>(),
                header.attr("experts").cast<Count>(),
                header.attr("top_k").cast<Count>(),
                header.attr("width").cast<double>(),
                header.attr("backbone").cast<double>(),
                header.attr("pool").cast<double>(),
                header.attr("host_table").cast<double>(),
                header.attr("speculative").cast<double>(),
                header.attr("state_elements").cast<double>(),
                header.attr("global_layers").cast<Count>(),
                header.attr("sliding_layers").cast<Count>(),
                header.attr("window").cast<Count>(),
                header.attr("budget").cast<Count>(),
                header.attr("kv_bytes").cast<double>(),
            };
            return stored_tiers(storage, tiers, policy, prompt, generated, batch, spec_tokens);
        }
    );
    py::class_<LaunchPolicy>(m, "LaunchPolicy")
        .def(
            py::init<Count, Count, double, double>(),
            py::arg("max_fallback_seqs"),
            py::arg("max_parallel"),
            py::arg("minimum_weights_bytes"),
            py::arg("usable_bytes")
        );
    py::class_<LaunchTarget>(m, "LaunchTarget")
        .def(
            py::init<Count, Count, Count, Count, bool, Count, Count, Count, Count>(),
            py::arg("devices"),
            py::arg("layers"),
            py::arg("prompt"),
            py::arg("generated"),
            py::arg("moe"),
            py::arg("tp") = 0,
            py::arg("pp") = 0,
            py::arg("dp") = 0,
            py::arg("ep") = 0
        );
    py::class_<OffloadAssessment>(m, "OffloadAssessment")
        .def_property_readonly("supports_pinning", &OffloadAssessment::supports_pinning)
        .def(py::init<bool, Count>(), py::arg("fits"), py::arg("host_layers"));
    py::class_<LaunchSizing>(m, "LaunchSizing")
        .def(
            py::init<
                Count,
                Count,
                Count,
                Count,
                bool,
                bool,
                double,
                std::optional<OffloadAssessment>
            >(),
            py::arg("degree"),
            py::arg("replicas"),
            py::arg("max_batch"),
            py::arg("batch"),
            py::arg("fits_vram"),
            py::arg("evaluate_expert_offload"),
            py::arg("weights_bytes"),
            py::arg("prior") = py::none()
        )
        .def_readonly("evaluate_expert_offload", &LaunchSizing::evaluate_expert_offload);
    m.def("launch_sizing", &launch_sizing);
    py::class_<LaunchPlan>(m, "LaunchPlan")
        .def_readonly("tp", &LaunchPlan::tp)
        .def_readonly("pp", &LaunchPlan::pp)
        .def_readonly("dp", &LaunchPlan::dp)
        .def_readonly("ep", &LaunchPlan::ep)
        .def_readonly("context", &LaunchPlan::context)
        .def_readonly("batch", &LaunchPlan::batch)
        .def_readonly("parallel", &LaunchPlan::parallel)
        .def_readonly("gpu_layers", &LaunchPlan::gpu_layers)
        .def_readonly("expert_parallel", &LaunchPlan::expert_parallel)
        .def_readonly("fits", &LaunchPlan::fits)
        .def_readonly("pinned", &LaunchPlan::pinned)
        .def_readonly("offload", &LaunchPlan::offload);
    m.def(
        "plan_launch",
        &plan_launch,
        py::arg("target"),
        py::arg("policy"),
        py::arg("sizing"),
        py::arg("tiers") = py::none(),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
