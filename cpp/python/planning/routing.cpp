#include "proofline/routing.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_routing(py::module_& m) {
    using namespace proofline::routing;
    py::class_<Layer>(m, "Layer")
        .def(
            py::init<Count, Count, Count, Count, Count, Count, double, double, double, double>(),
            py::arg("tokens"),
            py::arg("experts"),
            py::arg("top_k"),
            py::arg("shared"),
            py::arg("ranks"),
            py::arg("tile"),
            py::arg("width"),
            py::arg("expert_params"),
            py::arg("activation_flops"),
            py::arg("gate_flops")
        );
    py::class_<Rates>(m, "Rates")
        .def(
            py::init<double, double, double, double, double, double>(),
            py::arg("tensor_flops"),
            py::arg("scalar_flops"),
            py::arg("bandwidth"),
            py::arg("step_seconds"),
            py::arg("weight_bytes"),
            py::arg("activation_bytes")
        );
    py::class_<Distribution>(m, "Distribution")
        .def_readonly("loads", &Distribution::loads)
        .def_readonly("active", &Distribution::active)
        .def_readonly("max_load", &Distribution::max_load)
        .def_readonly("min_active_load", &Distribution::min_active_load)
        .def_readonly("max_rank_load", &Distribution::max_rank_load)
        .def_readonly("work", &Distribution::work)
        .def_readonly("padded_work", &Distribution::padded_work)
        .def_readonly("weight_bytes", &Distribution::weight_bytes)
        .def_readonly("total_bytes", &Distribution::total_bytes)
        .def_readonly("seconds", &Distribution::seconds);
    py::class_<Envelope>(m, "Envelope")
        .def_readonly("collapsed", &Envelope::collapsed)
        .def_readonly("uniform", &Envelope::uniform)
        .def_readonly("concentrated", &Envelope::concentrated)
        .def_readonly("interpolated", &Envelope::interpolated)
        .def_readonly("rank_optimistic_seconds", &Envelope::rank_optimistic_seconds)
        .def_readonly("expected_active", &Envelope::expected_active);
    py::class_<Footprint>(m, "Footprint")
        .def(
            py::init<
                Count,
                Count,
                Count,
                Count,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
            py::arg("layers"),
            py::arg("experts"),
            py::arg("top_k"),
            py::arg("verify_tokens"),
            py::arg("backbone"),
            py::arg("expert_pool"),
            py::arg("host_table"),
            py::arg("speculative"),
            py::arg("state"),
            py::arg("link_bytes_per_layer"),
            py::arg("link_table_bytes")
        );
    py::class_<Cache>(m, "Cache")
        .def(
            py::init<Count, Count, Count, Count, Count, Count, Count, double>(),
            py::arg("global_layers"),
            py::arg("sliding_layers"),
            py::arg("window"),
            py::arg("budget"),
            py::arg("compression_stride"),
            py::arg("prompt"),
            py::arg("generated"),
            py::arg("bytes_per_position")
        );
    py::class_<Tiers>(m, "Tiers")
        .def(
            py::init<bool, double, double, double, double, double>(),
            py::arg("unified"),
            py::arg("device_bytes"),
            py::arg("host_bytes"),
            py::arg("device_bandwidth"),
            py::arg("host_bandwidth"),
            py::arg("link_bandwidth")
        );
    py::class_<Placement>(m, "Placement")
        .def_readonly("active_fraction", &Placement::active_fraction)
        .def_readonly("pinned_bytes", &Placement::pinned_bytes)
        .def_readonly("resident_fraction", &Placement::resident_fraction)
        .def_readonly("resident_layers", &Placement::resident_layers)
        .def_readonly("host_bytes", &Placement::host_bytes)
        .def_readonly("fits", &Placement::fits)
        .def_readonly("hybrid_seconds", &Placement::hybrid_seconds)
        .def_readonly("stream_seconds", &Placement::stream_seconds)
        .def_readonly("swap_seconds", &Placement::swap_seconds);
    m.def(
        "evaluate",
        &evaluate,
        py::arg("layer"),
        py::arg("rates"),
        py::arg("skew"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "evaluate_loads",
        &evaluate_loads,
        py::arg("layer"),
        py::arg("rates"),
        py::arg("loads"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "place",
        &place,
        py::arg("model"),
        py::arg("cache"),
        py::arg("tiers"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
