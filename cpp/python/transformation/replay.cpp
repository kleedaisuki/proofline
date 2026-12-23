#include "proofline/transformation/replay.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
void bind_activations(py::module_&);

void
bind_replay(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<ReplaySource>(m, "Source")
        .def(
            py::init<
                std::string,
                std::string,
                std::string,
                std::string,
                bool,
                bool,
                double,
                double,
                double,
                double,
                double
            >(),
            py::arg("id"),
            py::arg("dx"),
            py::arg("dw"),
            py::arg("prep"),
            py::arg("cublas"),
            py::arg("native_attention"),
            py::arg("fused_bytes"),
            py::arg("unfused_bytes"),
            py::arg("fused_us"),
            py::arg("unfused_us"),
            py::arg("auxiliary_writes")
        )
        .def_readonly("id", &ReplaySource::id)
        .def_readonly("dx", &ReplaySource::dx)
        .def_readonly("dw", &ReplaySource::dw)
        .def_readonly("prep", &ReplaySource::prep)
        .def_readonly("cublas", &ReplaySource::cublas)
        .def_readonly("native_attention", &ReplaySource::native_attention)
        .def_readonly("fused_bytes", &ReplaySource::fused_bytes)
        .def_readonly("unfused_bytes", &ReplaySource::unfused_bytes)
        .def_readonly("fused_us", &ReplaySource::fused_us)
        .def_readonly("unfused_us", &ReplaySource::unfused_us)
        .def_readonly("auxiliary_writes", &ReplaySource::auxiliary_writes);
    py::class_<ReplayRates>(m, "Rates")
        .def(
            py::init<double, double, double, double, std::size_t>(),
            py::arg("bandwidth"),
            py::arg("tensor"),
            py::arg("alu"),
            py::arg("launch_seconds"),
            py::arg("register_limit")
        )
        .def_readonly("bandwidth", &ReplayRates::bandwidth)
        .def_readonly("tensor", &ReplayRates::tensor)
        .def_readonly("alu", &ReplayRates::alu)
        .def_readonly("launch_seconds", &ReplayRates::launch_seconds)
        .def_readonly("register_limit", &ReplayRates::register_limit);
    py::class_<ReplayRead>(m, "Read")
        .def_readonly("tensor", &ReplayRead::tensor)
        .def_readonly("bytes", &ReplayRead::bytes)
        .def_readonly("buffer", &ReplayRead::buffer);
    py::class_<ReplayStage>(m, "Stage")
        .def_readonly("output", &ReplayStage::output)
        .def_readonly("kernel_id", &ReplayStage::kernel_id)
        .def_readonly("source", &ReplayStage::source)
        .def_readonly("critical", &ReplayStage::critical)
        .def_readonly("cublas", &ReplayStage::cublas)
        .def_readonly("spill", &ReplayStage::spill)
        .def_readonly("registers", &ReplayStage::registers)
        .def_readonly("occupancy", &ReplayStage::occupancy)
        .def_readonly("members", &ReplayStage::members)
        .def_readonly("reads", &ReplayStage::reads)
        .def_readonly("recomputed", &ReplayStage::recomputed)
        .def_readonly("parameters", &ReplayStage::parameters)
        .def_readonly("tensor_work", &ReplayStage::tensor_work)
        .def_readonly("alu_work", &ReplayStage::alu_work)
        .def_readonly("traffic", &ReplayStage::traffic)
        .def_readonly("us", &ReplayStage::us)
        .def_readonly("output_bytes", &ReplayStage::output_bytes);
    py::class_<ReplayEdge>(m, "Edge")
        .def_readonly("source", &ReplayEdge::source)
        .def_readonly("consumer", &ReplayEdge::consumer)
        .def_readonly("tensor", &ReplayEdge::tensor)
        .def_readonly("shape", &ReplayEdge::shape)
        .def_readonly("bytes", &ReplayEdge::bytes);
    py::class_<ReplayConsumer>(m, "Consumer")
        .def_readonly("reads", &ReplayConsumer::reads)
        .def_readonly("read_bytes", &ReplayConsumer::read_bytes)
        .def_readonly("store_all_bytes", &ReplayConsumer::store_all_bytes)
        .def_readonly("work", &ReplayConsumer::work)
        .def_readonly("parameters", &ReplayConsumer::parameters)
        .def_readonly("buffer_bytes", &ReplayConsumer::buffer_bytes)
        .def_readonly("recomputed", &ReplayConsumer::recomputed)
        .def_readonly("buffers", &ReplayConsumer::buffers);
    py::class_<ReplayEntry>(m, "Entry")
        .def_readonly("consumers", &ReplayEntry::consumers)
        .def_readonly("work", &ReplayEntry::work)
        .def_readonly("write", &ReplayEntry::write);
    py::class_<ReplayPlan>(m, "Plan")
        .def_readonly("stages", &ReplayPlan::stages)
        .def_readonly("edges", &ReplayPlan::edges)
        .def_readonly("consumers", &ReplayPlan::consumers)
        .def_readonly("entries", &ReplayPlan::entries)
        .def_readonly("forward", &ReplayPlan::forward)
        .def_readonly("fused_bytes", &ReplayPlan::fused_bytes)
        .def_readonly("unfused_bytes", &ReplayPlan::unfused_bytes)
        .def_readonly("fused_us", &ReplayPlan::fused_us)
        .def_readonly("unfused_us", &ReplayPlan::unfused_us);
    m.def(
        "plan",
        [](const RetentionPlan& retention,
           const std::vector<ReplaySource>& forward,
           ReplayRates rates,
           double cached_traffic) {
            return plan_replay(retention, forward, rates, cached_traffic);
        },
        py::arg("retention"),
        py::arg("forward"),
        py::arg("rates"),
        py::arg("cached_traffic") = 0.,
        py::call_guard<py::gil_scoped_release>()
    );
    bind_activations(m);
}
} // namespace proofline::bindings
