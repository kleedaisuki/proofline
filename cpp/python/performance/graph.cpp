#include "graph_adapter.hpp"

namespace proofline::bindings {
namespace py = pybind11;

void
bind_graph(py::module_& m) {
    using namespace proofline::graph;
    py::enum_<Phase>(m, "Phase")
        .value("FORWARD", Phase::Forward)
        .value("TRAIN_STORE", Phase::TrainStore)
        .value("TRAIN_REMAT", Phase::TrainRemat)
        .value("PERSISTENT_FORWARD", Phase::PersistentForward)
        .value("PERSISTENT_TRAIN", Phase::PersistentTrain);
    py::class_<Machine>(m, "Machine")
        .def(
            py::init<double, double, double, double>(),
            py::arg("throughput"),
            py::arg("bandwidth"),
            py::arg("step_seconds"),
            py::arg("dispatch_seconds")
        );
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("forward_work", &Estimate::forward_work)
        .def_readonly("backward_work", &Estimate::backward_work)
        .def_readonly("forward_steps", &Estimate::forward_steps)
        .def_readonly("backward_steps", &Estimate::backward_steps)
        .def_readonly("forward_floor", &Estimate::forward_floor)
        .def_readonly("forward_stages", &Estimate::forward_stages)
        .def_readonly("forward_eager", &Estimate::forward_eager)
        .def_readonly("work", &Estimate::work)
        .def_readonly("steps", &Estimate::steps)
        .def_readonly("compulsory", &Estimate::compulsory)
        .def_readonly("minimum_io", &Estimate::minimum_io)
        .def_readonly("stage_traffic", &Estimate::stage_traffic)
        .def_readonly("floor", &Estimate::floor)
        .def_readonly("stages", &Estimate::stages)
        .def_readonly("compute_seconds", &Estimate::compute_seconds)
        .def_readonly("memory_seconds", &Estimate::memory_seconds)
        .def_readonly("tiled_seconds", &Estimate::tiled_seconds)
        .def_readonly("serial_seconds", &Estimate::serial_seconds)
        .def_readonly("preferred_recomputations", &Estimate::preferred_recomputations);
    py::class_<Plan>(m, "Plan")
        .def(
            py::init([fields = graph_adapter::Fields{}](
                         py::sequence ops,
                         double inputs,
                         double parameters,
                         double outputs,
                         double weight_scale,
                         double activation_scale,
                         const std::vector<double>& parameter_reads
                     ) {
                std::vector<Node> nodes;
                nodes.reserve(ops.size());
                for (const py::handle op : ops) {
                    nodes.push_back(fields.lower(op));
                }
                py::gil_scoped_release release;
                return Plan(
                    nodes,
                    {inputs, parameters, outputs},
                    {weight_scale, activation_scale},
                    parameter_reads
                );
            }),
            py::arg("nodes"),
            py::arg("inputs"),
            py::arg("parameters"),
            py::arg("outputs"),
            py::arg("weight_scale") = 1.,
            py::arg("activation_scale") = 1.,
            py::arg("parameter_reads") = std::vector<double>{}
        )
        .def(
            "evaluate",
            &Plan::evaluate,
            py::arg("machine"),
            py::arg("phase"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "sweep",
            [](const Plan& plan, const std::vector<Machine>& machines, Phase phase) {
                return plan.sweep(machines, phase);
            },
            py::arg("machines"),
            py::arg("phase"),
            py::call_guard<py::gil_scoped_release>()
        );
    m.def(
        "gemm_io",
        &gemm_io,
        py::arg("m"),
        py::arg("n"),
        py::arg("k"),
        py::arg("batch"),
        py::arg("b_elem"),
        py::arg("compulsory_q"),
        py::arg("sm_sram_bytes")
    );
    m.def(
        "sdpa_io",
        &sdpa_io,
        py::arg("b_heads"),
        py::arg("n_q"),
        py::arg("n_kv"),
        py::arg("d"),
        py::arg("b_elem"),
        py::arg("compulsory_q"),
        py::arg("sm_sram_bytes"),
        py::arg("is_causal") = false
    );
}
} // namespace proofline::bindings
