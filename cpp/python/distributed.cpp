#include "proofline/distributed.hpp"
#include <array>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;
using namespace distributed;

void
bind_distributed(py::module_& m) {
    py::enum_<Operation>(m, "Operation")
        .value("REDUCE", Operation::reduce)
        .value("PARTITION", Operation::partition)
        .value("EXCHANGE", Operation::exchange)
        .value("SEND", Operation::send);
    py::class_<Fabric>(m, "Fabric")
        .def(
            py::init<Count, double, double, double, double, double, bool, bool, bool>(),
            py::arg("per_node"),
            py::arg("local_gbs"),
            py::arg("uplink_gbs"),
            py::arg("local_us"),
            py::arg("uplink_us"),
            py::arg("barrier_us"),
            py::arg("switched"),
            py::arg("symmetric_memory"),
            py::arg("multicast")
        );
    m.def(
        "collective",
        [](Operation op,
           double message,
           Count ranks,
           const Fabric& fabric,
           bool symmetric,
           double skew) {
            const Transfer result = collective(op, message, ranks, fabric, symmetric, skew);
            return std::tuple(result.latency_us, result.bandwidth_us, result.bytes);
        },
        py::arg("op"),
        py::arg("message"),
        py::arg("ranks"),
        py::arg("fabric"),
        py::arg("symmetric"),
        py::arg("skew")
    );
    m.def("divisors", &divisors, py::arg("n"), py::call_guard<py::gil_scoped_release>());
    m.def(
        "layouts",
        [](Count world, Count batch, Count blocks, Count hq, Count hkv, Count experts, bool cp) {
            std::vector<std::array<Count, 6>> out;
            for (const auto& item : layouts(world, batch, blocks, hq, hkv, experts, cp))
                out.push_back({item.dp, item.tp, item.pp, item.cp, item.ep, item.microbatches});
            return out;
        },
        py::arg("world"),
        py::arg("batch"),
        py::arg("blocks"),
        py::arg("query_heads"),
        py::arg("kv_heads"),
        py::arg("experts"),
        py::arg("context_parallel"),
        py::call_guard<py::gil_scoped_release>()
    );
    using py::arg;
    py::class_<Module>(m, "Module")
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
            arg("work"),
            arg("traffic"),
            arg("activations"),
            arg("weights"),
            arg("gradients"),
            arg("buffers"),
            arg("gather_unit"),
            arg("optimizer_bytes"),
            arg("optimizer_traffic"),
            arg("optimizer_work")
        );
    py::class_<Placement>(m, "Placement")
        .def(
            py::init<Count, Count, Count, Count, Count, Count, Count, Count, double, bool>(),
            arg("dp"),
            arg("tp"),
            arg("pp"),
            arg("cp"),
            arg("microbatches"),
            arg("weight_shards"),
            arg("gradient_shards"),
            arg("optimizer_shards"),
            arg("shardable_fraction"),
            arg("training")
        );
    py::class_<Partition>(m, "Partition")
        .def_readonly("static_bytes", &Partition::static_bytes)
        .def_readonly("activation_bytes", &Partition::activation_bytes)
        .def_readonly("traffic", &Partition::traffic)
        .def_readonly("model_work", &Partition::model_work)
        .def_readonly("optimizer_work", &Partition::optimizer_work);
    py::class_<Step>(m, "Step")
        .def_readonly("compute_us", &Step::compute_us)
        .def_readonly("hbm_us", &Step::hbm_us)
        .def_readonly("busy_us", &Step::busy_us)
        .def_readonly("bubble_fraction", &Step::bubble_fraction)
        .def_readonly("elapsed_us", &Step::elapsed_us)
        .def_readonly("solo_us", &Step::solo_us);
    m.def("partition", &partition, arg("module"), arg("plan"));
    m.def(
        "price",
        &price,
        arg("rank"),
        arg("plan"),
        arg("matrix_rate"),
        arg("alu_rate"),
        arg("available_share"),
        arg("bandwidth"),
        arg("communication_bytes"),
        arg("hidden_us"),
        arg("exposed_us")
    );
    py::class_<Wave>(m, "Wave").def(
        py::init<double, double, double, double, double, double, Count, Count, Count>(),
        py::arg("work"),
        py::arg("work_per_row"),
        py::arg("element_work"),
        py::arg("element_per_row"),
        py::arg("bytes"),
        py::arg("bytes_per_kv_row"),
        py::arg("kv_shards"),
        py::arg("row_budget"),
        py::arg("index_stride")
    );
    py::class_<Capacity>(m, "Capacity")
        .def(
            py::init<double, double, double, double, double, Count, Count>(),
            py::arg("matrix_per_us"),
            py::arg("elements_per_us"),
            py::arg("bytes_per_us"),
            py::arg("serial_us"),
            py::arg("available_fraction"),
            py::arg("microbatches"),
            py::arg("stages")
        );
    py::class_<Communication>(m, "Communication")
        .def(
            py::init<Axes, Axes, std::vector<std::pair<double, double>>, double>(),
            py::arg("exposed"),
            py::arg("hidden"),
            py::arg("tp_windows"),
            py::arg("bytes")
        );
    py::class_<Trajectory>(m, "Trajectory")
        .def_readonly("elapsed_us", &Trajectory::elapsed_us)
        .def_readonly("exposed_us", &Trajectory::exposed_us)
        .def_readonly("tensor_us", &Trajectory::tensor_us)
        .def_readonly("expert_us", &Trajectory::expert_us)
        .def_readonly("bottleneck", &Trajectory::bottleneck);
    m.def(
        "trajectory",
        &trajectory,
        py::arg("wave"),
        py::arg("capacity"),
        py::arg("comm"),
        py::arg("first_context"),
        py::arg("count"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
