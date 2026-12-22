#include "proofline/performance/stage_traffic.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_stage_traffic(py::module_& m) {
    using namespace proofline::performance;

    py::class_<StageTraffic>(m, "StageTraffic")
        .def_readonly("reads", &StageTraffic::reads)
        .def_readonly("traffic", &StageTraffic::traffic)
        .def_readonly("cache_hits", &StageTraffic::cache_hits)
        .def_readonly("external_inputs", &StageTraffic::external_inputs)
        .def_readonly("reuse", &StageTraffic::reuse)
        .def_readonly("unique_parameters", &StageTraffic::unique_parameters)
        .def_readonly("peak_activations", &StageTraffic::peak_activations)
        .def_readonly("max_reuse", &StageTraffic::max_reuse);

    using Storage = std::tuple<
        StorageKey,
        ByteCount,
        std::optional<std::size_t>,
        bool,
        std::optional<ByteRange>,
        std::optional<std::size_t>
    >;
    using Observation = std::tuple<std::size_t, ByteCount, std::optional<Storage>>;
    m.def(
        "account_stages",
        [](const std::vector<Observation>& raw, const std::vector<StorageBytes>& returned) {
            std::vector<StageRead> reads;
            reads.reserve(raw.size());
            for (const auto& [stage, bytes, operand] : raw) {
                StageRead& event = reads.emplace_back(StageRead{stage, bytes, {}});
                if (operand)
                    event.operand = std::make_from_tuple<OperandRead>(*operand);
            }
            return account_stages(reads, returned);
        },
        py::arg("reads"),
        py::arg("returned"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
