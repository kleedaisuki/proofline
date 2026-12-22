#include "proofline/performance/silicon.hpp"
#include "operations.hpp"

#include <algorithm>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace performance;

using operation_adapter::describe;
using operation_adapter::Policy;

struct Demand {
    std::vector<microarch::Stage> stages;
};

Policy
read_policy(py::handle row) {
    const auto tokens = [row](const char* name) { return row.attr(name).cast<Tokens>(); };
    const auto number = [row](const char* name) { return row.attr(name).cast<double>(); };
    const py::object mixes = row.attr("mix");
    const auto mix = [&mixes](const char* name) { return mixes[name].cast<UnitMix>(); };
    return {
        {tokens("pointwise"),
         tokens("nonlinear"),
         tokens("barriers"),
         tokens("local_reductions"),
         tokens("pure_sfu"),
         tokens("mixed_sfu"),
         py::dict(row.attr("kind_mix")).cast<decltype(StagePolicy::kind_mix)>(),
         mix("softmax"),
         mix("attention"),
         mix("complex_sfu"),
         mix("mixed_sfu"),
         mix("norm"),
         number("local_output_fraction"),
         number("attention_softmax_cap"),
         number("attention_softmax_flops")},
        {tokens("fp16_fallback_arches"),
         tokens("fp8_formats"),
         tokens("fp4_formats"),
         number("usable_fraction"),
         number("unified_spill_gbs") * 1e9,
         number("training_work"),
         number("training_syncs"),
         number("training_param_copies"),
         number("training_spill_transfers"),
         number("tile_memory_floor"),
         number("tile_buffers"),
         number("tile_side_min"),
         number("tile_side_max"),
         number("split_depth"),
         number("split_occupancy")}
    };
}

py::tuple
project(
    const Policy& policy,
    const py::list& nodes,
    const py::object& node_type,
    bool already_fused,
    const operation_adapter::Fields& fields
) {
    std::vector<Operation> operations;
    operations.reserve(nodes.size());
    for (py::handle op : nodes)
        operations.push_back(describe(op, fields));
    FusedStages fused;
    {
        py::gil_scoped_release release;
        fused = model_stages(operations, policy.fusion, already_fused);
    }
    py::list out = already_fused ? py::list()
                                 : operation_adapter::materialize(fused, nodes, node_type, fields);
    return py::make_tuple(out, std::move(fused.stage_of), Demand{std::move(fused.demand)});
}

// Materialized Python sequences keep their operands alive during the native batch.
using Row = std::tuple<
    const graph::Plan*,
    const Demand*,
    double,
    double,
    double,
    const resources::ResourceProfile*,
    double,
    std::string
>;

SiliconRequest
request(const Row& row) {
    const auto& [graph, demand, inputs, parameters, outputs, profile, sfu_ratio, trace_format] =
        row;
    if (!graph || !demand || !profile)
        throw std::invalid_argument("missing hardware assessment input");
    return {
        *graph,
        demand->stages,
        {inputs, parameters, outputs},
        *profile,
        sfu_ratio,
        trace_format
    };
}
} // namespace

void
bind_silicon(py::module_& module) {
    py::class_<Demand>(module, "Demand");
    py::class_<SiliconResult>(module, "Result")
        .def_readonly("cost", &SiliconResult::cost)
        .def_readonly("effective_format", &SiliconResult::effective_format)
        .def_readonly("absolute_seconds", &SiliconResult::absolute_seconds)
        .def_readonly("on_chip_bytes", &SiliconResult::on_chip_bytes)
        .def_readonly("usable_bytes", &SiliconResult::usable_bytes)
        .def_readonly("spill_transfers", &SiliconResult::spill_transfers)
        .def_readonly("dominant_wall", &SiliconResult::dominant_wall)
        .def_readonly("floor_us", &SiliconResult::floor_us);
    py::class_<Policy>(module, "Policy")
        .def(py::init(&read_policy))
        .def(
            "classify",
            [fields = operation_adapter::Fields{}](const Policy& policy, py::handle op) {
                const auto [tc, alu, sfu] = classify(describe(op, fields), policy.fusion);
                return py::make_tuple(tc, alu, sfu);
            }
        )
        .def(
            "project",
            [fields = operation_adapter::Fields{}](
                const Policy& policy,
                const py::list& ops,
                const py::object& node_type,
                bool fused
            ) { return project(policy, ops, node_type, fused, fields); }
        )
        .def(
            "tile_side",
            [](const Policy& policy, double capacity, double width) {
                return policy.hardware.tile_side(capacity, width);
            }
        )
        .def(
            "effective_format",
            [](const Policy& policy,
               const resources::ResourceProfile& profile,
               const std::string& dtype) {
                return policy.hardware.effective_format(profile, dtype);
            }
        )
        .def(
            "evaluate",
            [](const Policy& policy,
               const Row& row,
               graph::Phase phase,
               const std::string& dtype,
               double cache_bytes) {
                return assess_hardware(request(row), policy.hardware, phase, dtype, cache_bytes);
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "compare",
            [](const Policy& policy,
               const std::vector<Row>& rows,
               graph::Phase phase,
               const std::string& dtype,
               double cache_bytes) {
                std::vector<SiliconRequest> batch;
                batch.reserve(rows.size());
                for (const Row& row : rows)
                    batch.push_back(request(row));
                return compare_hardware(batch, policy.hardware, phase, dtype, cache_bytes);
            },
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
