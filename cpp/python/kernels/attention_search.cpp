#include "proofline/kernels/attention_search.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;

py::dict
allocation(const AttentionAllocation& a) {
    using namespace pybind11::literals;
    return py::dict(
        "index"_a = a.population,
        "num_warps"_a = a.warps,
        "num_stages"_a = a.stages,
        "est_regs_per_thread"_a = a.registers,
        "smem_bytes"_a = a.smem_bytes,
        "occupancy_pct"_a = a.occupancy_pct,
        "active_ctas_per_sm"_a = a.resident,
        "next_reg_cliff_down"_a = a.cliff,
        "occupancy_limiter"_a = a.limiter
    );
}

py::tuple
present(const AttentionPlan& plan) {
    py::list choices, rejected;
    for (const AttentionChoice& c : plan.choices) {
        py::dict row = allocation(c.allocation);
        row["paired"] = c.timing.paired;
        row["sfu_mma_overlap_modeled"] = c.timing.overlap;
        row["tensor"] = c.timing.tensor_seconds;
        row["scalar"] = c.timing.scalar_seconds;
        row["traffic"] = c.timing.traffic_bytes;
        row["workspace"] = c.timing.workspace_bytes;
        row["seconds"] = c.timing.seconds;
        row["binding"] = c.timing.binding;
        choices.append(row);
    }
    for (const AttentionRejection& r : plan.examples)
        rejected.append(
            py::make_tuple(static_cast<std::size_t>(r.limit), allocation(r.allocation))
        );
    return py::make_tuple(plan.attempted, plan.feasible, plan.rejected, rejected, choices);
}
} // namespace

void
bind_attention_search(py::module_& module) {
    using namespace proofline::kernels;
    using Axis = std::vector<AttentionCount>;
    module.def(
        "shapes",
        [](const std::vector<std::pair<AttentionCount, double>>& rows,
           const Axis& columns,
           const Axis& splits,
           double queries,
           double keys,
           double group_heads,
           double batch_kv_heads,
           double maximum_base_ctas,
           double oversize_floor,
           double oversize_multiple,
           bool decode) {
            AttentionGrid grid{
                {},
                columns,
                splits,
                queries,
                keys,
                group_heads,
                batch_kv_heads,
                maximum_base_ctas,
                oversize_floor,
                oversize_multiple,
                decode
            };
            for (const auto& [height, blocks] : rows)
                grid.rows.push_back({height, blocks});
            py::list shapes;
            for (const AttentionShape& s : attention_shapes(grid))
                shapes.append(py::make_tuple(s.rows, s.columns, s.split, s.packed));
            return shapes;
        }
    );
    py::class_<AttentionTasks>(module, "Tasks")
        .def(py::init<double, double, double, double, double, double>());
    py::class_<AttentionTile>(module, "Tile")
        .def(
            py::init<
                AttentionCount,
                AttentionCount,
                AttentionCount,
                AttentionCount,
                double,
                double,
                bool
            >()
        );
    py::class_<AttentionPopulation>(module, "Population")
        .def(
            py::init<
                AttentionTile,
                AttentionTasks,
                std::optional<AttentionTasks>,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >()
        );
    py::class_<AttentionSearch>(module, "Search")
        .def(
            py::init([](const nongemm::Machine& machine,
                        const occupancy::Limits& limits,
                        py::object policy,
                        py::object launch,
                        py::object work) {
                const bool paged = work.attr("paged").cast<bool>();
                const AttentionDomain domain{
                    launch.attr("warps").cast<Axis>(),
                    launch.attr("stages").cast<Axis>(),
                    policy.attr("register_reserve").cast<double>(),
                    launch.attr("barrier").cast<double>(),
                    policy.attr("overlap_min_warps").cast<AttentionCount>(),
                    policy.attr("overlap_min_tiles").cast<AttentionCount>(),
                    policy.attr("exposed_fraction").cast<double>(),
                    policy.attr("kv_cache_fraction").cast<double>(),
                    policy.attr("kv_reload_fraction").cast<double>(),
                    policy.attr("query_cache_fraction").cast<double>(),
                    paged ? policy.attr("aligned_page_factor").cast<double>() : 1.,
                    paged ? policy.attr("unaligned_page_factor").cast<double>() : 1.
                };
                return AttentionSearch{
                    machine,
                    limits,
                    domain,
                    launch.attr("l2_bytes").cast<double>(),
                    launch.attr("register_cap").cast<double>(),
                    launch.attr("overlap").cast<bool>(),
                    work.attr("latent").cast<bool>(),
                    work.attr("query_width").cast<double>(),
                    work.attr("value_width").cast<double>(),
                    work.attr("query_bytes").cast<double>(),
                    work.attr("kv_bytes").cast<double>(),
                    work.attr("mma_work").cast<double>(),
                    work.attr("useful_pairs").cast<double>(),
                    work.attr("compulsory_kv").cast<double>(),
                    work.attr("output_bytes").cast<double>(),
                    work.attr("floor").cast<double>(),
                };
            })
        )
        .def(
            "schedule",
            [](const AttentionSearch& request,
               py::object batch,
               const Axis& rows,
               const Axis& splits,
               const std::vector<std::tuple<AttentionCount, double, double, bool>>& layouts,
               py::object policy,
               std::size_t top_k) -> py::object {
                const AttentionExtent extent{
                    batch.attr("queries").cast<AttentionCount>(),
                    batch.attr("keys").cast<AttentionCount>(),
                    batch.attr("width").cast<AttentionCount>(),
                    batch.attr("batch_kv_heads").cast<AttentionCount>(),
                    batch.attr("group_heads").cast<AttentionCount>(),
                    batch.attr("processors").cast<AttentionCount>(),
                    batch.attr("causal").cast<bool>(),
                    batch.attr("decode").cast<bool>()
                };
                AttentionGeometry geometry{
                    extent,
                    rows,
                    splits,
                    {},
                    policy.attr("max_split_waves").cast<double>() * extent.processors,
                    policy.attr("oversize_floor").cast<double>(),
                    policy.attr("oversize_multiple").cast<double>()
                };
                for (const auto& [columns, key, value, aligned] : layouts)
                    geometry.layouts.push_back({columns, key, value, aligned});
                std::optional<AttentionSchedule> result;
                {
                    py::gil_scoped_release release;
                    result = schedule_attention(request, geometry, top_k);
                }
                if (!result)
                    return py::none();
                py::list shapes;
                for (const AttentionShape& shape : result->shapes)
                    shapes.append(
                        py::make_tuple(shape.rows, shape.columns, shape.split, shape.packed)
                    );
                return py::make_tuple(shapes, present(result->plan));
            }
        )
        .def(
            "search",
            [](const AttentionSearch& request,
               const std::vector<AttentionPopulation>& populations,
               std::size_t top_k) {
                AttentionPlan plan;
                {
                    py::gil_scoped_release release;
                    plan = search_attention(request, populations, top_k);
                }
                return present(plan);
            }
        );
}
} // namespace proofline::bindings
