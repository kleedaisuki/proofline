#include "proofline/kernels/spatial.hpp"
#include "schedule_adapter.hpp"

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using schedule_adapter::field;
using Count = SpatialCount;

std::vector<SpatialNode>
nodes(py::sequence rows) {
    std::vector<SpatialNode> result;
    result.reserve(rows.size());
    for (py::handle row : rows) {
        const auto role = field<std::string>(row, "role");
        result.push_back(
            {field<fusion::Id>(row, "id"),
             field<fusion::Group>(row, "parents"),
             role == "spatial_stencil" ? SpatialRole::Stencil
             : role == "resample_up"   ? SpatialRole::Upsample
             : role == "norm"          ? SpatialRole::Norm
                                       : SpatialRole::Other,
             field<Count>(row, "radius"),
             field<Count>(row, "signature"),
             field<SpatialShape>(row, "output"),
             field<std::vector<SpatialShape>>(row, "inputs"),
             field<Plane>(row, "kernel"),
             field<Plane>(row, "stride"),
             field<Plane>(row, "dilation"),
             field<Plane>(row, "output_cap"),
             field<SpatialShape>(row, "sample_input"),
             field<SpatialShape>(row, "sample_output"),
             field<Count>(row, "support"),
             field<double>(row, "work"),
             field<double>(row, "gradient_work")}
        );
    }
    return result;
}

SpatialPolicy
policy(py::handle search, py::handle fusion, double bytes, Count limit, Count threads) {
    return {
        bytes,
        limit,
        threads,
        field<Count>(fusion, "max_pointwise_channels"),
        field<Count>(fusion, "min_tile_size"),
        field<Count>(fusion, "register_base"),
        field<Count>(fusion, "registers_per_op"),
        field<Count>(fusion, "registers_per_stencil"),
        field<Count>(fusion, "registers_per_norm"),
        field<Count>(fusion, "registers_per_halo"),
        field<double>(fusion, "fallback_occupancy_fraction"),
        field<std::vector<Plane>>(search, "tiles"),
        field<SpatialShape>(search, "channels"),
        field<SpatialShape>(search, "warps"),
        field<double>(search, "bandwidth_floor"),
        field<double>(search, "occupancy_floor"),
        field<double>(search, "saturation_pct"),
        field<std::size_t>(search, "sample_limit"),
        field<std::vector<Plane>>(fusion, "tiles"),
        field<SpatialShape>(fusion, "channels"),
        field<double>(fusion, "preferred_smem_fraction"),
        field<Count>(fusion, "depth")
    };
}

py::dict
tile(const SpatialTile& t) {
    using namespace py::literals;
    return py::dict(
        "has_spatial_2d"_a = t.spatial,
        "tile_h"_a = t.h,
        "tile_w"_a = t.w,
        "tile_c"_a = t.channels,
        "req_in_h"_a = t.required_h,
        "req_in_w"_a = t.required_w,
        "halo_radius"_a = t.radius,
        "rolled_loop_steps"_a = t.steps,
        "halo_compute_overhead_pct"_a = t.overhead_pct,
        "est_smem_kb"_a = t.smem_kb,
        "est_regs_per_thread"_a = t.registers,
        "est_occupancy_pct"_a = t.occupancy_pct,
        "infeasible"_a = t.infeasible
    );
}
} // namespace

void
bind_spatial(py::module_& m) {
    m.def("extent", [](py::sequence rows, Plane plane, bool backward) {
        const auto ops = nodes(rows);
        const Halo halo = spatial_extent(ops, plane, backward);
        return py::make_tuple(
            halo.height,
            halo.width,
            halo.radius,
            halo.ratio,
            halo.needs,
            halo.strides
        );
    });
    py::class_<SpatialModel>(m, "SpatialModel")
        .def(
            py::init([](py::sequence rows,
                        py::handle machine,
                        py::handle search,
                        py::handle fusion,
                        double bytes,
                        Count limit,
                        Count threads) {
                return SpatialModel(
                    nodes(rows),
                    policy(search, fusion, bytes, limit, threads),
                    schedule_adapter::machine(machine)
                );
            })
        )
        .def(
            "forward",
            [](const SpatialModel& model, const fusion::Group& ids) {
                SpatialTile t;
                {
                    py::gil_scoped_release release;
                    t = model.forward(ids);
                }
                py::dict value = tile(t);
                value["w_fused_eff"] = t.work;
                value["num_warps"] = t.warps;
                value["occupancy_limiter"] = t.limiter;
                value["next_reg_cliff_down"] = t.next_cliff ? py::cast(t.next_cliff) : py::none();
                py::list shapes;
                for (const schedule::Extent& e : t.candidates)
                    shapes.append(
                        py::make_tuple(
                            e.h,
                            e.w,
                            e.required_h,
                            e.required_w,
                            e.registers,
                            e.halo,
                            e.work
                        )
                    );
                return py::make_tuple(value, shapes, schedule_adapter::frontier(t.frontier));
            }
        )
        .def(
            "backward",
            [](const SpatialModel& model,
               const fusion::Group& ids,
               bool spatial,
               Count radius,
               Count registers) {
                SpatialTile t;
                {
                    py::gil_scoped_release release;
                    t = model.backward(ids, spatial, radius, registers);
                }
                py::dict value = tile(t);
                value["w_bwd_dx_eff"] = t.work;
                if (t.depth) {
                    value["tile_d"] = t.depth;
                    value["req_in_d"] = t.required_depth;
                }
                return value;
            }
        );
}
} // namespace proofline::bindings
