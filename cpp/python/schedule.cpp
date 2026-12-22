#include <proofline/schedule.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::schedule;
using namespace py::literals;
using BlockSpec = std::tuple<Count, Count, double, bool>;
using InnerSpec = std::tuple<Count, Count, double>;
using StrategySpec = std::tuple<std::string, Count, Count, Count, double, double>;
using ExtentSpec = std::tuple<Count, Count, Count, Count, Count, double, double>;

template <class T>
T
field(py::handle source, const char* name) {
    return source.attr(name).cast<T>();
}

Locality
locality(py::handle p) {
    return {
        field<std::vector<Count>>(p, "group_m"),
        field<Count>(p, "sample_waves"),
        field<Count>(p, "fallback_group_m"),
        field<double>(p, "l2_capacity_fraction"),
        field<double>(p, "l2_reuse_cap"),
        field<double>(p, "group_bonus")
    };
}

Machine
machine(py::handle m) {
    return {
        field<occupancy::Limits>(m, "limits"),
        field<Count>(m, "sms"),
        field<double>(m, "bandwidth"),
        field<double>(m, "dram_latency"),
        field<double>(m, "alu_rate"),
        field<double>(m, "launch")
    };
}

constexpr std::array<std::string_view, 4> kinds{
    "data_parallel",
    "split_k_two_stage",
    "stream_k_persistent",
    "warp_specialized_persistent"
};
constexpr std::array<std::string_view, 4> metrics{"latency", "workspace", "occupancy", "wave"};
constexpr std::array<std::string_view, 5>
    bindings{"compute_wave_tail", "dram_bandwidth", "l2_bandwidth", "split_k_reduce", "launch"};

template <typename Enum, std::size_t N>
Enum
lookup(const std::array<std::string_view, N>& names, std::string_view name) {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) {
        throw std::invalid_argument("unknown schedule tag: " + std::string(name));
    }
    return static_cast<Enum>(it - names.begin());
}

Domain
domain(py::handle spec, py::handle p) {
    Domain d{};
    for (const auto& [m, n, eff, ws] : field<std::vector<BlockSpec>>(spec, "blocks")) {
        d.blocks.push_back({m, n, eff, ws});
    }
    for (const auto& [k, pad, eff] : field<std::vector<InnerSpec>>(spec, "inner")) {
        d.inner.push_back({k, pad, eff});
    }
    for (const auto& [kind, split, warps, stages, eff, single] :
         field<std::vector<StrategySpec>>(spec, "strategies")) {
        d.strategies.push_back({lookup<Kind>(kinds, kind), split, warps, stages, eff, single});
    }
    for (const auto& name : field<std::vector<std::string>>(p, "ranking")) {
        d.ranking.push_back(lookup<Metric>(metrics, name));
    }
    d.locality = locality(p);
    d.registers = {
        field<Count>(p, "fragment_k"),
        field<Count>(p, "base_registers"),
        field<Count>(p, "specialized_registers"),
        field<Count>(p, "producer_warps"),
        field<Count>(p, "tmem_registers"),
        field<Count>(p, "specialized_tmem_registers")
    };
    d.max_registers = field<Count>(spec, "max_registers");
    d.max_split_waves = field<Count>(p, "max_split_waves");
    d.barrier_bytes = field<Count>(spec, "barrier_bytes");
    d.bandwidth_floor = field<double>(p, "bandwidth_floor");
    d.workspace_fraction = field<double>(p, "l2_workspace_fraction");
    d.reject_limit = field<std::size_t>(p, "sample_limit");
    d.exhaustive = field<bool>(spec, "exhaustive");
    return d;
}

py::dict
tile(const Tile& t) {
    return py::dict(
        "BLOCK_M"_a = t.m,
        "BLOCK_N"_a = t.n,
        "BLOCK_K"_a = t.k,
        "num_warps"_a = t.strategy.warps,
        "num_stages"_a = t.strategy.stages,
        "split_k"_a = t.strategy.split
    );
}

py::tuple
evaluate(
    py::handle problem,
    py::handle hardware,
    py::handle axes,
    py::handle policy,
    std::size_t top_k
) {
    const Machine m = machine(hardware);
    const auto p = Gemm{
        field<Count>(problem, "m"),
        field<Count>(problem, "n"),
        field<Count>(problem, "k"),
        field<Count>(problem, "batch"),
        field<double>(problem, "element_bytes"),
        field<double>(problem, "mma_rate"),
        field<double>(problem, "l2_rate"),
        field<double>(problem, "l2_bytes"),
        field<double>(problem, "tmem_per_sm"),
        field<bool>(problem, "has_tmem")
    };
    const Domain d = domain(axes, policy);
    const auto [bm, bn] = field<std::pair<Count, Count>>(axes, "reference");
    Search results;
    Reference baseline;
    {
        py::gil_scoped_release release;
        results = search(p, m, d, top_k);
        baseline = reference(p, m, bm, bn);
    }
    py::list rows;
    for (const auto& c : results.candidates) {
        py::dict row = tile(c.tile);
        row["schedule_kind"] = kinds[static_cast<std::size_t>(c.tile.strategy.kind)];
        row["group_m"] = c.group;
        row["cta_count"] = c.ctas;
        row["waves"] = c.waves;
        row["est_regs_per_thread"] = c.registers;
        row["resident_ctas_per_sm"] = c.resident_ctas;
        row["next_reg_cliff_down"] = c.next_cliff;
        row["_smem_bytes"] = c.smem_bytes;
        row["_tmem_bytes"] = c.tmem_bytes;
        row["_raw_occ_pct"] = c.occupancy;
        row["occupancy_limiter"] = c.limiter;
        row["wave_efficiency"] = c.wave_efficiency;
        row["littles_law_hiding_ratio"] = c.hiding_ratio;
        row["meets_estimated_inflight_requirement"] = c.meets_inflight;
        row["_reuse"] = c.reuse;
        row["_raw_ws_alloc_b"] = c.workspace;
        row["_dram_bytes"] = c.dram_bytes;
        row["_reduction_us"] = c.reduction_us;
        row["_raw_est_us"] = c.latency_us;
        row["binding"] = bindings[static_cast<std::size_t>(c.binding)];
        rows.append(row);
    }
    py::list rejected;
    for (const auto& r : results.rejected) {
        rejected.append(
            py::make_tuple(
                kinds[static_cast<std::size_t>(r.tile.strategy.kind)],
                tile(r.tile),
                r.registers,
                r.smem_bytes,
                r.bucket
            )
        );
    }
    return py::make_tuple(
        rows,
        rejected,
        results.histogram,
        results.attempted,
        results.feasible,
        results.selected,
        py::make_tuple(
            baseline.ctas,
            baseline.wave,
            baseline.m_utilization,
            baseline.n_utilization,
            baseline.duration_us,
            baseline.epilogue_bytes,
            baseline.epilogue_us
        )
    );
}

py::tuple
spatial_frontier(
    std::array<Count, 5> dimensions,
    double width,
    Count max_registers,
    py::handle hardware,
    py::handle policy,
    const std::vector<ExtentSpec>& rows
) {
    const auto [h, w, c, batch, buffers] = dimensions;
    const Machine m = machine(hardware);
    const Spatial p{
        h,
        w,
        c,
        batch,
        buffers,
        width,
        max_registers,
        field<double>(policy, "bandwidth_floor"),
        field<double>(policy, "occupancy_floor"),
        field<double>(policy, "saturation_pct"),
        field<std::size_t>(policy, "sample_limit")
    };
    const auto channels = field<std::vector<Count>>(policy, "channels");
    const auto warps = field<std::vector<Count>>(policy, "warps");
    std::vector<Extent> extents;
    for (const auto& [th, tw, rh, rw, regs, halo, work] : rows) {
        extents.push_back({th, tw, rh, rw, regs, halo, work});
    }
    Frontier result;
    {
        py::gil_scoped_release release;
        result = spatial(p, m, extents, channels, warps);
    }
    py::list points, rejected;
    for (const auto& r : result.points) {
        points.append(
            py::make_tuple(
                r.tile.extent,
                r.tile.channels,
                r.tile.warps,
                r.tile.smem_bytes,
                r.registers,
                r.resident,
                r.ctas,
                r.occupancy,
                r.wave_efficiency,
                r.hiding_ratio,
                r.latency_us
            )
        );
    }
    for (const auto& t : result.rejected) {
        rejected.append(py::make_tuple(t.extent, t.channels, t.warps, t.smem_bytes));
    }
    return py::make_tuple(points, rejected);
}
} // namespace

void
bind_schedule(py::module_& m) {
    m.def("search", &evaluate);
    m.def("spatial", &spatial_frontier);
    m.def(
        "partitions",
        [](Count tiles, Count iterations, Count workers) {
            const auto parts = partition(tiles, iterations, workers);
            return std::tuple(parts.partials, parts.balance, parts.max_partials);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "grouped_reuse",
        [](Count rows, Count cols, double a, double b, Count sms, double cache, py::handle policy) {
            const Locality spec = locality(policy);
            py::gil_scoped_release release;
            const auto choice = grouped_reuse(rows, cols, a, b, sms, cache, spec);
            return std::pair(choice.group, choice.ratio);
        }
    );
}
} // namespace proofline::bindings
