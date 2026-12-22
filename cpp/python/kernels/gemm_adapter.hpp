#pragma once
#include "../../src/kernels/schedule_tags.hpp"
#include "schedule_adapter.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace proofline::bindings::gemm_adapter {
namespace py = pybind11;
using namespace proofline::schedule;
using namespace py::literals;
using schedule_adapter::field;

inline Locality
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

using kernels::schedule_tags::kinds;
using kernels::schedule_tags::lookup;
using kernels::schedule_tags::metrics;
inline constexpr std::array<std::string_view, 5>
    bindings{"compute_wave_tail", "dram_bandwidth", "l2_bandwidth", "split_k_reduce", "launch"};

inline RegisterCosts
registers(py::handle p) {
    return {
        field<Count>(p, "fragment_k"),
        field<Count>(p, "base_registers"),
        field<Count>(p, "specialized_registers"),
        field<Count>(p, "producer_warps"),
        field<Count>(p, "tmem_registers"),
        field<Count>(p, "specialized_tmem_registers")
    };
}

inline py::dict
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

inline py::tuple
report(const Search& results, const Reference& baseline) {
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

} // namespace proofline::bindings::gemm_adapter
