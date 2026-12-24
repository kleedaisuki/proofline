#include "proofline/performance/silicon.hpp"
#include "proofline/performance/analysis.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace proofline::performance {
using resources::ResourceProfile;

namespace {

// Sound unconditional dominant wall (excludes schedule-dependent wave_us and sync_us).
std::pair<std::string_view, double>
dominant_unconditional_wall(const microarch::Estimate& e) {
    using Entry = std::pair<std::string_view, double>;
    const std::string_view alu_sfu_label =
        (e.alu_sfu_farkas_us > e.mixed_alu_us + 1e-12) ? "sfu" : "alu";
    const std::array<Entry, 5> walls{
        {{"tensor_core", e.mixed_tc_us},
         {alu_sfu_label, e.alu_sfu_farkas_us},
         {"memory", e.ktier_cold_us},
         {"serial", e.serial_us},
         {"pcie_offload", e.spill_us}}
    };
    return *std::ranges::max_element(walls, {}, &Entry::second);
}

// Physical vector ALU throughput for non-TC ops in `format` (accounts for 2x/4x hfma2/bfma2).
double
vector_alu_rate(const ResourceProfile& profile, std::string_view format) {
    const double fp32 = profile.peak_flops("fp32");
    if (format == "fp64" || format == "float64") {
        return profile.peak_flops("fp64");
    }
    const std::string_view arch = profile.device().architecture;
    const bool is_fp16 = (format == "fp16" || format == "fp16_accum" || format == "float16");
    const bool is_bf16 = (format == "bf16" || format == "bfloat16");
    if (arch == "sm80" && is_fp16) {
        return 4.0 * fp32; // A100 FP16 non-TC = 78 TF vs 19.5 TF FP32
    }
    if ((arch == "sm70" || arch == "sm75") && is_fp16) {
        return 2.0 * fp32;
    }
    if ((arch == "sm90" || arch == "sm90a" || arch == "sm100" || arch == "sm100a" || arch == "sm103")
        && (is_fp16 || is_bf16)) {
        return 2.0 * fp32; // H100/B200 FP16/BF16 vector ALU = 2x FP32
    }
    return fp32;
}

double
sound_sfu_fallback_ratio(std::string_view arch, double supplied_ratio) {
    if (arch == "sm70" || arch == "sm75" || arch == "sm80") {
        return std::max(supplied_ratio, 0.125); // 16 MUFU / 128 FP32-FLOP per SM/clk
    }
    if (arch == "sm86" || arch == "sm89" || arch == "sm90" || arch == "sm90a"
        || arch == "sm100" || arch == "sm100a" || arch == "sm103"
        || arch == "sm120" || arch == "sm120a" || arch == "sm120f") {
        return std::max(supplied_ratio, 0.0625); // 16 MUFU / 256 FP32-FLOP per SM/clk
    }
    return supplied_ratio;
}
} // namespace

double
SiliconPolicy::tile_side(double on_chip_bytes, double element_bytes) const {
    if (!(tile_side_min > 0
          && tile_side_min <= tile_side_max
          && tile_buffers > 0
          && element_bytes > 0))
        throw std::invalid_argument("invalid microarchitecture tile policy");
    const double budget =
        std::max(tile_memory_floor, on_chip_bytes) / (tile_buffers * element_bytes);
    const double side = std::exp2(std::floor(std::log2(std::sqrt(budget))));
    return std::clamp(side, tile_side_min, tile_side_max);
}

std::string
SiliconPolicy::effective_format(
    const ResourceProfile& profile,
    const std::string& requested
) const {
    const bool bf16 = profile.supports("supports_bf16");
    if ((requested == "bf16" && !bf16)
        || (fp8_formats.contains(requested) && !profile.supports("supports_fp8"))
        || (fp4_formats.contains(requested) && !profile.supports("supports_fp4"))) {
        if (bf16)
            return "bf16";
        return fp16_fallback_arches.contains(profile.device().architecture) ? "fp16" : "fp32";
    }
    return requested;
}

SiliconResult
assess_hardware(
    const SiliconRequest& r,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
) {
    const auto& p = r.profile;
    const auto& d = p.device();
    const auto bound = r.graph.evaluate(dag_target(p, r.trace_format), phase);
    const bool forward = phase == graph::Phase::Forward || phase == graph::Phase::PersistentForward;
    const std::string format = policy.effective_format(p, requested);
    const double on_chip = std::max(d.shared_bytes + d.tensor_memory_bytes, 1024.);
    const double width = std::max(1., std::ceil(p.storage_bytes(format)));
    const double fp32_rate = p.peak_flops("fp32");
    const double sfu_ratio = sound_sfu_fallback_ratio(d.architecture, r.sfu_fp32_ratio);

    // Exact training work scale from AD graph (fallback to policy.training_work ONLY for
    // synthetic nodes that have gradient steps > 0 yet omitted explicit bwd FLOPs).
    double work_scale = 1.0;
    if (!forward) {
        if (bound.forward_work > 0.0 && bound.backward_work > 0.0) {
            work_scale = bound.work / bound.forward_work;
        } else if (bound.backward_steps == 0.0) {
            work_scale = 1.0;
        } else {
            work_scale = policy.training_work;
        }
    }

    const double emu_cost = (format == "fp32" || format == "fp64") ? 10.0 : 6.0;
    // Unconditionally, fp16 without an explicit fp32-accum contract can execute on fp16_accum TC.
    const double tc_peak =
        format == "fp16" ? std::max(p.peak_flops("fp16"), p.peak_flops("fp16_accum"))
                         : p.peak_flops(format);
    const microarch::Machine machine{
        .tensor_rate = tc_peak,
        .alu_rate = vector_alu_rate(p, format),
        .sfu_rate = p.sfu_flops(sfu_ratio),
        .bandwidth = d.bandwidth,
        .l2_bandwidth = d.cache_bandwidth,
        .spill_bandwidth = p.spill_bandwidth(policy.unified_spill_bps),
        .fabric_bandwidth = std::max(
            1.,
            d.interconnect_bandwidth != 0 ? d.interconnect_bandwidth : d.host_bandwidth
        ),
        .usable_bytes = std::max(1., p.usable_vram_bytes(0., policy.usable_fraction)),
        .l2_bytes = d.cache_capacity,
        .on_chip_bytes = on_chip,
        .sms = std::max(1., d.sms),
        .cluster_size = std::max(1., d.cluster_size),
        .array_width = d.array_width,
        .launch_us = d.graph_seconds * 1e6,
        .grid_sync_us = d.grid_sync_seconds * 1e6,
        .cluster_sync_us = d.cluster_sync_seconds * 1e6,
        .fp32_alu_rate = fp32_rate,
        .sfu_emu_cost = emu_cost,
        .physical_vram_bytes = std::max(1., p.usable_vram_bytes(0., 1.0)),
        .l1_smem_rf_bytes = p.sm_onchip_bytes(),
        .hierarchy = p.memory_hierarchy(true, policy.unified_spill_bps, 1.0)
    };
    const microarch::Scenario scenario{
        .traffic = bound.minimum_io,
        .serial_steps = bound.steps,
        .params = r.bytes.parameters,
        .inputs = r.bytes.inputs,
        .outputs = r.bytes.outputs,
        .cache = std::max(0., cache_bytes),
        .work_scale = work_scale,
        .sync_scale = forward ? 1. : policy.training_syncs,
        .param_copies = forward ? 1. : policy.training_param_copies,
        .spill_transfers = forward ? 1. : policy.training_spill_transfers,
        .tile_side = policy.tile_side(on_chip, width),
        .split_depth = policy.split_depth,
        .split_occupancy = policy.split_occupancy,
        .ktier_l2_traffic = 0.0,
        .uncond_required = r.bytes.parameters + std::max(0., cache_bytes)
                           + r.bytes.inputs + r.bytes.outputs,
        .uncond_spill_transfers = forward ? 1. : 2.,
        .allow_sfu_emulation = true,
        .warm_cache = false
    };
    // On NVIDIA SM70-SM120, fp32 IEEE GEMM executes on FP32 CUDA cores (shared ALU pipe),
    // not separate Tensor Cores; fold into shared ALU pipe to prevent 2x false overlap.
    const bool scalar_fp32_gemm =
        format == "fp32"
        && (d.architecture == "sm70" || d.architecture == "sm75" || d.architecture == "sm80"
            || d.architecture == "sm86" || d.architecture == "sm89" || d.architecture == "sm90"
            || d.architecture == "sm90a" || d.architecture == "sm100" || d.architecture == "sm100a"
            || d.architecture == "sm103" || d.architecture == "sm120" || d.architecture == "sm120a"
            || d.architecture == "sm120f");
    std::vector<microarch::Stage> adjusted;
    std::span<const microarch::Stage> active_demand = r.demand;
    if (scalar_fp32_gemm && !r.demand.empty()) {
        adjusted.assign(r.demand.begin(), r.demand.end());
        for (auto& st : adjusted) {
            if (st.matrix) {
                st.uses_tensor_core = false;
            }
        }
        active_demand = adjusted;
    }
    const auto cost = microarch::evaluate(active_demand, machine, scenario);
    const auto [wall, floor] = dominant_unconditional_wall(cost);
    return {
        cost,
        format,
        bound.floor,
        on_chip,
        machine.usable_bytes,
        scenario.spill_transfers,
        wall,
        floor
    };
}

std::vector<SiliconResult>
compare_hardware(
    std::span<const SiliconRequest> requests,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
) {
    std::vector<SiliconResult> results;
    results.reserve(requests.size());
    for (const auto& r : requests)
        results.push_back(assess_hardware(r, policy, phase, requested, cache_bytes));
    return results;
}
} // namespace proofline::performance
