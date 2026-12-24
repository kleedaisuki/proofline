#include "proofline/microarch.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace proofline::microarch {
namespace {
double
grid_size(const Stage& stage, double side_m, double side_n, double sms) {
    if (stage.rows == 0 || stage.columns == 0) {
        return sms;
    }
    return stage.batch * std::ceil(stage.rows / side_m) * std::ceil(stage.columns / side_n);
}

double
efficiency(const Stage& stage, const Machine& machine, double blocks) {
    const double width = machine.array_width;
    if (width > 0) {
        if (stage.rows == 0 || stage.columns == 0) {
            return 1;
        }
        const auto fill = [width](double n) { return n / (std::ceil(n / width) * width); };
        return fill(stage.batch * stage.rows) * fill(stage.columns);
    }
    return blocks / (std::ceil(blocks / machine.sms) * machine.sms);
}

// Sound weight-stationary transposable systolic array efficiency:
// maps (K, N) or (K, M) onto D x D MXU with sublane granularity 8 on the streaming axis.
double
mxu_ws_stage_efficiency(const Stage& stage, double width) {
    if (width <= 0 || stage.rows <= 0 || stage.columns <= 0 || stage.depth <= 0) {
        return 1.0;
    }
    constexpr double sublane = 8.0;
    const auto pad_fill = [](double n, double g) { return n / (std::ceil(n / g) * g); };
    const double m_eff = stage.batch * stage.rows;
    const double fk = pad_fill(stage.depth, width);
    const double orient_kn = fk * pad_fill(stage.columns, width) * pad_fill(m_eff, sublane);
    const double orient_km = fk * pad_fill(m_eff, width) * pad_fill(stage.columns, sublane);
    return std::max(orient_kn, orient_km);
}

// Exact Farkas-duality combined ALU + multi-class SFU emulation time [us].
// Eliminates arbitrary y_k in [0, N_k] splits between hardware SFU (sfu_rate)
// and FP32 ALU polynomial emulation (c_k FLOPs/op at fp32_alu_rate).
double
farkas_alu_sfu_us(
    double mixed_alu_us,
    const std::vector<std::pair<double, double>>& sfu_classes,
    double fp32_alu_rate,
    double sfu_rate,
    bool allow_emulation
) {
    if (sfu_classes.empty()) {
        return mixed_alu_us;
    }
    if (!allow_emulation) {
        double total_sfu = 0.0;
        for (const auto& [c, n] : sfu_classes) {
            total_sfu += n;
        }
        return std::max(mixed_alu_us, total_sfu / sfu_rate * 1e6);
    }
    double best = mixed_alu_us; // lambda = 0
    for (const auto& [lam, _unused] : sfu_classes) {
        if (lam <= 0.0) {
            continue;
        }
        double emu_num_us_flops = fp32_alu_rate * mixed_alu_us;
        for (const auto& [ck, nk] : sfu_classes) {
            emu_num_us_flops += std::min(ck, lam) * nk * 1e6;
        }
        const double denom = fp32_alu_rate + lam * sfu_rate;
        if (denom > 0.0) {
            best = std::max(best, emu_num_us_flops / denom);
        }
    }
    return best;
}

// Heterogeneous SM Pigeonhole Wave Theorem (exact lower bound on max SM work
// for any assignment of indivisible CTAs with sorted works w_(1) >= ... >= w_(N) to P SMs).
double
pigeonhole_cta_max_work(std::vector<double> cta_works, std::size_t n_sm) {
    if (cta_works.empty() || n_sm == 0) {
        return 0.0;
    }
    std::sort(cta_works.begin(), cta_works.end(), std::greater<double>{});
    double total = 0.0;
    for (double w : cta_works) {
        total += w;
    }
    double bound = total / static_cast<double>(n_sm);
    const std::size_t n = cta_works.size();
    const std::size_t max_k = (n - 1) / n_sm;
    // Also check homogeneous k = ceil(n / n_sm) - 1 = max_k and all prefix thresholds k.
    // To stay O(N) even for huge grids, evaluate prefix sums once.
    std::vector<double> pref(n + 1, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        pref[i + 1] = pref[i] + cta_works[i];
    }
    for (std::size_t k = 0; k <= max_k; ++k) {
        // Items 0 .. k*n_sm (count k*n_sm + 1) placed in n_sm bins => some bin gets >= k + 1.
        // Sum of smallest k+1 items in indices [0 .. k*n_sm]: indices [k*n_sm - k .. k*n_sm].
        const std::size_t hi = k * n_sm;     // inclusive 0-based
        const std::size_t lo = hi - k;       // inclusive 0-based
        const double sum_k = pref[hi + 1] - pref[lo];
        bound = std::max(bound, sum_k);
    }
    return bound;
}

void
require_positive(double value, const char* message) {
    if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument(message);
    }
}
} // namespace

Estimate
evaluate(std::span<const Stage> stages, const Machine& machine, const Scenario& scenario) {
    require_positive(machine.tensor_rate, "tensor throughput must be positive");
    require_positive(machine.alu_rate, "ALU throughput must be positive");
    require_positive(machine.sfu_rate, "SFU throughput must be positive");
    require_positive(machine.bandwidth, "memory bandwidth must be positive");
    require_positive(machine.sms, "SM count must be positive");
    require_positive(scenario.tile_side, "tile side must be positive");
    require_positive(machine.usable_bytes, "usable memory must be positive");

    const double fp32_alu_rate =
        machine.fp32_alu_rate > 0.0 ? machine.fp32_alu_rate : machine.alu_rate;
    const double default_emu_cost =
        machine.sfu_emu_cost > 0.0 ? machine.sfu_emu_cost : 6.0;

    Estimate result{};
    result.cluster_capacity = machine.on_chip_bytes * machine.cluster_size;
    double weighted_fill = 0;
    double weighted_ws_fill = 0;
    double matrix_work = 0;
    double activations = scenario.inputs + scenario.outputs;
    const double split_limit = std::max(1.0, std::floor(machine.sms * scenario.split_occupancy));
    const bool is_training = scenario.work_scale > 1.0 + 1e-12;
    std::vector<std::pair<double, double>> sfu_classes;
    sfu_classes.reserve(stages.size());

    for (const Stage& stage : stages) {
        const double stage_tc = stage.has_explicit_bwd
                                    ? (stage.tensor + (is_training ? stage.bwd_tensor : 0.0))
                                    : (stage.tensor * scenario.work_scale);
        const double stage_alu = stage.has_explicit_bwd
                                     ? (stage.alu + (is_training ? stage.bwd_alu : 0.0))
                                     : (stage.alu * scenario.work_scale);
        const double stage_sfu = stage.has_explicit_bwd
                                     ? (stage.sfu + (is_training ? stage.bwd_sfu : 0.0))
                                     : (stage.sfu * scenario.work_scale);

        result.tensor += stage_tc;
        result.alu += stage_alu;
        result.sfu += stage_sfu;
        result.total_params += stage.params;
        activations = std::max(activations, stage.saved);

        const double tc_rate =
            stage.tc_rate_override > 0.0 ? stage.tc_rate_override : machine.tensor_rate;
        const double alu_rate =
            stage.alu_rate_override > 0.0 ? stage.alu_rate_override : machine.alu_rate;

        if (stage_tc > 0.0) {
            if (stage.uses_tensor_core) {
                result.mixed_tc_us += (stage_tc / tc_rate) * 1e6;
            } else {
                // FP32 IEEE GEMM shares the physical FP32 ALU pipe (no double-rate overlap).
                result.mixed_alu_us += (stage_tc / alu_rate) * 1e6;
            }
        }
        if (stage_alu > 0.0) {
            result.mixed_alu_us += (stage_alu / alu_rate) * 1e6;
        }
        if (stage_sfu > 0.0) {
            const double ck = stage.sfu_emu_cost > 0.0 ? stage.sfu_emu_cost : default_emu_cost;
            sfu_classes.emplace_back(ck, stage_sfu);
        }

        const double blocks = grid_size(stage, scenario.tile_side, scenario.tile_side, machine.sms);
        if (stage_tc > 0) {
            const double fill = stage.matrix ? efficiency(stage, machine, blocks) : 1;
            result.wave_us += (stage_tc / tc_rate) * 1e6 / fill;
            if (stage.matrix) {
                weighted_fill += stage_tc * fill;
                const double ws_fill = machine.array_width > 0
                                           ? mxu_ws_stage_efficiency(stage, machine.array_width)
                                           : fill;
                weighted_ws_fill += stage_tc * ws_fill;
                matrix_work += stage_tc;
            }
        }

        // Legacy schedule-heuristic sync diagnostics (retained for Schedule-Conditioned L1,
        // NEVER added into uncond_cold_floor_us / uncond_warm_floor_us).
        const bool split = stage.depth >= scenario.split_depth && blocks < split_limit;
        const double sync_bytes = stage.fiber_bytes > 0.0 ? stage.fiber_bytes : stage.working_set;
        if (split || (stage.barrier && sync_bytes > machine.on_chip_bytes)) {
            if (sync_bytes > result.cluster_capacity || machine.cluster_size <= 1) {
                ++result.grid_syncs;
                result.sync_us += machine.grid_sync_us * scenario.sync_scale;
            } else if (sync_bytes > machine.on_chip_bytes) {
                ++result.cluster_syncs;
                result.sync_us += machine.cluster_sync_us * scenario.sync_scale;
            }
        }
    }

    result.wave_efficiency = matrix_work > 0 ? weighted_fill / matrix_work : 1.0;
    result.mxu_ws_efficiency = matrix_work > 0 ? weighted_ws_fill / matrix_work : 1.0;
    result.tensor_us = result.mixed_tc_us > 0.0 ? result.mixed_tc_us
                                                : (result.tensor / machine.tensor_rate * 1e6);
    result.alu_us = result.mixed_alu_us > 0.0 ? result.mixed_alu_us
                                              : (result.alu / machine.alu_rate * 1e6);
    result.sfu_us = result.sfu / machine.sfu_rate * 1e6;
    result.alu_sfu_farkas_us = farkas_alu_sfu_us(
        result.mixed_alu_us,
        sfu_classes,
        fp32_alu_rate,
        machine.sfu_rate,
        scenario.allow_sfu_emulation
    );

    result.total_params = std::max(result.total_params, scenario.params);
    result.working_set = scenario.params + scenario.inputs + scenario.outputs;
    result.l2_resident = machine.l2_bytes > 0 && result.working_set <= machine.l2_bytes;
    result.memory_us = scenario.traffic / machine.bandwidth * 1e6;
    result.l2_us = result.l2_resident && machine.l2_bandwidth > 0
                       ? scenario.traffic / machine.l2_bandwidth * 1e6
                       : result.memory_us;
    result.serial_us = scenario.serial_steps * machine.launch_us;

    // Policy VRAM capacity spill (kept exact for legacy/operational checks)
    result.required = scenario.params * scenario.param_copies + scenario.cache + activations;
    result.spill = std::max(0.0, result.required - machine.usable_bytes);
    result.chips = std::max(1.0, std::ceil(result.required / machine.usable_bytes));
    if (result.spill > 0) {
        require_positive(machine.spill_bandwidth, "spill bandwidth must be positive");
        require_positive(machine.fabric_bandwidth, "fabric bandwidth must be positive");
        result.spill_us = result.spill * scenario.spill_transfers / machine.spill_bandwidth * 1e6;
        const double ring_bytes = 2 * (result.chips - 1) / result.chips * activations;
        result.fabric_us = ring_bytes / machine.fabric_bandwidth * 1e6;
    }

    // Physical unconditional VRAM pigeonhole spill (usable_fraction = 1.0, zero AdamW assumption)
    const double phys_vram =
        machine.physical_vram_bytes > 0.0 ? machine.physical_vram_bytes : machine.usable_bytes;
    const double uncond_req =
        scenario.uncond_required > 0.0
            ? scenario.uncond_required
            : (scenario.params + scenario.cache + scenario.inputs + scenario.outputs);
    const double uncond_spill = std::max(0.0, uncond_req - phys_vram);
    if (uncond_spill > 0.0 && machine.spill_bandwidth > 0.0) {
        result.uncond_spill_us =
            uncond_spill * scenario.uncond_spill_transfers / machine.spill_bandwidth * 1e6;
    }

    // Unified K-tier simultaneous memory roof: T_mem >= max_l Q_l(M_{<=l}, P_l) / B_{l+1}
    if (!machine.hierarchy.empty()) {
        double cold_max = 0.0;
        double warm_max = 0.0;
        const auto ifaces = machine.hierarchy.interfaces(true);
        for (const auto& iface : ifaces) {
            if (!(std::isfinite(iface.bandwidth_bps) && iface.bandwidth_bps > 0.0)) {
                continue;
            }
            if (iface.tier_class == resources::TierClass::HostInterconnect) {
                const double spill_b =
                    std::max(0.0, uncond_req - iface.capacity_below_aggregate);
                const double t_host =
                    spill_b * scenario.uncond_spill_transfers / iface.bandwidth_bps * 1e6;
                cold_max = std::max(cold_max, t_host);
                warm_max = std::max(warm_max, t_host);
            } else if (iface.tier_class == resources::TierClass::MainMemory) {
                const double warm_spill_b =
                    std::max(0.0, result.working_set - iface.capacity_below_aggregate);
                const double q_cold = std::max(scenario.traffic, warm_spill_b);
                const double t_cold = q_cold / iface.bandwidth_bps * 1e6;
                const double t_warm = warm_spill_b / iface.bandwidth_bps * 1e6;
                cold_max = std::max(cold_max, t_cold);
                warm_max = std::max(warm_max, t_warm);
            } else {
                // SharedCache (GPU L2, CPU L2/L3, Apple SLC) or OnChipLocal crossing:
                // When inner storage does not persist across launches (e.g. GPU SMEM/RF/TMEM),
                // even warm kernels must move at least compulsory/tiled bytes across this cut.
                const double q_base = scenario.ktier_l2_traffic > 0.0
                                          ? scenario.ktier_l2_traffic
                                          : std::min(scenario.traffic, result.working_set);
                const double warm_spill_b =
                    std::max(0.0, result.working_set - iface.capacity_below_aggregate);
                const double q_cold = std::max(q_base, warm_spill_b);
                const double q_warm =
                    iface.persists_below ? warm_spill_b : std::max(q_base, warm_spill_b);
                cold_max = std::max(cold_max, q_cold / iface.bandwidth_bps * 1e6);
                warm_max = std::max(warm_max, q_warm / iface.bandwidth_bps * 1e6);
            }
        }
        result.ktier_cold_us = cold_max;
        result.ktier_warm_us = warm_max;
    } else {
        const double l2_cut =
            machine.l2_bandwidth > 0.0
                ? std::min(scenario.traffic, result.working_set) / machine.l2_bandwidth * 1e6
                : 0.0;
        result.ktier_cold_us = std::max(result.memory_us, l2_cut);
        result.ktier_warm_us = result.l2_resident && machine.l2_bandwidth > 0.0
                                   ? result.l2_us
                                   : result.memory_us;
    }

    // Sound Unconditional L1 Floors (NO fixed-tile wave_us, NO Split-K/whole-tensor sync_us!)
    result.uncond_cold_floor_us = std::max({
        result.mixed_tc_us,
        result.alu_sfu_farkas_us,
        result.ktier_cold_us,
        result.serial_us,
        result.spill_us
    });
    result.uncond_warm_floor_us = std::max({
        result.mixed_tc_us,
        result.alu_sfu_farkas_us,
        result.ktier_warm_us,
        result.serial_us,
        result.spill_us
    });
    // Schedule-Conditioned L1 Floor (legacy fixed-tile wave + sync)
    result.sched_floor_us = std::max({
        result.wave_us,
        result.mixed_tc_us,
        result.alu_sfu_farkas_us,
        scenario.warm_cache ? result.ktier_warm_us : result.ktier_cold_us,
        result.serial_us + result.sync_us,
        result.spill_us
    });
    return result;
}

Estimate
evaluate_schedule(
    std::span<const Stage> stages,
    const Machine& machine,
    const Scenario& scenario,
    const ScheduleConfig& schedule
) {
    Scenario eff = scenario;
    eff.allow_sfu_emulation = schedule.allow_sfu_emulation;
    Estimate result = evaluate(stages, machine, eff);

    const std::size_t n_sm = static_cast<std::size_t>(std::max(1.0, std::round(machine.sms)));
    const double tile_m = schedule.tile_m > 0.0 ? schedule.tile_m : scenario.tile_side;
    const double tile_n = schedule.tile_n > 0.0 ? schedule.tile_n : scenario.tile_side;
    const std::size_t split_k = std::max<std::size_t>(1, schedule.split_k);
    const bool is_training = scenario.work_scale > 1.0 + 1e-12;

    // Occupancy feasibility gate on SMEM / RF
    const double smem_cap = machine.on_chip_bytes;
    if (schedule.smem_per_cta_bytes > smem_cap && smem_cap > 0.0) {
        result.schedule_feasible = false;
    }

    double sched_wave_us = 0.0;
    double sched_sync_us = 0.0;
    std::vector<double> pooled_cta_time_us;
    double weighted_eff = 0.0;
    double matrix_work = 0.0;

    for (const Stage& stage : stages) {
        const double stage_tc = stage.has_explicit_bwd
                                    ? (stage.tensor + (is_training ? stage.bwd_tensor : 0.0))
                                    : (stage.tensor * scenario.work_scale);
        if (stage_tc <= 0.0) {
            continue;
        }
        const double tc_rate =
            stage.tc_rate_override > 0.0 ? stage.tc_rate_override : machine.tensor_rate;
        const double sm_rate = tc_rate / static_cast<double>(n_sm);
        const double ideal_us = (stage_tc / tc_rate) * 1e6;

        if (!stage.matrix || stage.rows <= 0.0 || stage.columns <= 0.0) {
            sched_wave_us += ideal_us;
            continue;
        }

        if (machine.array_width > 0.0 && schedule.apply_mxu_padding) {
            const double ws_eff = mxu_ws_stage_efficiency(stage, machine.array_width);
            sched_wave_us += ideal_us / ws_eff;
            weighted_eff += stage_tc * ws_eff;
            matrix_work += stage_tc;
            continue;
        }

        if (schedule.stream_k) {
            // Stream-K balances MAC tiles evenly across all n_sm SMs (at most 1 tile imbalance).
            const double m_tiles = std::ceil(stage.rows / tile_m);
            const double n_tiles = std::ceil(stage.columns / tile_n);
            const double k_tile = schedule.tile_k > 0.0 ? schedule.tile_k : 32.0;
            const double k_tiles =
                stage.depth > 0.0 ? std::ceil(stage.depth / k_tile) : 1.0;
            const double total_mac_tiles = std::max(1.0, stage.batch * m_tiles * n_tiles * k_tiles);
            const double max_per_sm = std::ceil(total_mac_tiles / static_cast<double>(n_sm));
            const double eff_sk = total_mac_tiles / (max_per_sm * static_cast<double>(n_sm));
            sched_wave_us += ideal_us / eff_sk;
            weighted_eff += stage_tc * eff_sk;
            matrix_work += stage_tc;
            continue;
        }

        // Exact heterogeneous CTA work list for (M, N) edge tiles x split_k x batch.
        const std::size_t m_tiles =
            static_cast<std::size_t>(std::ceil(stage.rows / tile_m));
        const std::size_t n_tiles =
            static_cast<std::size_t>(std::ceil(stage.columns / tile_n));
        const std::size_t b_cnt =
            static_cast<std::size_t>(std::max(1.0, std::round(stage.batch)));
        const double total_mn = stage.batch * stage.rows * stage.columns;
        const std::size_t n_cta = b_cnt * m_tiles * n_tiles * split_k;

        // Avoid huge allocations when grid >> n_sm; exact homogeneous pigeonhole is identical
        // for full tiles and we enumerate exact heterogeneous CTAs up to 65536 CTAs.
        double stage_wave_us = ideal_us;
        if (n_cta <= 65536 && total_mn > 0.0) {
            std::vector<double> cta_works;
            cta_works.reserve(n_cta);
            for (std::size_t bi = 0; bi < b_cnt; ++bi) {
                for (std::size_t mi = 0; mi < m_tiles; ++mi) {
                    const double rem_m =
                        std::min(tile_m, std::max(0.0, stage.rows - static_cast<double>(mi) * tile_m));
                    for (std::size_t ni = 0; ni < n_tiles; ++ni) {
                        const double rem_n = std::min(
                            tile_n,
                            std::max(0.0, stage.columns - static_cast<double>(ni) * tile_n)
                        );
                        const double tile_frac = (rem_m * rem_n) / total_mn;
                        const double w_cta =
                            stage_tc * tile_frac / static_cast<double>(split_k);
                        for (std::size_t sk = 0; sk < split_k; ++sk) {
                            cta_works.push_back(w_cta);
                            if (schedule.cross_stage_concurrent) {
                                pooled_cta_time_us.push_back((w_cta / sm_rate) * 1e6);
                            }
                        }
                    }
                }
            }
            if (!schedule.cross_stage_concurrent) {
                const double max_sm_work = pigeonhole_cta_max_work(std::move(cta_works), n_sm);
                stage_wave_us = (max_sm_work / sm_rate) * 1e6;
            }
        } else {
            const double waves = std::ceil(static_cast<double>(n_cta) / static_cast<double>(n_sm));
            const double fill =
                static_cast<double>(n_cta) / (waves * static_cast<double>(n_sm));
            stage_wave_us = ideal_us / fill;
            if (schedule.cross_stage_concurrent) {
                sched_wave_us += ideal_us;
            }
        }

        if (!schedule.cross_stage_concurrent) {
            sched_wave_us += stage_wave_us;
            const double eff_s = stage_wave_us > 0.0 ? std::min(1.0, ideal_us / stage_wave_us) : 1.0;
            weighted_eff += stage_tc * eff_s;
            matrix_work += stage_tc;
        }
        if (split_k > 1) {
            sched_sync_us += std::min(machine.grid_sync_us, machine.launch_us);
        }
    }

    if (schedule.cross_stage_concurrent && !pooled_cta_time_us.empty()) {
        sched_wave_us = std::max(
            sched_wave_us,
            pigeonhole_cta_max_work(std::move(pooled_cta_time_us), n_sm)
        );
    }

    result.wave_us = sched_wave_us;
    result.sync_us = sched_sync_us;
    if (!schedule.cross_stage_concurrent && matrix_work > 0.0) {
        result.wave_efficiency = weighted_eff / matrix_work;
    } else if (sched_wave_us > 0.0 && result.mixed_tc_us > 0.0) {
        result.wave_efficiency = std::min(1.0, result.mixed_tc_us / sched_wave_us);
    }
    const double mem_us = scenario.warm_cache ? result.ktier_warm_us : result.ktier_cold_us;
    result.sched_floor_us = std::max({
        result.wave_us,
        result.mixed_tc_us,
        result.alu_sfu_farkas_us,
        mem_us,
        result.serial_us + result.sync_us,
        result.spill_us
    });
    return result;
}
} // namespace proofline::microarch
