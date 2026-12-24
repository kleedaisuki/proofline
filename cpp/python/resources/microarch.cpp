#include "proofline/microarch.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>
#include <vector>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace microarch;
using StageRow = std::tuple<
    double,
    double,
    double,
    double,
    double,
    double,
    double,
    double,
    double,
    double,
    bool,
    bool
>;

Stage
stage_from_row(const StageRow& r) {
    return Stage{
        std::get<0>(r),
        std::get<1>(r),
        std::get<2>(r),
        std::get<3>(r),
        std::get<4>(r),
        std::get<5>(r),
        std::get<6>(r),
        std::get<7>(r),
        std::get<8>(r),
        std::get<9>(r),
        std::get<10>(r),
        std::get<11>(r)
    };
}

// Own the converted rows across hardware and phase sweeps.
struct Plan {
    std::vector<Stage> stages;

    explicit Plan(const py::list& rows) {
        stages.reserve(rows.size());
        for (const py::handle row : rows) {
            stages.push_back(stage_from_row(row.cast<StageRow>()));
        }
    }

    Estimate
    evaluate(const Machine& machine, const Scenario& scenario) const {
        return microarch::evaluate(stages, machine, scenario);
    }

    Estimate
    evaluate_schedule(
        const Machine& machine,
        const Scenario& scenario,
        const ScheduleConfig& schedule
    ) const {
        return microarch::evaluate_schedule(stages, machine, scenario, schedule);
    }
};
} // namespace

void
bind_microarch(py::module_& module) {
    py::class_<Machine>(module, "Machine")
        .def(
            py::init([](double tensor_rate,
                        double alu_rate,
                        double sfu_rate,
                        double bandwidth,
                        double l2_bandwidth,
                        double spill_bandwidth,
                        double fabric_bandwidth,
                        double usable_bytes,
                        double l2_bytes,
                        double on_chip_bytes,
                        double sms,
                        double cluster_size,
                        double array_width,
                        double launch_us,
                        double grid_sync_us,
                        double cluster_sync_us) {
                return Machine{
                    tensor_rate,
                    alu_rate,
                    sfu_rate,
                    bandwidth,
                    l2_bandwidth,
                    spill_bandwidth,
                    fabric_bandwidth,
                    usable_bytes,
                    l2_bytes,
                    on_chip_bytes,
                    sms,
                    cluster_size,
                    array_width,
                    launch_us,
                    grid_sync_us,
                    cluster_sync_us
                };
            }),
            py::kw_only(),
            py::arg("tensor_rate"),
            py::arg("alu_rate"),
            py::arg("sfu_rate"),
            py::arg("bandwidth"),
            py::arg("l2_bandwidth"),
            py::arg("spill_bandwidth"),
            py::arg("fabric_bandwidth"),
            py::arg("usable_bytes"),
            py::arg("l2_bytes"),
            py::arg("on_chip_bytes"),
            py::arg("sms"),
            py::arg("cluster_size"),
            py::arg("array_width"),
            py::arg("launch_us"),
            py::arg("grid_sync_us"),
            py::arg("cluster_sync_us")
        );
    py::class_<Scenario>(module, "Scenario")
        .def(
            py::init([](double traffic,
                        double serial_steps,
                        double params,
                        double inputs,
                        double outputs,
                        double cache,
                        double work_scale,
                        double sync_scale,
                        double param_copies,
                        double spill_transfers,
                        double tile_side,
                        double split_depth,
                        double split_occupancy) {
                return Scenario{
                    traffic,
                    serial_steps,
                    params,
                    inputs,
                    outputs,
                    cache,
                    work_scale,
                    sync_scale,
                    param_copies,
                    spill_transfers,
                    tile_side,
                    split_depth,
                    split_occupancy
                };
            }),
            py::kw_only(),
            py::arg("traffic"),
            py::arg("serial_steps"),
            py::arg("params"),
            py::arg("inputs"),
            py::arg("outputs"),
            py::arg("cache"),
            py::arg("work_scale"),
            py::arg("sync_scale"),
            py::arg("param_copies"),
            py::arg("spill_transfers"),
            py::arg("tile_side"),
            py::arg("split_depth"),
            py::arg("split_occupancy")
        );
    py::class_<ScheduleConfig>(module, "ScheduleConfig")
        .def(
            py::init([](double tile_m,
                        double tile_n,
                        double tile_k,
                        std::size_t split_k,
                        bool stream_k,
                        double smem_per_cta_bytes,
                        double regs_per_cta_bytes,
                        bool allow_sfu_emulation,
                        bool cross_stage_concurrent,
                        bool apply_mxu_padding) {
                return ScheduleConfig{
                    tile_m,
                    tile_n,
                    tile_k,
                    split_k,
                    stream_k,
                    smem_per_cta_bytes,
                    regs_per_cta_bytes,
                    allow_sfu_emulation,
                    cross_stage_concurrent,
                    apply_mxu_padding
                };
            }),
            py::arg("tile_m") = 0.0,
            py::arg("tile_n") = 0.0,
            py::arg("tile_k") = 0.0,
            py::arg("split_k") = std::size_t{1},
            py::arg("stream_k") = false,
            py::arg("smem_per_cta_bytes") = 0.0,
            py::arg("regs_per_cta_bytes") = 0.0,
            py::arg("allow_sfu_emulation") = true,
            py::arg("cross_stage_concurrent") = false,
            py::arg("apply_mxu_padding") = true
        )
        .def_readwrite("tile_m", &ScheduleConfig::tile_m)
        .def_readwrite("tile_n", &ScheduleConfig::tile_n)
        .def_readwrite("tile_k", &ScheduleConfig::tile_k)
        .def_readwrite("split_k", &ScheduleConfig::split_k)
        .def_readwrite("stream_k", &ScheduleConfig::stream_k)
        .def_readwrite("smem_per_cta_bytes", &ScheduleConfig::smem_per_cta_bytes)
        .def_readwrite("regs_per_cta_bytes", &ScheduleConfig::regs_per_cta_bytes)
        .def_readwrite("allow_sfu_emulation", &ScheduleConfig::allow_sfu_emulation)
        .def_readwrite("cross_stage_concurrent", &ScheduleConfig::cross_stage_concurrent)
        .def_readwrite("apply_mxu_padding", &ScheduleConfig::apply_mxu_padding);
    py::class_<Estimate>(module, "Estimate")
        .def_readonly("tensor", &Estimate::tensor)
        .def_readonly("alu", &Estimate::alu)
        .def_readonly("sfu", &Estimate::sfu)
        .def_readonly("wave_us", &Estimate::wave_us)
        .def_readonly("tensor_us", &Estimate::tensor_us)
        .def_readonly("alu_us", &Estimate::alu_us)
        .def_readonly("sfu_us", &Estimate::sfu_us)
        .def_readonly("memory_us", &Estimate::memory_us)
        .def_readonly("l2_us", &Estimate::l2_us)
        .def_readonly("serial_us", &Estimate::serial_us)
        .def_readonly("sync_us", &Estimate::sync_us)
        .def_readonly("spill_us", &Estimate::spill_us)
        .def_readonly("fabric_us", &Estimate::fabric_us)
        .def_readonly("wave_efficiency", &Estimate::wave_efficiency)
        .def_readonly("cluster_capacity", &Estimate::cluster_capacity)
        .def_readonly("total_params", &Estimate::total_params)
        .def_readonly("working_set", &Estimate::working_set)
        .def_readonly("required", &Estimate::required)
        .def_readonly("spill", &Estimate::spill)
        .def_readonly("chips", &Estimate::chips)
        .def_readonly("grid_syncs", &Estimate::grid_syncs)
        .def_readonly("cluster_syncs", &Estimate::cluster_syncs)
        .def_readonly("l2_resident", &Estimate::l2_resident)
        .def_readonly("alu_sfu_farkas_us", &Estimate::alu_sfu_farkas_us)
        .def_readonly("ktier_cold_us", &Estimate::ktier_cold_us)
        .def_readonly("ktier_warm_us", &Estimate::ktier_warm_us)
        .def_readonly("uncond_spill_us", &Estimate::uncond_spill_us)
        .def_readonly("uncond_cold_floor_us", &Estimate::uncond_cold_floor_us)
        .def_readonly("uncond_warm_floor_us", &Estimate::uncond_warm_floor_us)
        .def_readonly("sched_floor_us", &Estimate::sched_floor_us)
        .def_readonly("mxu_ws_efficiency", &Estimate::mxu_ws_efficiency)
        .def_readonly("mixed_tc_us", &Estimate::mixed_tc_us)
        .def_readonly("mixed_alu_us", &Estimate::mixed_alu_us)
        .def_readonly("schedule_feasible", &Estimate::schedule_feasible);
    py::class_<Plan>(module, "Plan")
        .def(py::init<const py::list&>(), py::arg("stages"))
        .def(
            "evaluate",
            &Plan::evaluate,
            py::arg("machine"),
            py::arg("scenario"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "evaluate_schedule",
            &Plan::evaluate_schedule,
            py::arg("machine"),
            py::arg("scenario"),
            py::arg("schedule"),
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
