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

// Own the converted rows across hardware and phase sweeps.
struct Plan {
    std::vector<Stage> stages;

    explicit Plan(const py::list& rows) {
        stages.reserve(rows.size());
        for (const py::handle row : rows) {
            stages.push_back(std::make_from_tuple<Stage>(row.cast<StageRow>()));
        }
    }

    Estimate
    evaluate(const Machine& machine, const Scenario& scenario) const {
        return microarch::evaluate(stages, machine, scenario);
    }
};
} // namespace

void
bind_microarch(py::module_& module) {
    py::class_<Machine>(module, "Machine")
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
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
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
                double,
                double,
                double,
                double
            >(),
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
        .def_readonly("l2_resident", &Estimate::l2_resident);
    py::class_<Plan>(module, "Plan")
        .def(py::init<const py::list&>(), py::arg("stages"))
        .def(
            "evaluate",
            &Plan::evaluate,
            py::arg("machine"),
            py::arg("scenario"),
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
