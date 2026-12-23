#include "proofline/kernels/refinement.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_refinement(py::module_& m) {
    using namespace kernels::refinement;
    py::class_<Evidence>(m, "Evidence")
        .def(py::init<>())
        .def_readwrite("ptx_errors", &Evidence::ptx_errors)
        .def_readwrite("verifier_failed", &Evidence::verifier_failed)
        .def_readwrite("benchmark_failed", &Evidence::benchmark_failed)
        .def_readwrite("diagnosed_error", &Evidence::diagnosed_error)
        .def_readwrite("nondeterministic", &Evidence::nondeterministic)
        .def(
            "compiled",
            [](Evidence& e, const std::vector<std::pair<bool, int>>& row) {
                e.compiled.clear();
                for (auto [spill, regs] : row)
                    e.compiled.push_back({spill, regs});
            }
        )
        .def_readwrite("local_memory", &Evidence::local_memory)
        .def_readwrite("vector_share_pct", &Evidence::vector_share_pct)
        .def_readwrite("bank_conflicts", &Evidence::bank_conflicts)
        .def_readwrite("sectors", &Evidence::sectors)
        .def_readwrite("long_scoreboard_pct", &Evidence::long_scoreboard_pct)
        .def_readwrite("mio_throttle_pct", &Evidence::mio_throttle_pct)
        .def_readwrite("wave_efficiency", &Evidence::wave_efficiency)
        .def_readwrite("measured_us", &Evidence::measured_us);
    py::enum_<Action>(m, "Action")
        .value("PTX", Action::Ptx)
        .value("PARSE", Action::Parse)
        .value("NUMERICS", Action::Numerics)
        .value("LOCATE", Action::Locate)
        .value("LAUNCH", Action::Launch)
        .value("COMPILED_SPILL", Action::CompiledSpill)
        .value("OCCUPANCY", Action::Occupancy)
        .value("LOCAL_SPILL", Action::LocalSpill)
        .value("VECTORIZE", Action::Vectorize)
        .value("SWIZZLE", Action::Swizzle)
        .value("COALESCE", Action::Coalesce)
        .value("PIPELINE", Action::Pipeline)
        .value("FAST_MATH", Action::FastMath)
        .value("SPLIT", Action::Split);
    py::class_<Schedule>(m, "Schedule")
        .def(
            py::init<
                std::optional<int>,
                std::optional<int>,
                std::optional<int>,
                std::optional<int>
            >()
        )
        .def_readonly("rows", &Schedule::rows)
        .def_readonly("registers", &Schedule::registers)
        .def_readonly("stages", &Schedule::stages)
        .def_readonly("split_k", &Schedule::split_k);
    py::class_<Step>(m, "Step")
        .def_readonly("action", &Step::action)
        .def_readonly("priority", &Step::priority)
        .def_readonly("source", &Step::source)
        .def_readonly("saved_us", &Step::saved_us)
        .def_readonly("before", &Step::before)
        .def_readonly("after", &Step::after);
    py::enum_<Goal>(m, "Goal")
        .value("FIX_CORRECTNESS_FIRST", Goal::Correctness)
        .value("STOP_NEAR_MODEL_FLOOR", Goal::Converged)
        .value("APPLY_TOP_MUTATIONS", Goal::Apply)
        .value("COLLECT_HARDWARE_EVIDENCE", Goal::Measure);
    py::class_<Plan>(m, "Plan")
        .def_readonly("goal", &Plan::goal)
        .def_readonly("efficiency", &Plan::efficiency)
        .def_readonly("headroom", &Plan::headroom)
        .def_readonly("steps", &Plan::steps)
        .def_readonly("blocked_by_ptx", &Plan::blocked_by_ptx)
        .def_readonly("deterministic_reduction", &Plan::deterministic_reduction)
        .def_readonly("persistent", &Plan::persistent);
    py::class_<LaunchReview>(m, "LaunchReview").def(py::init<double, double, double, bool, bool>());
    py::class_<Policy>(m, "Policy").def(py::init<double, double, double, int, std::vector<int>>());
    m.def("refine", &refine);
}
} // namespace proofline::bindings
