#include "proofline/transformation/checkpoints.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_checkpoints(py::module_& m) {
    using namespace proofline::transformation::checkpoints;
    py::class_<Block>(m, "Block")
        .def(
            py::init<std::uint64_t, std::uint64_t, double, bool>(),
            py::arg("saved_bytes"),
            py::arg("checkpoint_bytes"),
            py::arg("recompute_seconds"),
            py::arg("eligible")
        )
        .def_readonly("saved_bytes", &Block::saved_bytes)
        .def_readonly("checkpoint_bytes", &Block::checkpoint_bytes)
        .def_readonly("recompute_seconds", &Block::recompute_seconds)
        .def_readonly("eligible", &Block::eligible);
    py::class_<Plan>(m, "Plan")
        .def_property_readonly("feasible", &Plan::feasible)
        .def_readonly("baseline_bytes", &Plan::baseline_bytes)
        .def_readonly("selected_bytes", &Plan::selected_bytes)
        .def_readonly("recompute_seconds", &Plan::recompute_seconds)
        .def_readonly("indices", &Plan::indices)
        .def_property_readonly("reason", [](const Plan& p) {
            switch (p.reason) {
            case Reason::BaselineFits:
                return "baseline_fits";
            case Reason::BudgetSatisfied:
                return "budget_satisfied";
            case Reason::BudgetInfeasible:
                return "budget_infeasible";
            case Reason::MinimumMemory:
                return "minimum_memory";
            }
            throw std::logic_error("Unknown checkpoint outcome");
        });
    m.def(
        "plan",
        [](const std::vector<Block>& blocks,
           std::optional<std::uint64_t> budget,
           bool minimize_memory,
           std::uint64_t fixed) { return plan(blocks, budget, minimize_memory, fixed); },
        py::arg("blocks"),
        py::arg("memory_budget_bytes"),
        py::arg("minimize_memory"),
        py::arg("fixed_bytes") = 0,
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
