#include "proofline/evidence/ptx_transactions.hpp"
#include "integer.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_ptx_transactions(py::module_& module) {
    using namespace proofline::ptx;
    py::enum_<TransactionKind>(module, "Kind")
        .value("INIT", TransactionKind::Init)
        .value("EXPECT", TransactionKind::Expect)
        .value("DELIVER", TransactionKind::Deliver)
        .value("ARRIVE", TransactionKind::Arrive)
        .value("WAIT", TransactionKind::Wait)
        .value("SYNC", TransactionKind::Synchronize);
    py::enum_<PredicateKind>(module, "Predicate")
        .value("THREAD", PredicateKind::Thread)
        .value("UNIFORM", PredicateKind::Uniform)
        .value("CONSTANT", PredicateKind::Constant);
    py::enum_<TransactionIssue>(module, "Issue")
        .value("NO_TRANSFER", TransactionIssue::NoTransfer)
        .value("RUNTIME_EXPECTED", TransactionIssue::RuntimeExpected)
        .value("RUNTIME_WAIT", TransactionIssue::RuntimeWait)
        .value("UNPROVED_WAIT", TransactionIssue::UnprovedWait)
        .value("SHORTFALL", TransactionIssue::Shortfall)
        .value("RUNTIME_DELIVERY", TransactionIssue::RuntimeDelivery)
        .value("UNPROVED_TOTAL", TransactionIssue::UnprovedTotal)
        .value("MISMATCH", TransactionIssue::Mismatch)
        .value("NO_PRODUCER", TransactionIssue::NoProducer)
        .value("MISSING_ARRIVALS", TransactionIssue::MissingArrivals)
        .value("INSUFFICIENT_ARRIVALS", TransactionIssue::InsufficientArrivals)
        .value("CONDITIONAL_ARRIVALS", TransactionIssue::ConditionalArrivals)
        .value("NO_EPOCH_PRODUCER", TransactionIssue::NoEpochProducer)
        .value("INSUFFICIENT_TOTAL", TransactionIssue::InsufficientTotal)
        .value("AMBIGUOUS_PHASE", TransactionIssue::AmbiguousPhase);
    py::class_<Participant>(module, "Guard")
        .def(
            py::init<
                std::string,
                std::optional<std::size_t>,
                std::optional<Block>,
                bool,
                PredicateKind,
                bool
            >()
        );
    py::class_<TransactionSite>(module, "Site")
        .def(
            py::init<
                std::size_t,
                TransactionKind,
                std::vector<BarrierId>,
                std::optional<Count>,
                std::vector<Participant>,
                Count,
                std::optional<Count>
            >()
        );
    py::class_<TransactionFinding>(module, "Finding")
        .def_readonly("issue", &TransactionFinding::issue)
        .def_property_readonly("unproved", &TransactionFinding::unproved)
        .def_readonly("instruction", &TransactionFinding::instruction)
        .def_readonly("barrier", &TransactionFinding::barrier)
        .def_property_readonly(
            "mismatch",
            [](const TransactionFinding& finding) -> std::optional<std::pair<Count, Count>> {
                if (!finding.mismatch)
                    return std::nullopt;
                return std::pair{finding.mismatch->expected, finding.mismatch->delivered};
            }
        )
        .def_property_readonly(
            "progress",
            [](const TransactionFinding& finding)
                -> std::optional<std::tuple<Count, Count, Count>> {
                if (!finding.progress)
                    return std::nullopt;
                return std::tuple{
                    finding.progress->phase,
                    finding.progress->required,
                    finding.progress->arrived
                };
            }
        );
    py::class_<TransactionAudit>(module, "Audit")
        .def_readonly("findings", &TransactionAudit::findings)
        .def_readonly("instructions", &TransactionAudit::instructions)
        .def_readonly("program_edges", &TransactionAudit::program_edges)
        .def_readonly("dependency_edges", &TransactionAudit::dependency_edges)
        .def_property_readonly(
            "ranks",
            [](const TransactionAudit& result) { return result.ranks.levels; }
        )
        .def_property_readonly("cycle_node", [](const TransactionAudit& result) {
            return result.ranks.cycle_node;
        });
    module.def(
        "check",
        [](const SiteProgram& program,
           const std::vector<TransactionSite>& sites,
           const std::vector<std::size_t>& spin_loops) {
            return check_transactions(program, sites, spin_loops);
        },
        py::arg("program"),
        py::arg("sites"),
        py::arg("spin_loops"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
