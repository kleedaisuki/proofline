#include <proofline/evidence/ptx_sync.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_ptx_sync(py::module_& m) {
    using namespace proofline::ptx;
    py::enum_<SyncOp>(m, "SyncOp")
        .value("Other", SyncOp::Other)
        .value("Dead", SyncOp::Dead)
        .value("MbarInit", SyncOp::MbarInit)
        .value("MbarInval", SyncOp::MbarInval)
        .value("Publish", SyncOp::Publish)
        .value("MbarArrive", SyncOp::MbarArrive)
        .value("MbarWait", SyncOp::MbarWait)
        .value("ClusterArrive", SyncOp::ClusterArrive)
        .value("ClusterWait", SyncOp::ClusterWait)
        .value("Write", SyncOp::Write)
        .value("AsyncCopy", SyncOp::AsyncCopy)
        .value("Read", SyncOp::Read)
        .value("Bulk", SyncOp::Bulk)
        .value("TmaLoad", SyncOp::TmaLoad)
        .value("TmaStore", SyncOp::TmaStore)
        .value("SharedFence", SyncOp::SharedFence)
        .value("Barrier", SyncOp::Barrier)
        .value("Wgmma", SyncOp::Wgmma)
        .value("Commit", SyncOp::Commit)
        .value("Wait", SyncOp::Wait)
        .value("WgmmaFence", SyncOp::WgmmaFence)
        .value("TcgenMma", SyncOp::TcgenMma)
        .value("TcgenCommit", SyncOp::TcgenCommit)
        .value("Load", SyncOp::Load)
        .value("Store", SyncOp::Store)
        .value("WaitLoad", SyncOp::WaitLoad)
        .value("WaitStore", SyncOp::WaitStore);
    py::enum_<Leader>(m, "Leader")
        .value("Proven", Leader::Proven)
        .value("Assumed1D", Leader::Assumed1D)
        .value("Violated", Leader::Violated)
        .value("Dead", Leader::Dead);
    py::enum_<Hazard>(m, "Hazard")
        .value("LoadUse", Hazard::LoadUse)
        .value("LoadSync", Hazard::LoadSync)
        .value("StoreClobber", Hazard::StoreClobber)
        .value("StoreSync", Hazard::StoreSync)
        .value("WgmmaUse", Hazard::WgmmaUse)
        .value("WgmmaSync", Hazard::WgmmaSync)
        .value("Bulk", Hazard::Bulk)
        .value("Proxy", Hazard::Proxy)
        .value("NonUnique", Hazard::NonUnique)
        .value("DeadInit", Hazard::DeadInit)
        .value("Assumed1D", Hazard::Assumed1D)
        .value("Reinit", Hazard::Reinit)
        .value("Uninitialized", Hazard::Uninitialized)
        .value("Unpublished", Hazard::Unpublished)
        .value("Nested", Hazard::Nested);
    py::class_<Predicate>(m, "Predicate").def(py::init<std::size_t, bool, bool, bool>());
    py::class_<GuardedEdge>(m, "GuardedEdge").def(py::init<Block, Block, Predicate>());
    py::class_<SharedAccess>(m, "SharedAccess")
        .def(py::init<std::string, std::optional<std::pair<std::int64_t, std::int64_t>>, bool>());
    py::class_<SyncSite>(m, "SyncSite")
        .def(py::init<SyncOp>())
        .def_readwrite("op", &SyncSite::op)
        .def_readwrite("guard", &SyncSite::guard)
        .def_readwrite("reads", &SyncSite::reads)
        .def_readwrite("writes", &SyncSite::writes)
        .def_readwrite("pending", &SyncSite::pending)
        .def_readwrite("accesses", &SyncSite::accesses)
        .def_readwrite("full_barrier", &SyncSite::full_barrier)
        .def_readwrite("keep", &SyncSite::keep)
        .def_readwrite("barriers", &SyncSite::barriers)
        .def_readwrite("leader", &SyncSite::leader)
        .def_readwrite("issuer", &SyncSite::issuer)
        .def_readwrite("conditional_leader", &SyncSite::conditional_leader)
        .def_readwrite("thread_selector", &SyncSite::thread_selector);
    py::class_<SyncFinding>(m, "SyncFinding")
        .def_readonly("hazard", &SyncFinding::hazard)
        .def_readonly("site", &SyncFinding::site)
        .def_readonly("origin", &SyncFinding::origin)
        .def_readonly("barrier", &SyncFinding::barrier)
        .def_readonly("registers", &SyncFinding::registers);
    py::class_<SyncReport>(m, "SyncReport")
        .def_readonly("findings", &SyncReport::findings)
        .def_readonly("steps", &SyncReport::steps)
        .def_readonly("converged", &SyncReport::converged);
    m.def(
        "check_synchronization",
        [](const SiteProgram& program,
           const std::vector<SyncSite>& sites,
           const std::vector<GuardedEdge>& branches,
           bool single_thread,
           std::size_t budget) {
            return check_synchronization(program, sites, branches, single_thread, budget);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
