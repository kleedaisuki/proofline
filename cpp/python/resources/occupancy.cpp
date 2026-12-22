#include "proofline/occupancy.hpp"
#include <pybind11/pybind11.h>

namespace proofline::bindings {
namespace py = pybind11;
using namespace proofline::occupancy;

void
bind_occupancy(py::module_& m) {
    py::class_<Limits>(m, "Limits")
        .def(
            py::init<
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                Count,
                double,
                double,
                bool
            >(),
            py::arg("warp_size"),
            py::arg("max_warps"),
            py::arg("max_ctas"),
            py::arg("max_threads"),
            py::arg("max_registers_per_thread"),
            py::arg("max_registers_per_cta"),
            py::arg("register_words"),
            py::arg("partitions"),
            py::arg("register_quantum"),
            py::arg("smem_quantum"),
            py::arg("smem_reservation"),
            py::arg("smem_per_cta"),
            py::arg("smem_per_sm"),
            py::arg("supported")
        );
    m.def("allocated_registers", &allocated_registers);
    m.def("evaluate", [](const Limits& limits, Count registers, Count threads, double smem_bytes) {
        const Result r = evaluate(limits, {registers, threads, smem_bytes});
        py::list reasons;
        for (const std::string_view reason : limiters(limits, r)) {
            if (reason.empty())
                break;
            reasons.append(py::str(reason));
        }
        // Keep the hot call to one crossing; rates and limits are unrounded.
        return py::make_tuple(
            r.warps_per_cta,
            r.allocated_smem,
            r.allocated_registers_per_warp,
            r.quantized_regs,
            r.max_by_warps,
            r.max_by_registers,
            r.max_by_smem,
            r.resident_ctas,
            r.active_warps,
            r.next_reg_cliff,
            r.occupancy_pct,
            r.threads_exceeded,
            r.registers_exceeded,
            r.smem_exceeded,
            r.infeasible,
            reasons
        );
    });
    m.def("inflight", [](double bytes, double bandwidth, double latency_seconds, Count active_sms) {
        const Inflight r = inflight(bytes, bandwidth, latency_seconds, active_sms);
        return py::make_tuple(r.rate, r.required, r.ratio, r.sufficient);
    });
}
} // namespace proofline::bindings
