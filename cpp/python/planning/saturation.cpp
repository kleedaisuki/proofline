#include "proofline/planning/saturation.hpp"
#include "proofline/decimal.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {

// Materialize the complete public curve at once. Per-attribute access through
// pybind11 on three wrapped objects per row dominates the prefix sweep.
py::list
packing_rows(const planning::saturation::PackingPlan& plan) {
    constexpr double gib = 1024. * 1024. * 1024.;
    py::list rows(plan.curve.size());
    std::size_t i = 0;
    for (const auto& [mp, packed] : plan.curve) {
        rows[i++] = py::make_tuple(
            decimal::round_scaled(mp.seconds * 1e6, 1000.),
            mp.samples_per_second,
            decimal::round_scaled(mp.peak / gib, 1000.),
            mp.spill,
            mp.bottleneck,
            decimal::round_scaled(packed.seconds * 1e6, 1000.),
            packed.samples_per_second,
            decimal::round_scaled(packed.peak / gib, 1000.),
            mp.evicted
        );
    }
    return rows;
}

} // namespace

void
bind_saturation(py::module_& m) {
    using namespace proofline::planning::saturation;
    using py::arg;
    py::class_<Update>(m, "Update")
        .def(py::init<double, double, double>(), arg("state"), arg("traffic"), arg("work"))
        .def_readonly("state", &Update::state)
        .def_readonly("traffic", &Update::traffic)
        .def_readonly("work", &Update::work);
    py::class_<PackingPolicy>(m, "PackingPolicy")
        .def(py::init<std::size_t, double>(), arg("max_jobs"), arg("min_gain"));
    py::class_<ConcurrentSummary>(m, "ConcurrentSummary")
        .def_readonly("bottleneck", &ConcurrentSummary::bottleneck)
        .def_readonly("seconds", &ConcurrentSummary::seconds)
        .def_readonly("eager", &ConcurrentSummary::eager)
        .def_readonly("speedup", &ConcurrentSummary::speedup)
        .def_readonly("slower", &ConcurrentSummary::slower)
        .def_readonly("throughput", &ConcurrentSummary::throughput)
        .def_readonly("eager_throughput", &ConcurrentSummary::eager_throughput);
    py::class_<Workload>(m, "Workload")
        .def(
            py::init<std::string, bool, double, training::Job>(),
            arg("weights"),
            arg("inference"),
            arg("samples"),
            arg("demand")
        );
    py::class_<CoSchedule>(m, "CoSchedule")
        .def_readonly("bound", &CoSchedule::bound)
        .def_readonly("summary", &CoSchedule::summary)
        .def_readonly("shared_weights", &CoSchedule::shared_weights);
    m.def(
        "co_schedule",
        [](const training::Resources& capacity,
           const std::vector<Workload>& workloads,
           bool packed,
           double serial_tolerance) {
            return co_schedule(capacity, workloads, packed, serial_tolerance);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    py::class_<PackingChoice>(m, "PackingChoice")
        .def_readonly("jobs", &PackingChoice::jobs)
        .def_readonly("samples_per_second", &PackingChoice::samples_per_second);
    py::class_<PackingPlan>(m, "PackingPlan")
        .def_property_readonly("rows", &packing_rows)
        .def_readonly("independent", &PackingPlan::independent)
        .def_readonly("packed", &PackingPlan::packed);
    py::class_<Load>(m, "Load").def(
        py::init<double, double, double, double, double>(),
        arg("parameters"),
        arg("trainable"),
        arg("buffers"),
        arg("element_bytes"),
        arg("update_tensors")
    );
    py::class_<UpdatePolicy>(m, "UpdatePolicy")
        .def(
            py::init<double, double, double, double>(),
            arg("eager_launches"),
            arg("fused_launches"),
            arg("clip_work"),
            arg("unfused_traffic_ratio")
        );
    py::class_<Operator>(m, "Operator")
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                std::optional<std::array<double, 3>>
            >(),
            arg("tensor"),
            arg("alu"),
            arg("sfu"),
            arg("forward"),
            arg("backward"),
            arg("gemm")
        );
    py::class_<Work>(m, "Work")
        .def_readonly("tensor_work", &Work::tensor_work)
        .def_readonly("alu_work", &Work::alu_work)
        .def_readonly("sfu_work", &Work::sfu_work)
        .def_readonly("mean_occupancy", &Work::mean_occupancy);
    py::class_<ModuleProfile>(m, "ModuleProfile")
        .def(
            py::init<Work, double, double, double, double, double, double, double, double>(),
            arg("work"),
            arg("forward_bytes"),
            arg("resident_bytes"),
            arg("backward_bytes"),
            arg("activation_bytes"),
            arg("input_transfer"),
            arg("execution"),
            arg("eager"),
            arg("kernels")
        );
    py::class_<ModuleJob>(m, "ModuleJob")
        .def_readonly("demand", &ModuleJob::demand)
        .def_readonly("eager", &ModuleJob::eager);
    py::class_<StepProfile>(m, "StepProfile")
        .def(
            py::init<double, double, double, double, double, double, double>(),
            arg("batch"),
            arg("work"),
            arg("input_bytes"),
            arg("stages"),
            arg("forward"),
            arg("backward"),
            arg("eager")
        );
    py::class_<Loop>(m, "Loop").def(
        py::init<double, bool, bool, bool, bool, bool, bool, double>(),
        arg("accumulation"),
        arg("clip"),
        arg("sync_free_clip"),
        arg("fused_update"),
        arg("pinned"),
        arg("sync_item"),
        arg("locked_batch"),
        arg("cpu_per_sample")
    );
    py::class_<Scaling>(m, "Scaling")
        .def(
            py::init<
                std::vector<double>,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
            arg("batches"),
            arg("target_fraction"),
            arg("reference_ratio"),
            arg("probe_ratio"),
            arg("keep_min"),
            arg("keep_max"),
            arg("remat_work_ratio"),
            arg("remat_extra_traffic"),
            arg("remat_min_gain")
        );
    py::class_<Overheads>(m, "Overheads")
        .def(
            py::init<double, double, double, double, double, double, double, double>(),
            arg("sync"),
            arg("clip_traffic_ratio"),
            arg("optimizer_traffic_ratio"),
            arg("pageable_bandwidth_fraction"),
            arg("pageable_overhead"),
            arg("compile_threshold"),
            arg("optimizer_threshold"),
            arg("packing_threshold_pct")
        );
    py::class_<Request>(m, "Request")
        .def(
            py::init<
                training::Resources,
                double,
                bool,
                Load,
                Update,
                UpdatePolicy,
                StepProfile,
                Loop,
                training::Probe,
                training::Probe,
                double,
                Scaling,
                Overheads,
                training::Job,
                PackingPolicy
            >(),
            arg("capacity"),
            arg("compute_rate"),
            arg("unified"),
            arg("load"),
            arg("update"),
            arg("update_policy"),
            arg("step"),
            arg("loop"),
            arg("one"),
            arg("two"),
            arg("critical_steps"),
            arg("scaling"),
            arg("overheads"),
            arg("seed"),
            arg("packing")
        );
    py::class_<Timing>(m, "Timing")
        .def_readonly("clip", &Timing::clip)
        .def_readonly("optimizer", &Timing::optimizer)
        .def_readonly("pinned", &Timing::pinned)
        .def_readonly("current", &Timing::current)
        .def_readonly("compiled", &Timing::compiled)
        .def_readonly("current_mfu_pct", &Timing::current_mfu_pct)
        .def_readonly("compiled_mfu_pct", &Timing::compiled_mfu_pct)
        .def_readonly("min_accumulation", &Timing::min_accumulation)
        .def_readonly("min_loader_rate", &Timing::min_loader_rate);
    py::class_<Actions>(m, "Actions")
        .def_readonly("compile", &Actions::compile)
        .def_readonly("fuse_optimizer", &Actions::fuse_optimizer)
        .def_readonly("remove_sync", &Actions::remove_sync)
        .def_readonly("target_batch", &Actions::target_batch)
        .def_readonly("checkpoint", &Actions::checkpoint)
        .def_readonly("pack_seeds", &Actions::pack_seeds);
    py::class_<Plan>(m, "Plan")
        .def_readonly("timing", &Plan::timing)
        .def_readonly("fit", &Plan::fit)
        .def_readonly("static_bytes", &Plan::static_bytes)
        .def_readonly("total_bytes", &Plan::total_bytes)
        .def_readonly("fits", &Plan::fits)
        .def_readonly("recommend_remat", &Plan::recommend_remat)
        .def_readonly("packing", &Plan::packing)
        .def_readonly("actions", &Plan::actions);

    m.def("optimizer_update", &optimizer_update);
    m.def("summarize", &summarize);
    m.def(
        "aggregate",
        [](const std::vector<Operator>& ops, bool train, bool ieee, double gemm_tile, double sms) {
            return aggregate(ops, train, ieee, gemm_tile, sms);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("project", &project);
    m.def("pack", &pack, py::call_guard<py::gil_scoped_release>());
    m.def("analyze", &analyze, py::call_guard<py::gil_scoped_release>());
}
} // namespace proofline::bindings
