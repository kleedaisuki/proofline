#include "proofline/kernels/dispatch.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;

LaunchBackend
backend(py::handle row) {
    return {
        row.attr("compute").cast<double>(),
        row.attr("memory").cast<double>(),
        row.attr("pdl_compute").cast<std::optional<double>>(),
        row.attr("cpu").cast<bool>()
    };
}

struct StackCatalog {
    LaunchBackend baseline;
    std::vector<LaunchStack> options;

    StackCatalog(py::handle reference, py::sequence pairs)
        : baseline(backend(reference)) {
        for (const py::handle row : pairs) {
            const py::tuple entry = py::cast<py::tuple>(row);
            const py::handle host = entry[2];
            const LaunchHost costs{
                host.attr("timing").cast<std::string>() == "eager",
                host.attr("cpu_us").cast<double>(),
                host.attr("cpu_static_us").cast<std::optional<double>>(),
                host.attr("static_factor").cast<double>(),
                host.attr("extra_us").cast<double>(),
                host.attr("replay").cast<bool>(),
                host.attr("pdl").cast<bool>(),
                host.attr("overlap").cast<double>()
            };
            options.push_back({costs, backend(entry[3])});
        }
    }
};

py::tuple
compare(
    const StackCatalog& catalog,
    const LaunchTarget& target,
    double kernel_us,
    double count,
    bool fixed,
    bool compute,
    double bytes,
    double flops,
    double gpu_bandwidth,
    double gpu_flops,
    double cpu_bandwidth,
    double cpu_flops
) {
    StackComparison result;
    {
        py::gil_scoped_release release;
        result = compare_stacks(
            target,
            {kernel_us,
             count,
             fixed,
             compute,
             bytes,
             flops,
             gpu_bandwidth,
             gpu_flops,
             cpu_bandwidth,
             cpu_flops},
            catalog.baseline,
            catalog.options
        );
    }
    py::list rows;
    constexpr std::array reasons{"", "static_gpu", "pdl"};
    for (const StackEstimate& r : result.ranked) {
        rows.append(
            py::make_tuple(
                r.source,
                reasons[static_cast<std::size_t>(r.barrier)],
                r.dispatch_us,
                r.efficiency,
                r.timing.body,
                r.timing.overlap,
                r.timing.wall,
                r.speedup
            )
        );
    }
    return py::make_tuple(result.winner, rows);
}

py::tuple
evaluate(
    const LaunchTarget& target,
    const LaunchPolicy& policy,
    double kernel_us,
    double count,
    bool fixed,
    bool sync,
    bool homogeneous,
    bool persistent,
    std::optional<double> shared_kib,
    std::optional<double> registers
) {
    const LaunchPlan plan = plan_launch(
        target,
        policy,
        {kernel_us, count, fixed, sync, homogeneous, persistent, shared_kib, registers}
    );
    constexpr std::array reasons{
        "",
        "sync",
        "graph",
        "pdl",
        "single",
        "homogeneous",
        "persistent",
        "shared",
        "registers"
    };
    constexpr std::array priorities{
        "FIX_LAUNCH_FIRST",
        "JOINT_LAUNCH_AND_KERNEL",
        "FOCUS_INNER_KERNEL"
    };
    py::list rows;
    for (const RegimeEstimate& r : plan.regimes)
        rows.append(
            py::make_tuple(
                reasons[static_cast<std::size_t>(r.barrier)],
                r.wall_us,
                r.overhead_us,
                r.tax_pct,
                r.speedup
            )
        );
    return py::make_tuple(
        plan.best,
        plan.body_us,
        plan.launch_dominates,
        plan.kernel_gain_pct,
        plan.launch_gain_pct,
        priorities[static_cast<std::size_t>(plan.priority)],
        rows
    );
}
} // namespace

void
bind_dispatch(py::module_& m) {
    using namespace proofline::kernels;
    py::class_<LaunchTarget>(m, "LaunchTarget")
        .def(py::init<double, double, double, double, double, bool, bool>());
    py::class_<LaunchPolicy>(m, "LaunchPolicy")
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
                double
            >()
        );
    py::class_<StackCatalog>(m, "StackCatalog")
        .def(py::init<py::handle, py::sequence>())
        .def("compare", &compare);
    m.def("plan_launch", &evaluate);
}
} // namespace proofline::bindings
