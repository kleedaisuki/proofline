#include "proofline/training.hpp"

#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
namespace {
using namespace proofline::training;

py::tuple
point(const Bound& bound) {
    const auto peak = std::max_element(bound.ceilings.begin(), bound.ceilings.end());
    return py::make_tuple(
        *peak,
        peak - bound.ceilings.begin(),
        bound.peak,
        bound.spill > 0.,
        bound.evicted
    );
}

py::list
sweep_points(const Resources& capacity, const Job& job, std::size_t count, bool share_weights) {
    Curve curve;
    {
        py::gil_scoped_release release;
        curve = sweep(capacity, job, count, share_weights);
    }
    py::list result;
    for (const auto& [independent, packed] : curve) {
        result.append(py::make_tuple(point(independent), point(packed)));
    }
    return result;
}
} // namespace

void
bind_training(py::module_& m) {
    using namespace proofline::training;
    using py::arg;
    py::class_<Resources>(m, "Resources")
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
            >(),
            arg("tensor_rate"),
            arg("alu_rate"),
            arg("sfu_rate"),
            arg("hbm_rate"),
            arg("l2_rate"),
            arg("host_rate"),
            arg("l2_budget"),
            arg("vram_budget"),
            arg("context_bytes"),
            arg("graph_step"),
            arg("eager_step")
        );
    py::class_<Job>(m, "Job")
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
                double
            >(),
            arg("tensor"),
            arg("alu"),
            arg("sfu"),
            arg("cold"),
            arg("reused"),
            arg("shared"),
            arg("host"),
            arg("working_set"),
            arg("peak"),
            arg("shared_static"),
            arg("critical"),
            arg("kernels")
        )
        .def_readonly("tensor", &Job::tensor)
        .def_readonly("alu", &Job::alu)
        .def_readonly("sfu", &Job::sfu)
        .def_readonly("cold", &Job::cold)
        .def_readonly("reused", &Job::reused)
        .def_readonly("shared", &Job::shared)
        .def_readonly("host", &Job::host)
        .def_readonly("working_set", &Job::working_set)
        .def_readonly("peak", &Job::peak)
        .def_readonly("shared_static", &Job::shared_static)
        .def_readonly("critical", &Job::critical)
        .def_readonly("kernels", &Job::kernels);
    py::class_<Bound>(m, "Bound")
        .def_readonly("ceilings", &Bound::ceilings)
        .def_readonly("serial", &Bound::serial)
        .def_readonly("launch", &Bound::launch)
        .def_readonly("peak", &Bound::peak)
        .def_readonly("spill", &Bound::spill)
        .def_readonly("evicted", &Bound::evicted);
    m.def(
        "concurrent",
        [](const Resources& capacity,
           const std::vector<Job>& jobs,
           bool packed,
           bool share_weights) { return concurrent(capacity, jobs, packed, share_weights); },
        arg("capacity"),
        arg("jobs"),
        arg("packed"),
        arg("share_weights"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("sweep", &sweep_points, arg("capacity"), arg("job"), arg("count"), arg("share_weights"));
    py::class_<Probe>(m, "Probe")
        .def(py::init<double, double, double>(), arg("work"), arg("traffic"), arg("activations"));
    py::class_<BatchFit>(m, "BatchFit")
        .def_readonly("activation_slope", &BatchFit::activation_slope)
        .def_readonly("activation_intercept", &BatchFit::activation_intercept)
        .def_readonly("store_limit", &BatchFit::store_limit)
        .def_readonly("remat_limit", &BatchFit::remat_limit)
        .def_readonly("saturation", &BatchFit::saturation)
        .def_readonly("store_rate", &BatchFit::store_rate)
        .def_readonly("remat_rate", &BatchFit::remat_rate);
    m.def(
        "fit_batches",
        [](const Probe& one,
           const Probe& two,
           double compute_rate,
           double bandwidth,
           double serial,
           double clip,
           double optimizer,
           double free_bytes,
           double keep_fraction,
           double remat_work_ratio,
           double remat_extra_traffic,
           const std::vector<double>& candidates,
           double reference_batch,
           double target_fraction,
           double current_batch,
           double probe_ratio) {
            return fit_batches(
                one,
                two,
                compute_rate,
                bandwidth,
                serial,
                clip,
                optimizer,
                free_bytes,
                keep_fraction,
                remat_work_ratio,
                remat_extra_traffic,
                candidates,
                reference_batch,
                target_fraction,
                current_batch,
                probe_ratio
            );
        },
        arg("one"),
        arg("two"),
        arg("compute_rate"),
        arg("bandwidth"),
        arg("serial"),
        arg("clip"),
        arg("optimizer"),
        arg("free_bytes"),
        arg("keep_fraction"),
        arg("remat_work_ratio"),
        arg("remat_extra_traffic"),
        arg("candidates"),
        arg("reference_batch"),
        arg("target_fraction"),
        arg("current_batch"),
        arg("probe_ratio"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
