#include "proofline/planning/parallel.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_parallel(py::module_& m) {
    using namespace planning::parallel;
    using py::arg;

    py::enum_<Phase>(m, "Phase")
        .value("PREFILL", Phase::prefill)
        .value("DECODE", Phase::decode)
        .value("BOTH", Phase::both);
    py::enum_<Objective>(m, "Objective")
        .value("THROUGHPUT", Objective::throughput)
        .value("LATENCY", Objective::latency)
        .value("PARETO", Objective::pareto);
    py::class_<Strategy>(m, "Strategy")
        .def(
            py::init<Count, Count, Count, Count, Count, Count, Count, bool, bool, bool, double>(),
            arg("dp"),
            arg("tp"),
            arg("pp"),
            arg("cp"),
            arg("ep"),
            arg("microbatches"),
            arg("zero"),
            arg("sequence"),
            arg("symmetric"),
            arg("async_tp"),
            arg("skew")
        )
        .def_readonly("dp", &Strategy::dp)
        .def_readonly("tp", &Strategy::tp)
        .def_readonly("pp", &Strategy::pp)
        .def_readonly("cp", &Strategy::cp)
        .def_readonly("ep", &Strategy::ep)
        .def_readonly("microbatches", &Strategy::microbatches)
        .def_readonly("zero", &Strategy::zero)
        .def_readonly("sequence", &Strategy::sequence)
        .def_readonly("symmetric", &Strategy::symmetric)
        .def_readonly("async_tp", &Strategy::async_tp)
        .def_readonly("skew", &Strategy::skew);
    py::class_<Target>(m, "Target")
        .def(
            py::init<
                distributed::Fabric,
                double,
                double,
                double,
                double,
                double,
                Count,
                Count,
                Count,
                bool,
                double,
                double,
                double,
                double
            >(),
            arg("fabric"),
            arg("matrix_rate"),
            arg("scalar_rate"),
            arg("bandwidth"),
            arg("launch_us"),
            arg("usable"),
            arg("shared_sms"),
            arg("standard_sms"),
            arg("symmetric_sms"),
            arg("pcie"),
            arg("min_compute_fraction"),
            arg("async_fraction"),
            arg("gradient_overlap"),
            arg("shardable_fraction")
        )
        .def_readonly("fabric", &Target::fabric)
        .def_readonly("matrix_rate", &Target::matrix_rate)
        .def_readonly("scalar_rate", &Target::scalar_rate)
        .def_readonly("bandwidth", &Target::bandwidth)
        .def_readonly("launch_us", &Target::launch_us)
        .def_readonly("usable", &Target::usable)
        .def_readonly("shared_sms", &Target::shared_sms)
        .def_readonly("standard_sms", &Target::standard_sms)
        .def_readonly("symmetric_sms", &Target::symmetric_sms)
        .def_readonly("pcie", &Target::pcie)
        .def_readonly("min_compute_fraction", &Target::min_compute_fraction)
        .def_readonly("async_fraction", &Target::async_fraction)
        .def_readonly("gradient_overlap", &Target::gradient_overlap)
        .def_readonly("shardable_fraction", &Target::shardable_fraction);
    py::class_<Microbatch>(m, "Microbatch")
        .def(
            py::init<Count, Count, Count, double, double, double, distributed::Module>(),
            arg("samples"),
            arg("blocks"),
            arg("attention_blocks"),
            arg("activation_message"),
            arg("kv_message"),
            arg("attention_work"),
            arg("module")
        );
    py::class_<Training>(m, "Training")
        .def(py::init<bool, std::vector<Microbatch>>(), arg("training"), arg("profiles"));
    py::class_<Generation>(m, "Generation")
        .def(
            py::init<
                inference::Architecture,
                inference::Coefficients,
                double,
                double,
                double,
                double,
                double,
                Count,
                Count,
                Count,
                Phase
            >(),
            arg("model"),
            arg("costs"),
            arg("weight_bytes"),
            arg("activation_bytes"),
            arg("kv_bytes"),
            arg("state_elements"),
            arg("top_k"),
            arg("prompt"),
            arg("generated"),
            arg("batch"),
            arg("phase")
        );
    py::class_<Search>(m, "Search")
        .def(
            py::init<
                Count,
                Count,
                std::vector<Count>,
                std::vector<bool>,
                std::vector<bool>,
                double,
                Objective
            >(),
            arg("world"),
            arg("batch"),
            arg("zero_stages"),
            arg("sequence_options"),
            arg("symmetric_options"),
            arg("skew"),
            arg("objective")
        );
    py::class_<ModuleCost>(m, "ModuleCost")
        .def_readonly("rank", &ModuleCost::rank)
        .def_readonly("step", &ModuleCost::step)
        .def_readonly("available_share", &ModuleCost::available_share)
        .def_readonly("exposed", &ModuleCost::exposed)
        .def_readonly("hidden", &ModuleCost::hidden)
        .def_readonly("link_bytes", &ModuleCost::link_bytes)
        .def_readonly("sms", &ModuleCost::sms)
        .def_readonly("exposed_axes", &ModuleCost::exposed_axes)
        .def_readonly("hidden_axes", &ModuleCost::hidden_axes);
    py::class_<GenerationCost>(m, "GenerationCost")
        .def_readonly("prefill", &GenerationCost::prefill)
        .def_readonly("decode", &GenerationCost::decode)
        .def_readonly("expert_degree", &GenerationCost::expert_degree)
        .def_readonly("microbatches", &GenerationCost::microbatches)
        .def_readonly("weights", &GenerationCost::weights)
        .def_readonly("cache", &GenerationCost::cache)
        .def_readonly("saving_ms", &GenerationCost::saving_ms);
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("strategy", &Estimate::strategy)
        .def_readonly("local_batch", &Estimate::local_batch)
        .def_readonly("static_bytes", &Estimate::static_bytes)
        .def_readonly("activation_bytes", &Estimate::activation_bytes)
        .def_readonly("fits", &Estimate::fits)
        .def_readonly("latency_us", &Estimate::latency_us)
        .def_readonly("throughput", &Estimate::throughput)
        .def_readonly("bottleneck", &Estimate::bottleneck)
        .def_readonly("cost", &Estimate::cost);
    py::class_<Recommendation>(m, "Recommendation")
        .def_readonly("candidates", &Recommendation::candidates)
        .def_readonly("fitting", &Recommendation::fitting)
        .def_readonly("least_bytes", &Recommendation::least_bytes)
        .def_readonly("frontier", &Recommendation::frontier)
        .def_readonly("best", &Recommendation::best)
        .def_readonly("comparison", &Recommendation::comparison)
        .def_readonly("toggled", &Recommendation::toggled)
        .def_readonly("larger", &Recommendation::larger)
        .def_readonly("protocol_us", &Recommendation::protocol_us);
    m.def(
        "required_batches",
        &required_batches,
        arg("search"),
        arg("blocks"),
        arg("attention"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "evaluate",
        &evaluate,
        arg("target"),
        arg("workload"),
        arg("strategy"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "recommend",
        &recommend,
        arg("target"),
        arg("workload"),
        arg("search"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
