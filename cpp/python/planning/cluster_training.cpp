#include "training_fields.hpp"
#include <proofline/planning/cluster_training.hpp>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace planning;
using namespace training_fields;

CheckpointPath
checkpoint_path(std::string_view mode) {
    if (mode == "sync_parallel_fs")
        return CheckpointPath::synchronous_fs;
    if (mode == "sync_object_store")
        return CheckpointPath::synchronous_object;
    if (mode == "async_local_nvme")
        return CheckpointPath::async_nvme;
    if (mode == "async_parallel_fs")
        return CheckpointPath::async_fs;
    throw std::invalid_argument("unrecognized checkpoint mode");
}

ClusterTraining
prepare(
    const Model& model,
    const Device& device,
    const Network& network,
    py::handle run,
    py::handle policy,
    py::handle reliability,
    py::handle storage,
    double hourly
) {
    const Record r{reliability}, p{policy}, s{storage};
    const TrainingRecovery recovery{
        {r.number("rank_jitter_cv"),
         r.number("heavy_tail_prob_per_gpu_step"),
         r.number("heavy_tail_slowdown_frac")},
        r.number("gpu_afr"),
        r.number("node_non_gpu_afr"),
        r.number("restart_recovery_min"),
        reliability.attr("checkpoint_interval_min").cast<std::optional<double>>(),
        p.number("min_interval"),
        p.number("max_interval"),
        {s.number("parallel_fs_bw_gbs_per_gpu"),
         s.number("parallel_fs_cluster_cap_gbs"),
         s.number("parallel_fs_open_us") / 1e6,
         s.number("object_store_bw_gbs_per_gpu"),
         s.number("object_store_cluster_cap_gbs"),
         s.number("object_store_ttfb_ms") / 1e3,
         s.number("local_nvme_bw_gbs_per_node"),
         r.number("async_snapshot_pause_s")},
        checkpoint_path(reliability.attr("checkpoint_mode").cast<std::string>())
    };
    return {model, device, network, workload(run, policy), recovery, hourly};
}

TrainingChanges
changes(py::handle policy) {
    const Record p{policy};
    return {
        p.number("compute_scale"),
        p.number("target_skew"),
        p.number("upgrade_above"),
        p.number("upgrade_below"),
        p.number("target_derate"),
        p.number("target_penalty"),
        p.number("jitter_threshold"),
        p.number("jitter_scale"),
        p.number("recovery_threshold_min"),
        p.number("target_recovery_min")
    };
}

TrainingSearch
search(py::handle axes) {
    std::vector<Pipeline> schedules;
    for (const std::string& value : axes.attr("schedules").cast<std::vector<std::string>>())
        schedules.push_back(schedule(value));
    return {
        axes.attr("tp").cast<std::vector<Count>>(),
        axes.attr("pp").cast<std::vector<Count>>(),
        axes.attr("cp").cast<std::vector<Count>>(),
        axes.attr("ep").cast<std::vector<Count>>(),
        std::move(schedules),
        axes.attr("zero").cast<std::vector<int>>(),
        axes.attr("overlap").cast<std::vector<bool>>(),
        axes.attr("sequence_parallel").cast<std::vector<bool>>()
    };
}

LayoutRow
strategy(const TrainingEstimate& estimate) {
    constexpr std::array names{"1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe"};
    const Layout& l = estimate.layout;
    return {
        l.dp,
        l.tp,
        l.pp,
        l.cp,
        l.ep,
        l.zero,
        names.at(static_cast<std::size_t>(l.pipeline)),
        l.overlap,
        l.sequence_parallel
    };
}

const char*
lever(const TrainingImpact& impact) {
    constexpr std::array keys{
        "kernel_compute_plus_10pct",
        "enable_dualpipe",
        "enable_deepep_overlap",
        "reduce_moe_skew",
        "upgrade_spine_nonblocking",
        "cut_straggler_jitter_50pct",
        "switch_async_nvme_ckpt",
        "fast_spare_recovery_3min"
    };
    return keys.at(static_cast<std::size_t>(impact.change));
}
} // namespace

void
bind_cluster_training(py::module_& m) {
    using namespace planning;
    py::class_<TrainingEstimate>(m, "Estimate")
        .def_property_readonly("layout", &strategy)
        .def_readonly("step", &TrainingEstimate::step)
        .def_readonly("fits", &TrainingEstimate::fits)
        .def_readonly("days", &TrainingEstimate::days_per_trillion)
        .def_readonly("hourly", &TrainingEstimate::fleet_hourly_usd)
        .def_readonly("cost", &TrainingEstimate::usd_per_trillion)
        .def_readonly("breakdown", &TrainingEstimate::breakdown_ms)
        .def_readonly("dominant", &TrainingEstimate::dominant);
    py::class_<TrainingImpact>(m, "Impact")
        .def_property_readonly("lever", &lever)
        .def_readonly("gain", &TrainingImpact::gain_pct)
        .def_readonly("mfu", &TrainingImpact::mfu_pct)
        .def_readonly("saved", &TrainingImpact::saved_usd)
        .def_readonly("fits", &TrainingImpact::fits);
    py::class_<TrainingRanking>(m, "Ranking")
        .def_readonly("evaluated", &TrainingRanking::evaluated)
        .def_readonly("fitting", &TrainingRanking::fitting)
        .def_readonly("top", &TrainingRanking::top)
        .def_readonly("impacts", &TrainingRanking::impacts);
    py::class_<ClusterTraining>(m, "Study")
        .def(py::init(&prepare))
        .def(
            "analyze",
            [](const ClusterTraining& study,
               const training_fields::LayoutRow& row,
               py::object roi) {
                const fleet::Layout input = training_fields::layout(row);
                const std::optional<TrainingChanges> options =
                    roi.is_none() ? std::nullopt : std::optional{changes(roi)};
                py::gil_scoped_release release;
                return study.analyze(input, options);
            }
        )
        .def(
            "recommend",
            [](const ClusterTraining& study, py::handle axes, std::size_t count, py::handle roi) {
                const TrainingSearch candidates = search(axes);
                const TrainingChanges policy = changes(roi);
                py::gil_scoped_release release;
                return study.recommend(candidates, count, policy);
            }
        );
}
} // namespace proofline::bindings
