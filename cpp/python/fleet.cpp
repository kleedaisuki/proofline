#include <proofline/fleet.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
namespace {
using namespace proofline::fleet;

struct Record {
    py::handle row;

    double
    number(const char* key) const {
        return row.attr(key).cast<double>();
    }

    Count
    integer(const char* key) const {
        return row.attr(key).cast<Count>();
    }

    bool
    flag(const char* key) const {
        return row.attr(key).cast<bool>();
    }
};

Network
network(py::handle topology, py::handle policy) {
    const Record t{topology}, p{policy};
    return {
        t.integer("scale_up_domain_size"),
        t.integer("leaf_radix_gpus"),
        t.integer("ranks_per_node"),
        {t.number("scale_up_bw_uni_gbs"),
         t.number("scale_up_alpha_us"),
         t.number("scale_up_barrier_us")},
        {t.number("leaf_bw_uni_gbs_per_gpu"),
         t.number("leaf_alpha_us"),
         p.number("leaf_barrier_us")},
        {t.number("leaf_bw_uni_gbs_per_gpu"),
         t.number("spine_alpha_us"),
         p.number("spine_barrier_us")},
        t.flag("scale_up_multicast"),
        t.flag("scale_up_symmem"),
        t.flag("supports_sharp"),
        t.integer("comm_sms_scale_up"),
        t.integer("comm_sms_scale_out"),
        t.number("spine_oversubscription"),
        t.number("ecmp_collision_derate"),
        t.number("pfc_congestion_penalty"),
        p.number("bandwidth_floor"),
        p.number("leaf_penalty"),
        p.number("spine_latency_weight"),
        p.number("congestion_latency_weight"),
        p.number("hop_penalty"),
        p.number("sharp_limit"),
        p.number("overlap_residual")
    };
}

int
tiers(const Collective& c) {
    return (c.local.duration() > 0 ? 1 : 0)
           | (c.leaf.duration() > 0 ? 2 : 0)
           | (c.spine.duration() > 0 ? 4 : 0);
}

py::tuple
links(const Collective& c) {
    return py::make_tuple(
        c.local.duration(),
        c.leaf.duration(),
        c.spine.duration(),
        c.local.setup_us + c.leaf.setup_us + c.spine.setup_us,
        c.local.transfer_us + c.leaf.transfer_us + c.spine.transfer_us,
        c.local.bytes,
        c.leaf.bytes,
        c.spine.bytes
    );
}

Operation
operation(std::string_view op) {
    if (op == "all_reduce")
        return Operation::reduce;
    if (op == "reduce_scatter")
        return Operation::scatter;
    if (op == "all_gather")
        return Operation::gather;
    if (op == "all_to_all")
        return Operation::exchange;
    if (op == "p2p")
        return Operation::send;
    throw py::value_error("unrecognized collective");
}

Pipeline
schedule(std::string_view label) {
    if (label == "1f1b")
        return Pipeline::simple;
    if (label == "interleaved_1f1b")
        return Pipeline::interleaved;
    if (label == "zero_bubble")
        return Pipeline::split_backward;
    if (label == "dualpipe")
        return Pipeline::bidirectional;
    throw std::invalid_argument("unrecognized pipeline");
}

Training
workload(py::handle run, py::handle policy) {
    const Record r{run}, p{policy};
    return {
        r.integer("ranks"),
        r.integer("sequence"),
        r.integer("batch"),
        r.integer("micro_batch"),
        r.integer("chunks"),
        r.number("skew"),
        r.number("efficiency"),
        {r.number("remat"), r.number("traffic"), r.number("stored"), r.number("weight_reads")},
        p.number("optimizer_bytes"),
        p.number("gradient_bytes"),
        p.number("duplicate_weights"),
        p.number("inflight_multiplier"),
        p.number("min_ep_share"),
        p.number("max_ep_share"),
        p.number("min_compute_fraction"),
        p.integer("min_overlap_sms"),
        p.integer("max_overlap_sms"),
        p.integer("overlap_divisor"),
        p.number("launches_per_layer"),
        p.number("ep_overlap"),
        p.number("ep_overlap_async"),
        p.number("dual_ep_overlap"),
        p.number("dual_ep_overlap_async"),
        p.number("compute_overlap"),
        p.number("tp_exposure"),
        p.number("sp_exposure"),
        p.number("cp_overlap"),
        p.number("pp_exposure"),
        p.number("sparse_bubble"),
        p.number("full_bubble"),
        p.number("dual_short_factor"),
        p.number("dp_overlap"),
        p.number("zero_overlap"),
        p.number("local_load"),
        p.number("remote_load"),
        p.number("contended_load"),
        p.number("tensor_load"),
        p.number("context_load"),
        p.number("pipeline_load")
    };
}

Recovery
recovery(py::handle reliability, py::handle checkpoint, py::handle policy) {
    const Record r{reliability}, c{checkpoint}, p{policy};
    return {
        {r.number("rank_jitter_cv"),
         r.number("heavy_tail_prob_per_gpu_step"),
         r.number("heavy_tail_slowdown_frac")},
        r.number("gpu_afr"),
        r.number("node_non_gpu_afr"),
        r.number("restart_recovery_min"),
        c.number("bandwidth_gbs"),
        c.number("pause_seconds"),
        c.flag("asynchronous"),
        reliability.attr("checkpoint_interval_min").cast<std::optional<double>>(),
        p.number("min_interval"),
        p.number("max_interval")
    };
}

using LayoutRow = std::tuple<Count, Count, Count, Count, Count, int, std::string, bool, bool>;

std::vector<Step>
train_many(
    const Model& model,
    const Device& device,
    const Network& fabric,
    py::handle run,
    py::handle policy,
    py::handle reliability,
    py::handle checkpoint,
    const std::vector<LayoutRow>& rows
) {
    const auto t = workload(run, policy);
    const auto r = recovery(reliability, checkpoint, policy);
    py::gil_scoped_release release;
    std::vector<Layout> layouts;
    layouts.reserve(rows.size());
    for (const auto& [dp, tp, pp, cp, ep, zero, label, overlap, sp] : rows) {
        layouts.push_back({dp, tp, pp, cp, ep, zero, schedule(label), overlap, sp});
    }
    return train(model, device, fabric, t, r, layouts);
}

} // namespace

void
bind_fleet(py::module_& m) {
    using namespace proofline::fleet;
    py::class_<Network>(m, "Network")
        .def(py::init(&network))
        .def(
            "rates",
            [](const Network& net, double load) {
                const Link spine = net.effective_spine(load);
                return py::make_tuple(
                    net.effective_leaf(load).bandwidth,
                    spine.bandwidth,
                    spine.latency
                );
            }
        )
        .def(
            "collective",
            [](const Network& net,
               std::string_view op,
               double bytes,
               Count ranks,
               Count stride,
               double skew,
               double share,
               double load,
               bool symmetric,
               bool overlap) {
                return collective(
                    net,
                    operation(op),
                    bytes,
                    ranks,
                    stride,
                    skew,
                    share,
                    load,
                    symmetric,
                    overlap
                );
            }
        );
    py::class_<Model>(m, "Model")
        .def(
            py::init<
                Count,
                Count,
                Count,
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
                double,
                double,
                double,
                double
            >()
        );
    py::class_<Device>(m, "Device").def(py::init<Count, double, double, double, double, double>());
    py::class_<Service>(m, "Service")
        .def(
            py::init([](const Model& model,
                        const Device& gpu,
                        const Network& net,
                        double backbone,
                        double experts,
                        double kv,
                        double context,
                        double skew,
                        double launches,
                        double load,
                        double jitter,
                        double probability,
                        double slowdown) {
                return Service{
                    model,
                    gpu,
                    net,
                    backbone,
                    experts,
                    kv,
                    context,
                    skew,
                    launches,
                    load,
                    {jitter, probability, slowdown}
                };
            })
        )
        .def(
            "prefill",
            [](const Service& s,
               Count tp,
               Count ep,
               const std::array<double, 4>& tokens,
               double hit,
               double depth) {
                const auto result =
                    prefill(s, tp, ep, {tokens[0], tokens[1], tokens[2], tokens[3]}, hit, depth);
                return py::make_tuple(result.mean, result.p50, result.p95, result.p99);
            }
        )
        .def(
            "decode",
            [](const Service& s,
               Count tp,
               Count ep,
               const std::vector<Count>& batches,
               const std::vector<double>& depths) {
                py::gil_scoped_release release;
                return decode(s, tp, ep, batches, depths);
            }
        );

    py::class_<Collective>(m, "Collective")
        .def_readonly("local_ranks", &Collective::local_ranks)
        .def_readonly("leaf_ranks", &Collective::leaf_ranks)
        .def_readonly("leaves", &Collective::leaves)
        .def_readonly("sms", &Collective::sms)
        .def_readonly("duration_us", &Collective::duration_us)
        .def_property_readonly("tiers", &tiers)
        .def_property_readonly("links", &links);
    py::class_<Step>(m, "Step")
        .def_readonly("micro_batches", &Step::micro_batches)
        .def_readonly("micro_batch", &Step::micro_batch)
        .def_readonly("weights", &Step::weights)
        .def_readonly("gradients", &Step::gradients)
        .def_readonly("optimizer", &Step::optimizer)
        .def_readonly("activations", &Step::activations)
        .def_readonly("sm_fraction", &Step::sm_fraction)
        .def_readonly("bubble_fraction", &Step::bubble_fraction)
        .def_readonly("ep_share", &Step::ep_share)
        .def_readonly("dp_share", &Step::dp_share)
        .def_readonly("contention", &Step::contention)
        .def_readonly("ep", &Step::ep)
        .def_readonly("dp", &Step::dp)
        .def_readonly("compute_us", &Step::compute_us)
        .def_readonly("hbm_us", &Step::hbm_us)
        .def_readonly("tp_us", &Step::tp_us)
        .def_readonly("ep_us", &Step::ep_us)
        .def_readonly("cp_us", &Step::cp_us)
        .def_readonly("pp_us", &Step::pp_us)
        .def_readonly("bubble_us", &Step::bubble_us)
        .def_readonly("dp_us", &Step::dp_us)
        .def_readonly("optimizer_us", &Step::optimizer_us)
        .def_readonly("ideal_ms", &Step::ideal_ms)
        .def_readonly("elapsed_ms", &Step::elapsed_ms)
        .def_readonly("ideal_mfu", &Step::ideal_mfu)
        .def_readonly("mfu", &Step::mfu)
        .def_readonly("tokens_per_second", &Step::tokens_per_second)
        .def_readonly("stragglers", &Step::stragglers)
        .def_readonly("reliability", &Step::reliability)
        .def_property_readonly("goodput", &Step::goodput)
        .def_property_readonly("vram", &Step::vram);
    py::class_<Reliability>(m, "Reliability")
        .def_readonly("nodes", &Reliability::nodes)
        .def_readonly("mtbf_hours", &Reliability::mtbf_hours)
        .def_readonly("snapshot_bytes", &Reliability::snapshot_bytes)
        .def_readonly("stall_seconds", &Reliability::stall_seconds)
        .def_readonly("drain_seconds", &Reliability::drain_seconds)
        .def_readonly("optimal_min", &Reliability::optimal_min)
        .def_readonly("active_min", &Reliability::active_min)
        .def_readonly("overhead", &Reliability::overhead)
        .def_readonly("recovery", &Reliability::recovery)
        .def_readonly("ettr", &Reliability::ettr);
    py::class_<Straggler>(m, "Straggler")
        .def_readonly("multiplier", &Straggler::multiplier)
        .def_readonly("jitter", &Straggler::jitter)
        .def_readonly("heavy", &Straggler::heavy);
    py::class_<Decode>(m, "Decode")
        .def_readonly("mean", &Decode::mean)
        .def_readonly("p95", &Decode::p95)
        .def_readonly("p99", &Decode::p99)
        .def_readonly("compute", &Decode::compute)
        .def_readonly("hbm", &Decode::hbm)
        .def_readonly("communication", &Decode::communication)
        .def_readonly("p99_multiplier", &Decode::p99_multiplier)
        .def_readonly("ep", &Decode::ep);

    m.def("train", &train_many);
    m.def("mtbf_hours", &mtbf_hours);
    m.def("normal_quantile", &normal_quantile);
    m.def("erlang_c", &erlang_c);
    m.def("wait", [](double mean, double cv, double arrival, Count servers, double rho) {
        const auto w = wait(mean, cv, arrival, servers, rho);
        return py::make_tuple(w.probability, w.mean, w.p50, w.p95, w.p99);
    });
    m.def("straggler", [](Count ranks, double jitter, double probability, double slowdown) {
        return straggler(ranks, {jitter, probability, slowdown}).multiplier;
    });
    m.def("moments", [](const std::vector<std::pair<Count, double>>& dist, Count batch) {
        std::vector<Depth> support;
        support.reserve(dist.size());
        for (const auto& [steps, p] : dist)
            support.push_back({steps, p});
        const auto result = moments(support, batch);
        return py::make_tuple(
            result.mean,
            result.cv,
            result.expected_max,
            result.p50,
            result.p95,
            result.p99
        );
    });
}
} // namespace proofline::bindings
