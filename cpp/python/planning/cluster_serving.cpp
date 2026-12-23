#include <proofline/planning/cluster_serving.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace planning::serving;

template <typename T>
T
read(py::handle object, const char* field) {
    return object.attr(field).cast<T>();
}

Policy
policy(py::handle p) {
    return {
        read<std::vector<Count>>(p, "ep"),
        read<Count>(p, "min_wide_ep"),
        read<Count>(p, "split_pool_minimum"),
        read<Count>(p, "auto_prefill_ep"),
        read<std::vector<Count>>(p, "colocated_batches"),
        read<std::vector<Count>>(p, "decode_batches"),
        read<double>(p, "colocated_growth"),
        read<double>(p, "decode_growth"),
        read<Count>(p, "split_limit"),
        read<std::vector<double>>(p, "split_fractions"),
        read<double>(p, "launches"),
        read<double>(p, "congestion_load"),
        read<double>(p, "tail_probability"),
        read<double>(p, "slowdown"),
        read<double>(p, "round_robin_decay"),
        read<double>(p, "prefix_floor"),
        read<double>(p, "prefix_decay"),
        read<double>(p, "imbalance_max"),
        read<double>(p, "imbalance_growth"),
        read<double>(p, "kv_leaf_load"),
        read<double>(p, "kv_spine_load"),
        read<double>(p, "kv_congestion_cap"),
        read<double>(p, "kv_saturation"),
        read<double>(p, "kv_median_delay"),
        read<double>(p, "kv_p95_delay"),
        read<double>(p, "kv_reuse"),
        read<double>(p, "layerwise_exposure"),
        read<double>(p, "target_utilization"),
        read<double>(p, "max_utilization"),
        read<double>(p, "pd_threshold"),
        read<double>(p, "overload_weight"),
        read<double>(p, "hol_mean"),
        read<double>(p, "hol_p95"),
        read<double>(p, "hol_p99"),
        read<double>(p, "chunked_p95"),
        read<double>(p, "chunked_p99"),
        read<double>(p, "compaction_overhead"),
    };
}

Mode
parse_mode(const std::string& value) {
    if (value == "auto")
        return Mode::automatic;
    if (value == "colocated")
        return Mode::colocated;
    if (value == "pd_disaggregated")
        return Mode::disaggregated;
    throw std::invalid_argument("Unknown serving Mode: " + value);
}

const char*
label(Mode value) {
    switch (value) {
    case Mode::automatic:
        return "auto";
    case Mode::colocated:
        return "colocated";
    case Mode::disaggregated:
        return "pd_disaggregated";
    }
    throw std::logic_error("Invalid serving result");
}

TransferPath
parse_path(const std::string& value) {
    if (value == "auto")
        return TransferPath::automatic;
    if (value == "scale_up_nvlink")
        return TransferPath::scale_up;
    if (value == "leaf_rdma_nixl")
        return TransferPath::leaf;
    if (value == "spine_rdma_nixl")
        return TransferPath::spine;
    throw std::invalid_argument("Unknown serving TransferPath: " + value);
}

const char*
label(TransferPath value) {
    switch (value) {
    case TransferPath::automatic:
        return "auto";
    case TransferPath::scale_up:
        return "scale_up_nvlink";
    case TransferPath::leaf:
        return "leaf_rdma_nixl";
    case TransferPath::spine:
        return "spine_rdma_nixl";
    }
    throw std::logic_error("Invalid serving result");
}

Router
parse_router(const std::string& value) {
    if (value == "kv_aware_hash")
        return Router::kv_aware;
    if (value == "round_robin")
        return Router::round_robin;
    throw std::invalid_argument("Unknown serving Router: " + value);
}

const char*
label(Limit value) {
    switch (value) {
    case Limit::none:
        return "";
    case Limit::memory:
        return "weights_plus_kv_exceed_vram";
    case Limit::ranks:
        return "world_size_too_small_for_p_plus_d";
    }
    throw std::logic_error("Invalid serving result");
}

const char*
label(Bottleneck value) {
    switch (value) {
    case Bottleneck::prefill:
        return "prefill_compute";
    case Bottleneck::decode:
        return "decode_pool";
    case Bottleneck::transfer:
        return "kv_transfer_fabric";
    }
    throw std::logic_error("Invalid serving result");
}

Demand
demand(py::handle d) {
    std::vector<Bucket> histogram;
    for (const auto& [weight, prompt, generation] :
         read<std::vector<std::tuple<double, double, double>>>(d, "histogram"))
        histogram.push_back({weight, prompt, generation});
    std::vector<fleet::Depth> depths;
    for (const auto& [steps, weight] : read<std::vector<std::pair<Count, double>>>(d, "depth"))
        depths.push_back({steps, weight});
    return {
        read<double>(d, "prompt"),
        read<double>(d, "generation"),
        read<double>(d, "prompt_cv"),
        read<double>(d, "generation_cv"),
        std::move(histogram),
        read<std::optional<double>>(d, "arrival_qps"),
        read<double>(d, "arrival_cv"),
        read<double>(d, "ttft_slo_ms"),
        read<double>(d, "tpot_slo_ms"),
        std::move(depths),
        read<bool>(d, "synchronous")
    };
}

Request
request(py::handle s) {
    return {
        read<fleet::Model>(s, "model"),
        read<fleet::Device>(s, "device"),
        read<fleet::Network>(s, "fabric"),
        read<double>(s, "backbone_bytes"),
        read<double>(s, "expert_bytes"),
        read<double>(s, "kv_per_token"),
        read<double>(s, "pool_fraction"),
        read<Count>(s, "world_size"),
        read<double>(s, "hourly_usd_per_rank"),
        read<double>(s, "skew"),
        read<double>(s, "jitter"),
        read<std::optional<Count>>(s, "prefill_tp"),
        read<Count>(s, "prefill_ep"),
        read<std::optional<Count>>(s, "decode_tp"),
        read<std::optional<Count>>(s, "decode_ep"),
        parse_mode(read<std::string>(s, "mode")),
        read<double>(s, "prefix_hit"),
        parse_router(read<std::string>(s, "router")),
        parse_path(read<std::string>(s, "transfer")),
        read<bool>(s, "layerwise"),
        read<bool>(s, "chunked"),
        demand(s.attr("demand")),
        policy(s.attr("policy")),
    };
}
} // namespace

void
bind_cluster_serving(py::module_& m) {
    using namespace planning::serving;
    py::class_<DepthProfile>(m, "DepthProfile")
        .def_readonly("batch", &DepthProfile::batch)
        .def_readonly("waste_percent", &DepthProfile::waste_percent)
        .def_readonly("continuous", &DepthProfile::continuous)
        .def_readonly("speedup", &DepthProfile::speedup)
        .def_property_readonly("moments", [](const DepthProfile& row) {
            const fleet::BatchMoments& x = row.moments;
            return py::make_tuple(x.mean, x.cv, x.expected_max, x.p50, x.p95, x.p99);
        });
    m.def(
        "depth_profile",
        [](const std::vector<std::pair<Count, double>>& support, Count batch, double compaction) {
            std::vector<fleet::Depth> points;
            for (const auto& [steps, weight] : support)
                points.push_back({steps, weight});
            return depth_profile(points, batch, compaction);
        }
    );
    py::class_<fleet::Prefill>(m, "Prompts")
        .def_readonly("mean", &fleet::Prefill::mean)
        .def_readonly("p50", &fleet::Prefill::p50)
        .def_readonly("p95", &fleet::Prefill::p95)
        .def_readonly("p99", &fleet::Prefill::p99);
    py::class_<Traffic>(m, "Traffic")
        .def_readonly("prompts", &Traffic::prompts)
        .def_readonly("generation", &Traffic::generation)
        .def_readonly("prompt_cv", &Traffic::prompt_cv)
        .def_readonly("generation_cv", &Traffic::generation_cv);
    py::class_<Latencies>(m, "Latencies")
        .def_readonly("p50", &Latencies::p50)
        .def_readonly("p95", &Latencies::p95)
        .def_readonly("p99", &Latencies::p99);
    py::class_<Throughput>(m, "Throughput")
        .def_readonly("meets_slo", &Throughput::meets_slo)
        .def_readonly("hit_rate", &Throughput::hit_rate)
        .def_readonly("imbalance", &Throughput::imbalance)
        .def_readonly("capacity", &Throughput::capacity)
        .def_readonly("evaluated", &Throughput::evaluated)
        .def_readonly("utilization", &Throughput::utilization)
        .def_readonly("ttft_ms", &Throughput::ttft_ms)
        .def_readonly("tpot_ms", &Throughput::tpot_ms)
        .def_readonly("wait_p99_ms", &Throughput::wait_p99_ms)
        .def_readonly("output_tps", &Throughput::output_tps)
        .def_readonly("usd_per_million", &Throughput::usd_per_million);
    py::class_<Colocated>(m, "Colocated")
        .def_readonly("depth", &Colocated::depth)
        .def_readonly("group", &Colocated::group)
        .def_readonly("replicas", &Colocated::replicas)
        .def_property_readonly("limit", [](const Colocated& row) { return label(row.limit); })
        .def_readonly("batch", &Colocated::batch)
        .def_readonly("throughput", &Colocated::throughput)
        .def_readonly("blocking_ms", &Colocated::blocking_ms);
    py::class_<Pool>(m, "Pool")
        .def_readonly("tp", &Pool::tp)
        .def_readonly("ep", &Pool::ep)
        .def_readonly("size", &Pool::size);
    py::class_<Transfer>(m, "Transfer")
        .def_property_readonly("path", [](const Transfer& row) { return label(row.path); })
        .def_readonly("bytes", &Transfer::bytes)
        .def_readonly("raw_ms", &Transfer::raw_ms)
        .def_readonly("exposed_ms", &Transfer::exposed_ms)
        .def_readonly("capacity_gbs", &Transfer::capacity_gbs)
        .def_readonly("capacity_qps", &Transfer::capacity_qps)
        .def_readonly("utilization", &Transfer::utilization)
        .def_readonly("saturated", &Transfer::saturated);
    py::class_<Disaggregated>(m, "Disaggregated")
        .def_readonly("depth", &Disaggregated::depth)
        .def_property_readonly("limit", [](const Disaggregated& row) { return label(row.limit); })
        .def_readonly("prefill", &Disaggregated::prefill)
        .def_readonly("decode", &Disaggregated::decode)
        .def_readonly("prefill_replicas", &Disaggregated::prefill_replicas)
        .def_readonly("decode_replicas", &Disaggregated::decode_replicas)
        .def_readonly("idle_gpus", &Disaggregated::idle_gpus)
        .def_readonly("batch", &Disaggregated::batch)
        .def_readonly("throughput", &Disaggregated::throughput)
        .def_readonly("kv", &Disaggregated::kv)
        .def_readonly("prefill_qps", &Disaggregated::prefill_qps)
        .def_readonly("decode_qps", &Disaggregated::decode_qps)
        .def_readonly("straggler", &Disaggregated::straggler)
        .def_readonly("exchange", &Disaggregated::exchange)
        .def_property_readonly("bottleneck", [](const Disaggregated& row) {
            return label(row.bottleneck);
        });
    py::class_<Plan>(m, "Plan")
        .def_readonly("diagnostic_depth", &Plan::diagnostic_depth)
        .def_readonly("traffic", &Plan::traffic)
        .def_readonly("kv_per_request", &Plan::kv_per_request)
        .def_readonly("colocated", &Plan::colocated)
        .def_readonly("disaggregated", &Plan::disaggregated)
        .def_property_readonly("selected", [](const Plan& row) { return label(row.selected); });

    m.def("plan", [](py::handle study) {
        const Request input = request(study);
        py::gil_scoped_release release;
        return planning::plan_cluster_serving(input);
    });
}
} // namespace proofline::bindings
