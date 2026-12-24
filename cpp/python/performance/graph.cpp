#include "graph_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>

namespace proofline::bindings {
namespace py = pybind11;

namespace {

resources::TierClass
parse_tier_class(const std::string& raw) {
    std::string key;
    key.reserve(raw.size());
    for (const unsigned char ch : raw) {
        key.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (key == "on_chip_local" || key == "onchiplocal")
        return resources::TierClass::OnChipLocal;
    if (key == "shared_cache" || key == "sharedcache")
        return resources::TierClass::SharedCache;
    if (key == "host_interconnect" || key == "hostinterconnect")
        return resources::TierClass::HostInterconnect;
    return resources::TierClass::MainMemory;
}

resources::CacheRegime
parse_cache_regime(py::handle obj) {
    if (obj.is_none())
        return resources::CacheRegime::Cold;
    if (py::isinstance<resources::CacheRegime>(obj))
        return obj.cast<resources::CacheRegime>();
    std::string s = obj.cast<std::string>();
    std::string key;
    key.reserve(s.size());
    for (const unsigned char ch : s) {
        key.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (key == "warm")
        return resources::CacheRegime::Warm;
    if (key == "cold")
        return resources::CacheRegime::Cold;
    throw py::value_error("cache_regime must be 'cold' or 'warm', got '" + s + "'");
}

resources::MemoryTier
parse_memory_tier(py::handle item) {
    const auto get_field = [&](const char* name) -> py::object {
        if (py::isinstance<py::dict>(item)) {
            py::dict d = py::reinterpret_borrow<py::dict>(item);
            if (d.contains(name))
                return py::reinterpret_borrow<py::object>(d[name]);
            return py::none();
        }
        if (py::hasattr(item, name))
            return item.attr(name);
        return py::none();
    };
    const auto get_double = [&](const char* name, double fallback) -> double {
        py::object v = get_field(name);
        return v.is_none() ? fallback : v.cast<double>();
    };
    const auto get_bool = [&](const char* name, bool fallback) -> bool {
        py::object v = get_field(name);
        return v.is_none() ? fallback : v.cast<bool>();
    };
    const auto get_size = [&](const char* name, std::size_t fallback) -> std::size_t {
        py::object v = get_field(name);
        return v.is_none() ? fallback : static_cast<std::size_t>(std::max<std::int64_t>(1, v.cast<std::int64_t>()));
    };
    py::object level = get_field("level_name");
    py::object cls = get_field("tier_class");
    return resources::MemoryTier{
        .level_name = level.is_none() ? std::string{"tier"} : level.cast<std::string>(),
        .tier_class = cls.is_none() ? resources::TierClass::MainMemory : parse_tier_class(cls.cast<std::string>()),
        .capacity_per_domain_bytes = get_double("capacity_per_domain_bytes", 0.0),
        .bandwidth_bps = get_double("bandwidth_bps", 0.0),
        .num_domains = get_size("num_domains", 1),
        .inclusive_with_inner = get_bool("inclusive_with_inner", false),
        .peer_group_size = get_double("peer_group_size", 1.0),
        .persists_across_launches = get_bool("persists_across_launches", true),
        .non_inclusive_storage = get_bool("non_inclusive_storage", false),
        .latency_s = get_double("latency_s", 0.0),
        .q_half_bytes = get_double("q_half_bytes", 0.0),
        .sub_ports_per_domain = get_size("sub_ports_per_domain", 1),
    };
}

resources::MemoryHierarchy
parse_hierarchy(py::handle obj) {
    resources::MemoryHierarchy h;
    if (obj.is_none())
        return h;
    for (py::handle item : py::reinterpret_borrow<py::sequence>(obj)) {
        h.tiers.push_back(parse_memory_tier(item));
    }
    return h;
}

void
attach_contraction(py::handle op, graph::Node& node) {
    if (!py::hasattr(op, "kind") || !py::hasattr(op, "attrs"))
        return;
    py::object attrs_obj = op.attr("attrs");
    if (!py::isinstance<py::dict>(attrs_obj))
        return;
    py::dict attrs = py::reinterpret_borrow<py::dict>(attrs_obj);
    const std::string kind = op.attr("kind").cast<std::string>();

    const auto get_double = [&](const char* key, double fallback) -> double {
        if (!attrs.contains(key))
            return fallback;
        py::object v = py::reinterpret_borrow<py::object>(attrs[key]);
        return v.is_none() ? fallback : v.cast<double>();
    };
    const auto get_bool = [&](const char* key, bool fallback) -> bool {
        if (!attrs.contains(key))
            return fallback;
        py::object v = py::reinterpret_borrow<py::object>(attrs[key]);
        return v.is_none() ? fallback : v.cast<bool>();
    };

    if (kind == "gemm" && attrs.contains("m") && attrs.contains("n") && attrs.contains("k")
        && attrs.contains("b_a")) {
        const double b_a = get_double("b_a", 2.0);
        const double b_b = get_double("b_b", b_a);
        const double b_c = get_double("b_c", b_a);
        node.costs.contraction = graph::GemmDesc{
            .m = get_double("m", 0.0),
            .n = get_double("n", 0.0),
            .k = get_double("k", 0.0),
            .batch = get_double("batch", 1.0),
            .b_a = b_a,
            .b_b = b_b,
            .b_c = b_c,
            .aliased_ab = get_bool("aliased_ab", false),
            .output_materialized = get_bool("output_materialized", true),
            .g_a = get_bool("g_a", node.costs.gradient_input),
            .g_b = get_bool("g_b", node.costs.gradient_parameter),
            .a_param_fraction = get_double("a_param_fraction", 0.0),
            .b_param_fraction = get_double("b_param_fraction", 0.0),
        };
    } else if (kind == "sdpa" && attrs.contains("n_q") && attrs.contains("n_kv")
               && attrs.contains("d_qk") && attrs.contains("b_q")) {
        const double batch = get_double("batch", 1.0);
        const double h_q = get_double("h_q", get_double("b_heads", 1.0));
        double h_kv = get_double("inferred_h_kv", 0.0);
        if (h_kv <= 0.0) {
            h_kv = get_double("h_kv", h_q);
        }
        const double d_q = get_double("d_qk", get_double("d_head", 0.0));
        const double d_v = get_double("d_v", d_q);
        const double b_q = get_double("b_q", 2.0);
        const double b_k = get_double("b_k", b_q);
        const double b_v = get_double("b_v", b_k);
        const double b_o = get_double("b_o", b_q);
        node.costs.contraction = graph::SdpaDesc{
            .batch = batch > 0.0 ? batch : 1.0,
            .h_q = h_q,
            .h_kv = h_kv > 0.0 ? h_kv : h_q,
            .n_q = get_double("n_q", 0.0),
            .n_k = get_double("n_kv", 0.0),
            .d_q = d_q,
            .d_v = d_v > 0.0 ? d_v : d_q,
            .b_q = b_q,
            .b_k = b_k,
            .b_v = b_v,
            .b_o = b_o,
            .causal = get_bool("is_causal", false),
            .bottom_right = get_bool("bottom_right", false),
            .g_q = get_bool("q_carries_grad", node.costs.gradient_input),
            .g_k = get_bool("k_carries_grad", node.costs.gradient_input),
            .g_v = get_bool("v_carries_grad", node.costs.gradient_input),
            .allow_saved_p = get_bool("allow_saved_p", false),
        };
    }
}

} // namespace

void
bind_graph(py::module_& m) {
    using namespace proofline::graph;
    py::enum_<Phase>(m, "Phase")
        .value("FORWARD", Phase::Forward)
        .value("TRAIN_STORE", Phase::TrainStore)
        .value("TRAIN_REMAT", Phase::TrainRemat)
        .value("PERSISTENT_FORWARD", Phase::PersistentForward)
        .value("PERSISTENT_TRAIN", Phase::PersistentTrain)
        .value("TRAIN_OPTIMAL", Phase::TrainOptimal);

    py::enum_<resources::CacheRegime>(m, "CacheRegime")
        .value("COLD", resources::CacheRegime::Cold)
        .value("WARM", resources::CacheRegime::Warm);

    py::class_<GemmDesc>(m, "GemmDesc")
        .def(
            py::init([](double m_dim,
                        double n_dim,
                        double k_dim,
                        double batch,
                        double b_a,
                        double b_b,
                        double b_c,
                        bool aliased_ab,
                        bool output_materialized,
                        bool g_a,
                        bool g_b,
                        double a_param_fraction,
                        double b_param_fraction) {
                return GemmDesc{
                    m_dim,
                    n_dim,
                    k_dim,
                    batch,
                    b_a,
                    b_b,
                    b_c,
                    aliased_ab,
                    output_materialized,
                    g_a,
                    g_b,
                    a_param_fraction,
                    b_param_fraction
                };
            }),
            py::arg("m"),
            py::arg("n"),
            py::arg("k"),
            py::arg("batch") = 1.0,
            py::arg("b_a") = 2.0,
            py::arg("b_b") = 2.0,
            py::arg("b_c") = 2.0,
            py::arg("aliased_ab") = false,
            py::arg("output_materialized") = true,
            py::arg("g_a") = false,
            py::arg("g_b") = false,
            py::arg("a_param_fraction") = 0.0,
            py::arg("b_param_fraction") = 0.0
        )
        .def_readwrite("m", &GemmDesc::m)
        .def_readwrite("n", &GemmDesc::n)
        .def_readwrite("k", &GemmDesc::k)
        .def_readwrite("batch", &GemmDesc::batch)
        .def_readwrite("b_a", &GemmDesc::b_a)
        .def_readwrite("b_b", &GemmDesc::b_b)
        .def_readwrite("b_c", &GemmDesc::b_c)
        .def_readwrite("aliased_ab", &GemmDesc::aliased_ab)
        .def_readwrite("output_materialized", &GemmDesc::output_materialized)
        .def_readwrite("g_a", &GemmDesc::g_a)
        .def_readwrite("g_b", &GemmDesc::g_b);

    py::class_<SdpaDesc>(m, "SdpaDesc")
        .def(
            py::init([](double batch,
                        double h_q,
                        double h_kv,
                        double n_q,
                        double n_k,
                        double d_q,
                        double d_v,
                        double b_q,
                        double b_k,
                        double b_v,
                        double b_o,
                        bool causal,
                        bool bottom_right,
                        bool g_q,
                        bool g_k,
                        bool g_v,
                        bool allow_saved_p) {
                return SdpaDesc{
                    batch,
                    h_q,
                    h_kv > 0.0 ? h_kv : h_q,
                    n_q,
                    n_k,
                    d_q,
                    d_v > 0.0 ? d_v : d_q,
                    b_q,
                    b_k,
                    b_v,
                    b_o,
                    causal,
                    bottom_right,
                    g_q,
                    g_k,
                    g_v,
                    allow_saved_p
                };
            }),
            py::arg("batch") = 1.0,
            py::arg("h_q") = 1.0,
            py::arg("h_kv") = 0.0,
            py::arg("n_q") = 0.0,
            py::arg("n_k") = 0.0,
            py::arg("d_q") = 0.0,
            py::arg("d_v") = 0.0,
            py::arg("b_q") = 2.0,
            py::arg("b_k") = 2.0,
            py::arg("b_v") = 2.0,
            py::arg("b_o") = 2.0,
            py::arg("causal") = false,
            py::arg("bottom_right") = false,
            py::arg("g_q") = true,
            py::arg("g_k") = true,
            py::arg("g_v") = true,
            py::arg("allow_saved_p") = false
        )
        .def_readwrite("batch", &SdpaDesc::batch)
        .def_readwrite("h_q", &SdpaDesc::h_q)
        .def_readwrite("h_kv", &SdpaDesc::h_kv)
        .def_readwrite("n_q", &SdpaDesc::n_q)
        .def_readwrite("n_k", &SdpaDesc::n_k)
        .def_readwrite("d_q", &SdpaDesc::d_q)
        .def_readwrite("d_v", &SdpaDesc::d_v)
        .def_readwrite("causal", &SdpaDesc::causal)
        .def_readwrite("bottom_right", &SdpaDesc::bottom_right)
        .def_readwrite("g_q", &SdpaDesc::g_q)
        .def_readwrite("g_k", &SdpaDesc::g_k)
        .def_readwrite("g_v", &SdpaDesc::g_v);

    py::class_<TierEstimate>(m, "TierEstimate")
        .def_readonly("level_name", &TierEstimate::level_name)
        .def_readonly("compulsory_bytes", &TierEstimate::compulsory_bytes)
        .def_readonly("hk_bytes", &TierEstimate::hk_bytes)
        .def_readonly("traffic_bytes", &TierEstimate::traffic_bytes)
        .def_readonly("bandwidth_bps", &TierEstimate::bandwidth_bps)
        .def_readonly("seconds", &TierEstimate::seconds);

    py::class_<Machine>(m, "Machine")
        .def(
            py::init([](double throughput,
                        double bandwidth,
                        double step_seconds,
                        double dispatch_seconds,
                        py::object memory_tiers,
                        py::object cache_regime,
                        bool allow_peer_bypass) {
                return Machine{
                    throughput,
                    bandwidth,
                    step_seconds,
                    dispatch_seconds,
                    parse_hierarchy(memory_tiers),
                    parse_cache_regime(cache_regime),
                    allow_peer_bypass
                };
            }),
            py::arg("throughput"),
            py::arg("bandwidth"),
            py::arg("step_seconds"),
            py::arg("dispatch_seconds"),
            py::arg("memory_tiers") = py::none(),
            py::arg("cache_regime") = "cold",
            py::arg("allow_peer_bypass") = true
        );

    py::class_<Estimate>(m, "Estimate")
        .def_readonly("forward_work", &Estimate::forward_work)
        .def_readonly("backward_work", &Estimate::backward_work)
        .def_readonly("forward_steps", &Estimate::forward_steps)
        .def_readonly("backward_steps", &Estimate::backward_steps)
        .def_readonly("forward_floor", &Estimate::forward_floor)
        .def_readonly("forward_stages", &Estimate::forward_stages)
        .def_readonly("forward_eager", &Estimate::forward_eager)
        .def_readonly("work", &Estimate::work)
        .def_readonly("steps", &Estimate::steps)
        .def_readonly("compulsory", &Estimate::compulsory)
        .def_readonly("minimum_io", &Estimate::minimum_io)
        .def_readonly("stage_traffic", &Estimate::stage_traffic)
        .def_readonly("floor", &Estimate::floor)
        .def_readonly("stages", &Estimate::stages)
        .def_readonly("compute_seconds", &Estimate::compute_seconds)
        .def_readonly("memory_seconds", &Estimate::memory_seconds)
        .def_readonly("tiled_seconds", &Estimate::tiled_seconds)
        .def_readonly("serial_seconds", &Estimate::serial_seconds)
        .def_readonly("preferred_recomputations", &Estimate::preferred_recomputations)
        .def_readonly("tiers", &Estimate::tiers)
        .def_readonly("binding_tier", &Estimate::binding_tier);

    py::class_<Plan>(m, "Plan")
        .def(
            py::init([fields = graph_adapter::Fields{}](
                         py::sequence ops,
                         double inputs,
                         double parameters,
                         double outputs,
                         double weight_scale,
                         double activation_scale,
                         const std::vector<double>& parameter_reads,
                         std::optional<double> diff_inputs,
                         std::optional<double> trainable_parameters,
                         std::optional<double> diff_outputs
                     ) {
                std::vector<Node> nodes;
                nodes.reserve(ops.size());
                for (const py::handle op : ops) {
                    Node lowered = fields.lower(op);
                    attach_contraction(op, lowered);
                    nodes.push_back(std::move(lowered));
                }
                Boundary boundary{inputs, parameters, outputs};
                if (diff_inputs.has_value() || trainable_parameters.has_value()
                    || diff_outputs.has_value()) {
                    boundary.diff_inputs = diff_inputs.value_or(0.0);
                    boundary.trainable_parameters = trainable_parameters.value_or(0.0);
                    boundary.diff_outputs = diff_outputs.value_or(0.0);
                    boundary.has_grad_boundary = true;
                }
                py::gil_scoped_release release;
                return Plan(
                    nodes,
                    boundary,
                    {weight_scale, activation_scale},
                    parameter_reads
                );
            }),
            py::arg("nodes"),
            py::arg("inputs"),
            py::arg("parameters"),
            py::arg("outputs"),
            py::arg("weight_scale") = 1.,
            py::arg("activation_scale") = 1.,
            py::arg("parameter_reads") = std::vector<double>{},
            py::arg("diff_inputs") = std::nullopt,
            py::arg("trainable_parameters") = std::nullopt,
            py::arg("diff_outputs") = std::nullopt
        )
        .def(
            "evaluate",
            &Plan::evaluate,
            py::arg("machine"),
            py::arg("phase"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "sweep",
            [](const Plan& plan, const std::vector<Machine>& machines, Phase phase) {
                return plan.sweep(machines, phase);
            },
            py::arg("machines"),
            py::arg("phase"),
            py::call_guard<py::gil_scoped_release>()
        );

    m.def(
        "gemm_io",
        &gemm_io,
        py::arg("m"),
        py::arg("n"),
        py::arg("k"),
        py::arg("batch"),
        py::arg("b_elem"),
        py::arg("compulsory_q"),
        py::arg("sm_sram_bytes")
    );
    m.def(
        "sdpa_io",
        &sdpa_io,
        py::arg("b_heads"),
        py::arg("n_q"),
        py::arg("n_kv"),
        py::arg("d"),
        py::arg("b_elem"),
        py::arg("compulsory_q"),
        py::arg("sm_sram_bytes"),
        py::arg("is_causal") = false
    );
    m.def(
        "gemm_io_exact",
        &gemm_io_exact,
        py::arg("desc"),
        py::arg("m_domain"),
        py::arg("p_eff") = 1.0,
        py::arg("warm_end") = false,
        py::arg("backward") = false
    );
    m.def(
        "gemm_hk_exact",
        &gemm_hk_exact,
        py::arg("desc"),
        py::arg("m_domain"),
        py::arg("p_eff") = 1.0,
        py::arg("warm_end") = false,
        py::arg("backward") = false
    );
    m.def(
        "sdpa_io_fwd_exact",
        &sdpa_io_fwd_exact,
        py::arg("desc"),
        py::arg("m_domain"),
        py::arg("p_eff") = 1.0,
        py::arg("warm_end") = false
    );
    m.def(
        "sdpa_io_bwd_exact",
        &sdpa_io_bwd_exact,
        py::arg("desc"),
        py::arg("m_domain"),
        py::arg("p_eff") = 1.0,
        py::arg("warm_end") = false,
        py::arg("allow_saved_p") = false
    );
    m.def(
        "sdpa_active_counts",
        [](double n_q, double n_k, bool causal, bool bottom_right) {
            const SdpaActiveCounts a = sdpa_active_counts(n_q, n_k, causal, bottom_right);
            return py::make_tuple(a.pairs_per_head, a.n_q_eff, a.n_k_eff);
        },
        py::arg("n_q"),
        py::arg("n_k"),
        py::arg("causal") = false,
        py::arg("bottom_right") = false
    );
    m.def(
        "sdpa_f_seg_exact",
        &sdpa_f_seg_exact,
        py::arg("L"),
        py::arg("d_out"),
        py::arg("d_eff_sq")
    );
}
} // namespace proofline::bindings
