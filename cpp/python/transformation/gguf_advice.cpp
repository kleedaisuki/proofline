#include <proofline/transformation/gguf_advice.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <unordered_set>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::gguf;

Study
prepare(
    const py::dict& report,
    py::handle gpu,
    py::handle policy,
    Count batch,
    bool external_draft,
    std::optional<double> measured_ms
) {
    const py::dict info = report["model_info"].cast<py::dict>();
    const Weights weights{
        info["n_backbone_layers"].cast<Count>(),
        info["d_model"].cast<Count>(),
        info["n_ssm_layers"].cast<Count>(),
        info["ssm_heads"].cast<Count>(),
        info["ssm_inner_size"].cast<Count>(),
        info["ssm_state_size"].cast<Count>(),
        info["n_routed_experts"].cast<Count>(),
        info["n_active_routed_experts"].cast<Count>(),
        info["active_dense_weight_bytes"].cast<double>(),
        info["routed_expert_pool_bytes"].cast<double>(),
        info["always_active_weight_bytes"].cast<double>(),
        info["ngram_ple_bytes"].cast<double>(),
        info["mtp_nextn_bytes"].cast<double>()
    };
    const Target device{
        gpu.attr("sm_count").cast<Count>(),
        gpu.attr("BW").cast<double>(),
        gpu.attr("tau_graph").cast<double>()
    };
    const Policy rules{
        policy.attr("dispatch_steps").cast<double>(),
        policy.attr("dispatch_floor_us").cast<double>(),
        policy.attr("rows_per_block").cast<Count>(),
        policy.attr("idle_tax").cast<double>(),
        policy.attr("nonlinear_share").cast<double>(),
        policy.attr("mmvq_max_batch").cast<Count>(),
        policy.attr("small_batch_tax").cast<double>(),
        policy.attr("large_batch_tax").cast<double>(),
        policy.attr("gap_share").cast<double>(),
        policy.attr("max_draft_length").cast<Count>(),
        policy.attr("moe_scale").cast<double>(),
        policy.attr("dense_scale").cast<double>(),
        policy.attr("min_gain").cast<double>()
    };
    std::optional<Draft> draft;
    if (!report["speculative"].is_none()) {
        const py::dict d = report["speculative"].cast<py::dict>();
        draft = Draft{
            d["spec_tokens"].cast<Count>(),
            d["cycle_floor_ms"].cast<double>(),
            d["draft_propose_floor_ms"].cast<double>(),
            d["expected_accept_tokens"].cast<double>(),
            d["is_block_diffusion_draft"].cast<bool>()
        };
    }
    return {
        weights,
        device,
        rules,
        batch,
        report["prompt_len"].cast<Count>(),
        report["gen_len"].cast<Count>() > 0,
        external_draft,
        report["fits_vram_cleanly"].cast<bool>(),
        report["TTFT_floor_s"].cast<double>(),
        report["TPOT_no_draft_floor_ms"].cast<double>(),
        draft,
        measured_ms
    };
}

Advice
advise_tensors(
    const Study& study,
    const py::dict& table,
    const std::unordered_set<Count>& nonlinear,
    std::optional<routing::Placement> placement
) {
    std::vector<Tensor> tensors;
    tensors.reserve(table.size());
    for (const auto& entry : table) {
        const auto tensor = entry.second.cast<py::tuple>();
        const auto dims = tensor[0].cast<py::tuple>();
        const Count type = tensor[1].cast<Count>();
        tensors.push_back(
            {entry.first.cast<std::string>(),
             dims.size(),
             dims.size() > 1 ? dims[1].cast<Count>() : 0,
             type,
             tensor[2].cast<double>(),
             nonlinear.contains(type)}
        );
    }
    py::gil_scoped_release release;
    return advise(study, tensors, placement);
}
} // namespace

void
bind_gguf_advice(py::module_& m) {
    using namespace proofline::transformation::gguf;
    py::enum_<Change>(m, "Change")
        .value("LOOKUP", Change::Lookup)
        .value("HORIZONTAL", Change::Horizontal)
        .value("PERSISTENT", Change::Persistent)
        .value("DRAFT_LENGTH", Change::DraftLength)
        .value("OFFLOAD", Change::Offload)
        .value("STRIP", Change::Strip);
    py::class_<Recommendation>(m, "Recommendation")
        .def_readonly("change", &Recommendation::change)
        .def_readonly("saved_us", &Recommendation::saved_us)
        .def_readonly("share_pct", &Recommendation::share_pct);
    py::class_<Trial>(m, "Trial")
        .def_readonly("tokens", &Trial::tokens)
        .def_readonly("verify_batch", &Trial::verify_batch)
        .def_readonly("expected", &Trial::expected)
        .def_readonly("throughput", &Trial::throughput);
    py::class_<Blocker>(m, "Blocker")
        .def_readonly("layer", &Blocker::layer)
        .def_readonly("formats", &Blocker::formats);
    py::class_<Advice>(m, "Advice")
        .def_readonly("ranked", &Advice::ranked)
        .def_readonly("blockers", &Advice::blockers)
        .def_readonly("sweep", &Advice::sweep)
        .def_readonly("verify_batch", &Advice::verify_batch)
        .def_readonly("siblings", &Advice::siblings)
        .def_readonly("pairs", &Advice::pairs)
        .def_readonly("skinny", &Advice::skinny)
        .def_readonly("best_tokens", &Advice::best_tokens)
        .def_readonly("best_batch", &Advice::best_batch)
        .def_readonly("nonlinear_share", &Advice::nonlinear_share)
        .def_readonly("ssm_state_bytes", &Advice::ssm_state_bytes)
        .def_readonly("ssm_intermediate_bytes", &Advice::ssm_intermediate_bytes)
        .def_readonly("alpha", &Advice::alpha)
        .def_readonly("gain", &Advice::gain)
        .def_readonly("floor_ms", &Advice::floor_ms)
        .def_readonly("reference_ms", &Advice::reference_ms)
        .def_readonly("headroom_ms", &Advice::headroom_ms);
    py::class_<Study>(m, "Study")
        .def(py::init(&prepare))
        .def_property_readonly("needs_offload", &Study::needs_offload)
        .def("advise", &advise_tensors);
}
} // namespace proofline::bindings
