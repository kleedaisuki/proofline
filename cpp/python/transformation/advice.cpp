#include "proofline/transformation/advice.hpp"
#include "../../src/kernels/schedule_tags.hpp"

#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::advice;

template <class T>
T
field(py::handle source, const char* name) {
    return source.attr(name).cast<T>();
}

Policy
policy(py::handle pipeline, Count max_registers) {
    const auto w = pipeline.attr("wave");
    const auto p = pipeline.attr("advice");
    return {
        {field<Count>(w, "small_rows"),
         field<Count>(w, "middle_rows"),
         field<Count>(w, "large_rows"),
         field<Count>(w, "narrow_columns"),
         field<Count>(w, "wide_columns"),
         field<Count>(w, "wide_after"),
         field<double>(w, "efficiency_floor"),
         field<double>(w, "skinny_below"),
         field<double>(w, "min_penalty_us"),
         field<double>(w, "min_schedule_gain_us"),
         field<double>(w, "fallback_recovery")},
        field<double>(p, "min_gain_us"),
        field<double>(p, "layout_floor_us"),
        field<std::size_t>(p, "reuse_steps"),
        field<double>(p, "panel_factor"),
        field<Count>(p, "small_rank"),
        field<double>(p, "panel_floor_us"),
        field<double>(p, "scatter_fan_in"),
        field<double>(p, "scatter_extra_transfers"),
        field<double>(p, "scatter_floor_us"),
        max_registers
    };
}

template <typename T>
T
number(const py::dict& d, const char* key, T fallback = {}) {
    return d.contains(key) ? d[key].cast<T>() : fallback;
}

Observations
observe(py::handle dag) {
    Observations result;
    const auto nodes = field<py::sequence>(dag, "nodes");
    const auto summary = field<py::dict>(dag, "notes")["stage_summary"].cast<py::dict>();
    result.kernels = summary["n_kernels"].cast<std::size_t>();
    result.reuse_steps = summary["max_param_reuse"].cast<std::size_t>();
    const py::dict syncs = summary["host_sync_ops"].cast<py::dict>();
    for (const auto& entry : syncs)
        result.sync_calls += entry.second.cast<std::size_t>();
    for (const py::handle node : nodes) {
        const std::string kind = field<std::string>(node, "kind");
        if (kind != "gemm" && kind != "conv" && kind != "linalg_decomp" && kind != "scatter_atomic")
            continue;
        const auto id = field<graph::Id>(node, "id");
        const auto attrs = field<py::dict>(node, "attrs");
        if (kind == "linalg_decomp") {
            result.panels.push_back(
                {id,
                 number<Count>(attrs, "panel_serial_steps", 1),
                 number<std::optional<Count>>(attrs, "matrix_rank_min")}
            );
        } else if (kind == "scatter_atomic") {
            result.scatters.push_back(
                {number<double>(attrs, "atomic_fan_in", 1.), field<double>(node, "Q_fwd")}
            );
        } else {
            const bool dense =
                kind == "gemm" && attrs.contains("m") && attrs.contains("n") && attrs.contains("k");
            const auto root = field<bool>(node, "requires_grad_param")
                                  ? number<std::optional<graph::Id>>(attrs, "input_root_id")
                                  : std::nullopt;
            std::optional<Shape> shape;
            if (dense)
                shape = Shape{
                    number<Count>(attrs, "m"),
                    number<Count>(attrs, "n"),
                    number<Count>(attrs, "k"),
                    number<Count>(attrs, "batch", 1)
                };
            result.projections.push_back(
                {id,
                 root,
                 number<double>(attrs, "act_in_bytes"),
                 field<double>(node, "W_fwd"),
                 shape}
            );
        }
    }
    return result;
}

Changes
changes(const py::dict& canonical, const py::dict& layout) {
    Changes result;
    result.attention_groups = number<std::size_t>(canonical, "manual_sdpa_collapsed");
    result.attention_mb = number<double>(canonical, "manual_sdpa_saved_MB");
    for (const char* key :
         {"zero_identity_eliminated_ops",
          "cse_eliminated_ops",
          "dce_pruned_ops",
          "eval_bn_folded",
          "assoc_chains_canonicalized"})
        result.algebraic_ops += number<std::size_t>(canonical, key);
    for (const char* key :
         {"zero_identity_eliminated_GFLOP",
          "cse_eliminated_GFLOP",
          "assoc_saved_GFLOP",
          "eval_bn_saved_GFLOP"})
        result.algebraic_gflops += number<double>(canonical, key);
    result.copy_us = number<double>(layout, "est_explicit_copy_us");
    result.layout_issues =
        py::len(layout["coalescing_hotspots"]) || py::len(layout["alignment_issues"]);
    result.layout_events = number<std::size_t>(layout, "n_copy_events")
                           || number<std::size_t>(layout, "n_coalescing_hotspots")
                           || number<std::size_t>(layout, "n_alignment_issues");
    return result;
}

// Adapter snapshot: retain typed facts only, never Python objects. The
// standalone C++ API can instead construct a borrowed Request directly.
struct Study {
    performance::TraceCheck checked;
    graph::Estimate canonical;
    Observations observed;
    Changes delta;
};
} // namespace

void
bind_advice(py::module_& m) {
    using namespace proofline::transformation::advice;
    py::enum_<Change>(m, "Change")
        .value("EPILOGUE", Change::Epilogue)
        .value("SIBLINGS", Change::Siblings)
        .value("ATTENTION", Change::Attention)
        .value("ALGEBRAIC", Change::Algebraic)
        .value("RETILE", Change::Retile)
        .value("LAYOUT", Change::Layout)
        .value("REUSE", Change::Reuse)
        .value("PANEL", Change::Panel)
        .value("SCATTER", Change::Scatter)
        .value("GRADIENT", Change::Gradient);
    py::class_<Recommendation>(m, "Recommendation")
        .def_readonly("change", &Recommendation::change)
        .def_readonly("index", &Recommendation::index)
        .def_readonly("saved_us", &Recommendation::saved_us)
        .def_readonly("share_percent", &Recommendation::share_percent);
    py::class_<Siblings>(m, "Siblings")
        .def_readonly("nodes", &Siblings::nodes)
        .def_readonly("saved_bytes", &Siblings::saved_bytes)
        .def_readonly("wave_seconds", &Siblings::wave_seconds);
    py::class_<Starved>(m, "Starved")
        .def_readonly("node", &Starved::node)
        .def_readonly("shape", &Starved::shape)
        .def_readonly("recovered_us", &Starved::recovered_us)
        .def_property_readonly("ctas", [](const Starved& op) { return op.wave.blocks; })
        .def_property_readonly("occupancy", [](const Starved& op) { return op.wave.utilization; })
        .def_property_readonly("best", [](const Starved& op) -> py::object {
            if (!op.best)
                return py::none();
            const auto& row = *op.best;
            return py::make_tuple(
                kernels::schedule_tags::kinds.at(static_cast<std::size_t>(row.tile.strategy.kind)),
                py::make_tuple(row.tile.m, row.tile.n, row.tile.k),
                row.tile.strategy.split,
                row.ctas,
                row.wave_efficiency,
                row.workspace
            );
        });
    py::class_<Advice>(m, "Advice")
        .def_readonly("ranked", &Advice::ranked)
        .def_property_readonly(
            "algebraic_ops",
            [](const Advice& a) { return a.changes.algebraic_ops; }
        )
        .def_property_readonly(
            "algebraic_gflops",
            [](const Advice& a) { return a.changes.algebraic_gflops; }
        )
        .def_readonly("current_us", &Advice::current_us)
        .def_readonly("headroom_us", &Advice::headroom_us)
        .def_readonly("speedup", &Advice::speedup)
        .def_readonly("denominator_us", &Advice::denominator_us)
        .def_readonly("spill_bytes", &Advice::spill_bytes)
        .def_readonly("siblings", &Advice::siblings)
        .def_readonly("starved", &Advice::starved)
        .def_readonly("small_panels", &Advice::small_panels)
        .def_readonly("scatters", &Advice::scatters)
        .def_readonly("max_fan_in", &Advice::max_fan_in);
    py::class_<Policy>(m, "Policy")
        .def(py::init(&policy), py::arg("pipeline"), py::arg("max_registers"));
    py::class_<Study>(m, "Study")
        .def(
            py::init([](py::handle dag,
                        const performance::TraceCheck& checked,
                        const graph::Estimate& canonical,
                        const py::dict& stats,
                        const py::dict& layout) {
                return Study{checked, canonical, observe(dag), changes(stats, layout)};
            }),
            py::arg("dag"),
            py::arg("checked"),
            py::arg("canonical"),
            py::arg("stats"),
            py::arg("layout")
        )
        .def_property_readonly(
            "has_gemm",
            [](const Study& study) {
                return std::any_of(
                    study.observed.projections.begin(),
                    study.observed.projections.end(),
                    [](const Projection& p) { return p.shape.has_value(); }
                );
            }
        )
        .def(
            "recommend",
            [](const Study& study,
               const resources::ResourceProfile& profile,
               const std::string& format,
               const Policy& settings,
               const kernels::GemmPlanner* planner,
               bool eager,
               const std::vector<double>& backward,
               double joint) {
                const graph::Machine machine = performance::dag_target(profile, format);
                const auto sms = static_cast<Count>(profile.device().sms);
                return recommend(
                    {study.checked,
                     study.observed,
                     study.delta,
                     study.canonical,
                     machine,
                     sms,
                     eager,
                     backward,
                     joint},
                    settings,
                    planner
                );
            },
            py::arg("profile"),
            py::arg("format"),
            py::arg("policy"),
            py::kw_only(),
            py::arg("planner"),
            py::arg("eager"),
            py::arg("backward"),
            py::arg("joint"),
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
