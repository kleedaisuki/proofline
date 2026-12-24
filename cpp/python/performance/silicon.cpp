#include "proofline/performance/silicon.hpp"
#include "proofline/microarch.hpp"
#include "proofline/performance/analysis.hpp"
#include "operations.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace performance;

using operation_adapter::describe;
using operation_adapter::Policy;

struct Demand {
    std::vector<microarch::Stage> stages;
};

double
shape_numel(const py::object& shape_obj) {
    if (!shape_obj || shape_obj.is_none()) {
        return 0.0;
    }
    try {
        double prod = 1.0;
        bool any = false;
        for (const py::handle item : shape_obj) {
            prod *= item.cast<double>();
            any = true;
        }
        return any ? prod : 0.0;
    } catch (const py::error_already_set&) {
        PyErr_Clear();
        return 0.0;
    } catch (const std::exception&) {
        return 0.0;
    }
}

// Refine per-op physical unit classification (exact hardware MUFU instruction counts)
// before passing Operation into model_stages, without altering custom kind_mix hooks.
void
refine_physical_units(Operation& op, py::handle py_node, const py::dict& attrs, const StagePolicy& policy) {
    if (op.units.has_value()) {
        return;
    }
    const double work = op.node.costs.work;
    if (work <= 0.0) {
        return;
    }
    if (policy.kind_mix.contains(op.kind)) {
        return;
    }
    const double out_numel = shape_numel(operation_adapter::lookup(attrs, py::str("out_shape")));
    const double n_elem = out_numel > 0.0 ? out_numel : (work / 4.0);

    // 1. pow(x, k): integer small powers (e.g. pow(x, 2) inside F.rms_norm) require ZERO SFU!
    if (op.name == "pow") {
        double exp_val = std::numeric_limits<double>::quiet_NaN();
        if (const py::object sv = operation_adapter::lookup(attrs, py::str("pos_scalar_val"));
            sv && !sv.is_none()) {
            exp_val = sv.cast<double>();
        } else if (const py::object sv2 = operation_adapter::lookup(attrs, py::str("scalar_val"));
                   sv2 && !sv2.is_none()) {
            exp_val = sv2.cast<double>();
        }
        if (std::isfinite(exp_val)) {
            const double rounded = std::round(exp_val);
            if (std::abs(exp_val - rounded) < 1e-9 && rounded >= 0.0 && rounded <= 4.0) {
                op.units = UnitMix{0.0, n_elem, 0.0};
                return;
            }
            if (std::abs(std::abs(exp_val) - 0.5) < 1e-9) {
                op.units = UnitMix{0.0, 0.0, n_elem};
                return;
            }
        }
        op.units = UnitMix{0.0, n_elem, 2.0 * n_elem};
        return;
    }

    // 2. Piecewise-linear / square ops: ZERO SFU!
    if (op.name == "square" || op.name == "hardswish" || op.name == "hardsigmoid") {
        op.units = UnitMix{0.0, work, 0.0};
        return;
    }

    // 3. Norm reductions: 1 rsqrt per normalized row (NOT per element!).
    if (op.kind == "reduce" && op.name.find("norm") != std::string::npos) {
        double norm_inner = shape_numel(operation_adapter::lookup(attrs, py::str("normalized_shape")));
        double rows = 1.0;
        if (out_numel > 0.0 && norm_inner > 0.0) {
            rows = std::max(1.0, out_numel / norm_inner);
        } else if (const py::object in_sh = operation_adapter::lookup(attrs, py::str("in_shapes"));
                   in_sh && !in_sh.is_none()) {
            try {
                auto seq = in_sh.cast<py::sequence>();
                if (py::len(seq) > 0) {
                    const py::sequence s0 = seq[0].cast<py::sequence>();
                    const std::size_t nd = py::len(s0);
                    if (nd >= 1) {
                        const double last = std::max(1.0, s0[nd - 1].cast<double>());
                        const double tot = shape_numel(s0);
                        rows = std::max(1.0, tot / last);
                    }
                }
            } catch (const std::exception&) {
                rows = std::max(1.0, work / 600.0);
            }
        }
        const double sfu_ops = std::min(work, rows);
        op.units = UnitMix{0.0, std::max(0.0, work - sfu_ops), sfu_ops};
        return;
    }

    // 4. Softmax: 1 MUFU.EX2 per element + 1 MUFU.RCP per row.
    if (op.name.find("softmax") != std::string::npos) {
        double n_soft = out_numel > 0.0 ? out_numel : (work / 5.0);
        double rows = 1.0;
        if (const py::object out_sh = operation_adapter::lookup(attrs, py::str("out_shape"));
            out_sh && !out_sh.is_none()) {
            try {
                const py::sequence s0 = out_sh.cast<py::sequence>();
                const std::size_t nd = py::len(s0);
                if (nd >= 1) {
                    const double last = std::max(1.0, s0[nd - 1].cast<double>());
                    rows = std::max(1.0, n_soft / last);
                }
            } catch (const std::exception&) {
                rows = 1.0;
            }
        }
        const double sfu_ops = n_soft + rows;
        op.units = UnitMix{0.0, 3.0 * n_soft, sfu_ops};
        return;
    }

    // 5. Pure scalar transcendental ops (exp/log/rsqrt/sqrt/sin/cos/tanh/sigmoid/softplus/reciprocal):
    // 1 hardware MUFU instruction per element (NOT 4x FLOPs!).
    if (!op.complex
        && (op.name == "exp" || op.name == "exp2" || op.name == "expm1" || op.name == "log"
            || op.name == "log2" || op.name == "log10" || op.name == "log1p"
            || op.name == "rsqrt" || op.name == "sqrt" || op.name == "sin" || op.name == "cos"
            || op.name == "tanh" || op.name == "sigmoid" || op.name == "softplus"
            || op.name == "reciprocal")) {
        const double alu_ops = (op.name == "exp2" || op.name == "log2" || op.name == "rsqrt"
                                || op.name == "sqrt" || op.name == "sin" || op.name == "cos"
                                || op.name == "tanh" || op.name == "reciprocal")
                                   ? 0.0
                                   : n_elem;
        op.units = UnitMix{0.0, alu_ops, n_elem};
        return;
    }

    // 6. Mixed activations (silu, gelu, mish): 1 MUFU op per element + 3-4 ALU ops.
    if (!op.complex && (op.name == "silu" || op.name == "gelu" || op.name == "mish")) {
        op.units = UnitMix{0.0, 3.0 * n_elem, n_elem};
        return;
    }
    (void)py_node;
}

// Compute single reduced fiber bytes for reduction ops (avoids false grid sync on row-local sum).
double
extract_fiber_bytes(const py::dict& attrs, double act_in_bytes, double out_bytes) {
    if (act_in_bytes <= 0.0 || out_bytes <= 0.0) {
        return 0.0;
    }
    if (const py::object rdims = operation_adapter::lookup(attrs, py::str("reduce_dims"));
        rdims && !rdims.is_none()) {
        // Each output element reduces (act_in_bytes / out_bytes) bytes along reduced axes.
        const double out_elems = shape_numel(operation_adapter::lookup(attrs, py::str("out_shape")));
        if (out_elems >= 1.0) {
            return std::max(1.0, act_in_bytes / out_elems);
        }
    }
    return 0.0;
}

Policy
read_policy(py::handle row) {
    const auto tokens = [row](const char* name) { return row.attr(name).cast<Tokens>(); };
    const auto number = [row](const char* name) { return row.attr(name).cast<double>(); };
    const py::object mixes = row.attr("mix");
    const auto mix = [&mixes](const char* name) { return mixes[name].cast<UnitMix>(); };
    return {
        {tokens("pointwise"),
         tokens("nonlinear"),
         tokens("barriers"),
         tokens("local_reductions"),
         tokens("pure_sfu"),
         tokens("mixed_sfu"),
         py::dict(row.attr("kind_mix")).cast<decltype(StagePolicy::kind_mix)>(),
         mix("softmax"),
         mix("attention"),
         mix("complex_sfu"),
         mix("mixed_sfu"),
         mix("norm"),
         number("local_output_fraction"),
         number("attention_softmax_cap"),
         number("attention_softmax_flops")},
        {tokens("fp16_fallback_arches"),
         tokens("fp8_formats"),
         tokens("fp4_formats"),
         number("usable_fraction"),
         number("unified_spill_gbs") * 1e9,
         number("training_work"),
         number("training_syncs"),
         number("training_param_copies"),
         number("training_spill_transfers"),
         number("tile_memory_floor"),
         number("tile_buffers"),
         number("tile_side_min"),
         number("tile_side_max"),
         number("split_depth"),
         number("split_occupancy")}
    };
}

py::tuple
project(
    const Policy& policy,
    const py::list& nodes,
    const py::object& node_type,
    bool already_fused,
    const operation_adapter::Fields& fields
) {
    std::vector<Operation> operations;
    std::vector<double> node_fibers;
    operations.reserve(nodes.size());
    node_fibers.reserve(nodes.size());
    for (py::handle op : nodes) {
        Operation desc = describe(op, fields);
        const py::dict attrs = op.attr(fields.attrs).cast<py::dict>();
        refine_physical_units(desc, op, attrs, policy.fusion);
        node_fibers.push_back(extract_fiber_bytes(attrs, desc.activation_input, desc.output));
        operations.push_back(std::move(desc));
    }
    FusedStages fused;
    {
        py::gil_scoped_release release;
        fused = model_stages(operations, policy.fusion, already_fused);
    }
    // Enrich fused demand stages with exact per-stage backward unit work & fiber bytes.
    for (std::size_t s = 0; s < fused.stages.size(); ++s) {
        const auto& st = fused.stages[s];
        auto& dem = fused.demand[s];
        const std::size_t root_idx = st.members.front();
        if (root_idx < node_fibers.size() && node_fibers[root_idx] > 0.0) {
            dem.fiber_bytes = node_fibers[root_idx];
        }
        double fwd_total = 0.0;
        double bwd_total = 0.0;
        bool any_grad_flag = false;
        for (const std::size_t m_idx : st.members) {
            const auto& c = operations[m_idx].node.costs;
            fwd_total += c.work;
            bwd_total += c.dx + c.dw;
            any_grad_flag |= (c.gradient_input || c.gradient_parameter);
        }
        if (fwd_total > 0.0 && (bwd_total > 0.0 || !any_grad_flag)) {
            const double ratio = bwd_total / fwd_total;
            dem.bwd_tensor = dem.tensor * ratio;
            dem.bwd_alu = dem.alu * ratio;
            dem.bwd_sfu = dem.sfu * ratio;
            dem.has_explicit_bwd = true;
        }
    }
    py::list out = already_fused ? py::list()
                                 : operation_adapter::materialize(fused, nodes, node_type, fields);
    return py::make_tuple(out, std::move(fused.stage_of), Demand{std::move(fused.demand)});
}

// Materialized Python sequences keep their operands alive during the native batch.
using Row = std::tuple<
    const graph::Plan*,
    const Demand*,
    double,
    double,
    double,
    const resources::ResourceProfile*,
    double,
    std::string
>;

SiliconRequest
request(const Row& row) {
    const auto& [graph, demand, inputs, parameters, outputs, profile, sfu_ratio, trace_format] =
        row;
    if (!graph || !demand || !profile)
        throw std::invalid_argument("missing hardware assessment input");
    return {
        *graph,
        demand->stages,
        {inputs, parameters, outputs},
        *profile,
        sfu_ratio,
        trace_format
    };
}
} // namespace

void
bind_silicon(py::module_& module) {
    py::class_<Demand>(module, "Demand");
    py::class_<SiliconResult>(module, "Result")
        .def_readonly("cost", &SiliconResult::cost)
        .def_readonly("effective_format", &SiliconResult::effective_format)
        .def_readonly("absolute_seconds", &SiliconResult::absolute_seconds)
        .def_readonly("on_chip_bytes", &SiliconResult::on_chip_bytes)
        .def_readonly("usable_bytes", &SiliconResult::usable_bytes)
        .def_readonly("spill_transfers", &SiliconResult::spill_transfers)
        .def_readonly("dominant_wall", &SiliconResult::dominant_wall)
        .def_readonly("floor_us", &SiliconResult::floor_us);
    py::class_<Policy>(module, "Policy")
        .def(py::init(&read_policy))
        .def(
            "classify",
            [fields = operation_adapter::Fields{}](const Policy& policy, py::handle op) {
                Operation desc = describe(op, fields);
                const py::dict attrs = op.attr(fields.attrs).cast<py::dict>();
                refine_physical_units(desc, op, attrs, policy.fusion);
                const auto [tc, alu, sfu] = classify(desc, policy.fusion);
                return py::make_tuple(tc, alu, sfu);
            }
        )
        .def(
            "project",
            [fields = operation_adapter::Fields{}](
                const Policy& policy,
                const py::list& ops,
                const py::object& node_type,
                bool fused
            ) { return project(policy, ops, node_type, fused, fields); }
        )
        .def(
            "tile_side",
            [](const Policy& policy, double capacity, double width) {
                return policy.hardware.tile_side(capacity, width);
            }
        )
        .def(
            "effective_format",
            [](const Policy& policy,
               const resources::ResourceProfile& profile,
               const std::string& dtype) {
                return policy.hardware.effective_format(profile, dtype);
            }
        )
        .def(
            "evaluate",
            [](const Policy& policy,
               const Row& row,
               graph::Phase phase,
               const std::string& dtype,
               double cache_bytes) {
                return assess_hardware(request(row), policy.hardware, phase, dtype, cache_bytes);
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "evaluate_schedule",
            [](const Policy& policy,
               const Row& row,
               graph::Phase phase,
               const std::string& dtype,
               double cache_bytes,
               const microarch::ScheduleConfig& schedule) {
                const SiliconRequest r = request(row);
                const SiliconResult base =
                    assess_hardware(r, policy.hardware, phase, dtype, cache_bytes);
                const auto& p = r.profile;
                const auto& d = p.device();
                const auto bound = r.graph.evaluate(dag_target(p, r.trace_format), phase);
                const bool forward =
                    phase == graph::Phase::Forward || phase == graph::Phase::PersistentForward;
                const double on_chip = base.on_chip_bytes;
                const double width = std::max(1., std::ceil(p.storage_bytes(base.effective_format)));
                const double work_scale =
                    forward ? 1.0
                            : (bound.forward_work > 0.0 && bound.backward_work > 0.0
                                   ? bound.work / bound.forward_work
                                   : (bound.backward_steps == 0.0 ? 1.0 : policy.hardware.training_work));
                const double tc_peak =
                    base.effective_format == "fp16"
                        ? std::max(p.peak_flops("fp16"), p.peak_flops("fp16_accum"))
                        : p.peak_flops(base.effective_format);
                const std::string_view arch = d.architecture;
                double sfu_ratio = r.sfu_fp32_ratio;
                if (arch == "sm70" || arch == "sm75" || arch == "sm80") {
                    sfu_ratio = std::max(sfu_ratio, 0.125);
                } else if (arch == "sm86" || arch == "sm89" || arch == "sm90" || arch == "sm90a"
                           || arch == "sm100" || arch == "sm100a" || arch == "sm103"
                           || arch == "sm120" || arch == "sm120a" || arch == "sm120f") {
                    sfu_ratio = std::max(sfu_ratio, 0.0625);
                }
                const double fp32_r = p.peak_flops("fp32");
                double alu_r = fp32_r;
                if (base.effective_format == "fp64") {
                    alu_r = p.peak_flops("fp64");
                } else if (arch == "sm80" && (base.effective_format == "fp16" || base.effective_format == "fp16_accum")) {
                    alu_r = 4.0 * fp32_r;
                } else if ((arch == "sm70" || arch == "sm75")
                           && (base.effective_format == "fp16" || base.effective_format == "fp16_accum")) {
                    alu_r = 2.0 * fp32_r;
                } else if ((arch == "sm90" || arch == "sm90a" || arch == "sm100"
                            || arch == "sm100a" || arch == "sm103")
                           && (base.effective_format == "fp16" || base.effective_format == "fp16_accum"
                               || base.effective_format == "bf16")) {
                    alu_r = 2.0 * fp32_r;
                }
                const microarch::Machine machine{
                    .tensor_rate = tc_peak,
                    .alu_rate = alu_r,
                    .sfu_rate = p.sfu_flops(sfu_ratio),
                    .bandwidth = d.bandwidth,
                    .l2_bandwidth = d.cache_bandwidth,
                    .spill_bandwidth = p.spill_bandwidth(policy.hardware.unified_spill_bps),
                    .fabric_bandwidth = std::max(
                        1.,
                        d.interconnect_bandwidth != 0 ? d.interconnect_bandwidth : d.host_bandwidth
                    ),
                    .usable_bytes = base.usable_bytes,
                    .l2_bytes = d.cache_capacity,
                    .on_chip_bytes = on_chip,
                    .sms = std::max(1., d.sms),
                    .cluster_size = std::max(1., d.cluster_size),
                    .array_width = d.array_width,
                    .launch_us = d.graph_seconds * 1e6,
                    .grid_sync_us = d.grid_sync_seconds * 1e6,
                    .cluster_sync_us = d.cluster_sync_seconds * 1e6,
                    .fp32_alu_rate = p.peak_flops("fp32"),
                    .sfu_emu_cost = (base.effective_format == "fp32" || base.effective_format == "fp64") ? 10.0 : 6.0,
                    .physical_vram_bytes = std::max(1., p.usable_vram_bytes(0., 1.0)),
                    .l1_smem_rf_bytes = p.sm_onchip_bytes(),
                    .hierarchy = p.memory_hierarchy(true, policy.hardware.unified_spill_bps, 1.0)
                };
                const microarch::Scenario scenario{
                    .traffic = bound.minimum_io,
                    .serial_steps = bound.steps,
                    .params = r.bytes.parameters,
                    .inputs = r.bytes.inputs,
                    .outputs = r.bytes.outputs,
                    .cache = std::max(0., cache_bytes),
                    .work_scale = work_scale,
                    .sync_scale = forward ? 1. : policy.hardware.training_syncs,
                    .param_copies = forward ? 1. : policy.hardware.training_param_copies,
                    .spill_transfers = base.spill_transfers,
                    .tile_side = policy.hardware.tile_side(on_chip, width),
                    .split_depth = policy.hardware.split_depth,
                    .split_occupancy = policy.hardware.split_occupancy,
                    .allow_sfu_emulation = schedule.allow_sfu_emulation
                };
                return microarch::evaluate_schedule(r.demand, machine, scenario, schedule);
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "compare",
            [](const Policy& policy,
               const std::vector<Row>& rows,
               graph::Phase phase,
               const std::string& dtype,
               double cache_bytes) {
                std::vector<SiliconRequest> batch;
                batch.reserve(rows.size());
                for (const Row& row : rows)
                    batch.push_back(request(row));
                return compare_hardware(batch, policy.hardware, phase, dtype, cache_bytes);
            },
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
