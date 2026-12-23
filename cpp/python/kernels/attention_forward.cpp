#include "proofline/kernels/attention_forward.hpp"
#include "attention_contract.hpp"

namespace proofline::bindings {
namespace {
using namespace proofline::kernels::flash;
using Row = std::pair<double, std::optional<double>>;

ForwardPlan
solve(
    const FlashTarget& target,
    const FlashInputs& inputs,
    bool absorbed_gqa,
    bool aliased_qk,
    bool inference,
    double max_registers,
    const std::vector<Row>& observed
) {
    const auto& [counts, sizes, features, window] = inputs;
    const auto& [b, h, hq, hk, hv, nq, nkv, qk, value, keys, values] = counts;
    const auto& [bytes, q, k, v, out, mask_bytes] = sizes;
    const auto& [packed, bias, mask, floating_mask, softcap, dropout, causal, bottom_right, native_sdpa] =
        features;
    const Forward request{
        {b, h, hq, hk, hv, nq, nkv, qk, value, bytes},
        q,
        k,
        v,
        out,
        mask_bytes,
        mask || bias,
        causal,
        softcap,
        dropout,
        bottom_right,
        window.first,
        window.second,
        native_sdpa,
        absorbed_gqa,
        packed,
        aliased_qk,
        inference,
        max_registers
    };
    py::gil_scoped_release release;
    std::vector<Access> baseline;
    baseline.reserve(observed.size());
    for (const auto& [traffic, output] : observed)
        baseline.push_back({traffic, output});
    return plan_forward(
        request,
        target.machine,
        target.policy,
        target.forward,
        target.work,
        baseline
    );
}
} // namespace

void
bind_attention_forward(py::module_& module) {
    using Axis = std::vector<std::uint32_t>;
    module.def(
        "tile_space",
        [](const Axis& rows, const Axis& columns, const Axis& threads, Count wide, bool backward) {
            return tile_space(rows, columns, threads, wide, backward);
        }
    );
    py::class_<FlashTarget>(module, "Target")
        .def(
            py::init([](const resources::ResourceProfile& profile,
                        const resources::EffectiveArchitecture& architecture,
                        const std::string& format,
                        py::handle policy,
                        const fusion::TileSpace& forward,
                        const fusion::TileSpace& backward,
                        const performance::AttentionAccounting& work) {
                return FlashTarget{
                    machine(profile, architecture, format),
                    flash_policy(policy),
                    forward,
                    backward,
                    work
                };
            })
        );
    py::class_<Allocation>(module, "Allocation")
        .def_readonly("rows", &Allocation::rows)
        .def_readonly("columns", &Allocation::columns)
        .def_readonly("threads", &Allocation::threads)
        .def_readonly("shared", &Allocation::shared)
        .def_readonly("registers", &Allocation::registers)
        .def_readonly("resident", &Allocation::resident)
        .def_readonly("occupancy", &Allocation::occupancy)
        .def_readonly("feasible", &Allocation::feasible)
        .def_readonly("risk", &Allocation::risk);
    py::class_<ForwardPlan>(module, "ForwardPlan")
        .def_readonly("tile", &ForwardPlan::tile)
        .def_readonly("group", &ForwardPlan::group)
        .def_readonly("key_group", &ForwardPlan::key_group)
        .def_readonly("value_group", &ForwardPlan::value_group)
        .def_readonly("reduction_ctas", &ForwardPlan::reduction_ctas)
        .def_readonly("split", &ForwardPlan::split)
        .def_readonly("base_ctas", &ForwardPlan::base_ctas)
        .def_readonly("ctas", &ForwardPlan::ctas)
        .def_readonly("pairs", &ForwardPlan::pairs)
        .def_readonly("wave", &ForwardPlan::wave)
        .def_readonly("output", &ForwardPlan::output)
        .def_readonly("unfused", &ForwardPlan::unfused)
        .def_readonly("main", &ForwardPlan::main)
        .def_readonly("partial_output", &ForwardPlan::partial_output)
        .def_readonly("lse", &ForwardPlan::lse)
        .def_readonly("reduction", &ForwardPlan::reduction)
        .def_readonly("work", &ForwardPlan::work)
        .def_readonly("reduction_work", &ForwardPlan::reduction_work)
        .def_readonly("unfused_us", &ForwardPlan::unfused_us)
        .def_readonly("main_us", &ForwardPlan::main_us)
        .def_readonly("reduction_us", &ForwardPlan::reduction_us)
        .def_readonly("reduction_occupancy", &ForwardPlan::reduction_occupancy)
        .def_readonly("empty", &ForwardPlan::empty);
    module.def(
        "plan",
        &solve,
        py::arg("target"),
        py::arg("inputs"),
        py::kw_only(),
        py::arg("absorbed_gqa"),
        py::arg("aliased_qk"),
        py::arg("inference"),
        py::arg("max_registers"),
        py::arg("observed")
    );
}
} // namespace proofline::bindings
