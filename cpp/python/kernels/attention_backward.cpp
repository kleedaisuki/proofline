#include "proofline/kernels/attention_backward.hpp"
#include "attention_contract.hpp"

namespace proofline::bindings {
namespace {
using namespace proofline::kernels::flash;

BackwardPlan
plan(
    const FlashTarget& target,
    const FlashInputs& inputs,
    const std::vector<Count>& mask_shape,
    const std::array<bool, 4>& grad,
    double baseline_bytes,
    std::size_t baseline_kernels,
    double max_registers,
    double backward_ratio
) {
    const auto& [counts, sizes, features, window] = inputs;
    const auto& [b, h, hq, hk, hv, nq, nkv, qk, value, keys, values] = counts;
    const auto& [width, q, k, v, o, mask_bytes] = sizes;
    const auto& [packed, bias, mask, floating_mask, softcap, dropout, causal, bottom_right, native_sdpa] =
        features;
    const BackwardRequest request{
        {b, h, hq, hk, hv, nq, nkv, qk, value, width},
        keys,
        values,
        q,
        k,
        v,
        o,
        mask_bytes,
        mask_shape,
        {grad[0], grad[1], grad[2], grad[3]},
        packed,
        bias,
        mask,
        floating_mask,
        softcap,
        dropout,
        causal,
        bottom_right,
        window.first,
        window.second,
        native_sdpa,
        baseline_bytes,
        baseline_kernels
    };
    py::gil_scoped_release release;
    return plan_backward(
        request,
        target.machine,
        target.policy,
        target.backward,
        target.work,
        max_registers,
        backward_ratio
    );
}
} // namespace

void
bind_attention_backward(py::module_& m) {
    using namespace proofline::kernels::flash;
    py::class_<Reduction>(m, "Reduction")
        .def_readonly("adds", &Reduction::adds)
        .def_readonly("traffic", &Reduction::traffic)
        .def_readonly("duration_us", &Reduction::duration_us);
    py::class_<Gradients>(m, "Gradients")
        .def_readonly("query", &Gradients::query)
        .def_readonly("key", &Gradients::key)
        .def_readonly("value", &Gradients::value)
        .def_readonly("mask", &Gradients::mask);
    py::class_<BackwardPlan>(m, "BackwardPlan")
        .def_readonly("allocation", &BackwardPlan::allocation)
        .def_readonly("pairs", &BackwardPlan::pairs)
        .def_property_readonly(
            "row_domain",
            [](const BackwardPlan& p) {
                constexpr std::array names{"valid", "mask", "leading_rows"};
                return names[static_cast<std::size_t>(p.domain)];
            }
        )
        .def_readonly("active", &BackwardPlan::active)
        .def_readonly("partial", &BackwardPlan::partial)
        .def_readonly("empty", &BackwardPlan::empty)
        .def_readonly("empty_write_bytes", &BackwardPlan::empty_write_bytes)
        .def_readonly("empty_us", &BackwardPlan::empty_us)
        .def_readonly("wave_efficiency", &BackwardPlan::wave_efficiency)
        .def_readonly("reduction_occupancy", &BackwardPlan::reduction_occupancy)
        .def_readonly("packed_score_width", &BackwardPlan::packed_score_width)
        .def_readonly("lse_bytes", &BackwardPlan::lse_bytes)
        .def_readonly("query_bytes", &BackwardPlan::query_bytes)
        .def_readonly("reread_bytes", &BackwardPlan::reread_bytes)
        .def_readonly("query_part", &BackwardPlan::query_part)
        .def_readonly("key_part", &BackwardPlan::key_part)
        .def_readonly("value_part", &BackwardPlan::value_part)
        .def_readonly("mask_part", &BackwardPlan::mask_part)
        .def_readonly("tensor", &BackwardPlan::tensor)
        .def_readonly("alu", &BackwardPlan::alu)
        .def_readonly("sfu", &BackwardPlan::sfu)
        .def_readonly("traffic", &BackwardPlan::traffic)
        .def_readonly("baseline_traffic", &BackwardPlan::baseline_traffic)
        .def_readonly("duration_us", &BackwardPlan::duration_us)
        .def_readonly("baseline_us", &BackwardPlan::baseline_us)
        .def_readonly("key_group", &BackwardPlan::key_group)
        .def_readonly("value_group", &BackwardPlan::value_group)
        .def_readonly("blocks", &BackwardPlan::blocks)
        .def_readonly("mask_writers", &BackwardPlan::mask_writers)
        .def_readonly("ctas", &BackwardPlan::ctas)
        .def_readonly("row_ctas", &BackwardPlan::row_ctas)
        .def_readonly("broadcast_axes", &BackwardPlan::broadcast_axes)
        .def_readonly("preprocess", &BackwardPlan::preprocess)
        .def_readonly("query_merge", &BackwardPlan::query_merge)
        .def_readonly("kv_merge", &BackwardPlan::kv_merge)
        .def_readonly("mask_merge", &BackwardPlan::mask_merge);
    m.def(
        "plan",
        &plan,
        py::arg("target"),
        py::arg("inputs"),
        py::kw_only(),
        py::arg("mask_shape"),
        py::arg("grad"),
        py::arg("baseline_bytes"),
        py::arg("baseline_kernels"),
        py::arg("max_registers"),
        py::arg("backward_ratio")
    );
}
} // namespace proofline::bindings
