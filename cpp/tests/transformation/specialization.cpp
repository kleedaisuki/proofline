#include "proofline/transformation/specialization.hpp"
#include "proofline/resources/catalog.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::transformation;
    using proofline::kernels::KernelSpec;
    const std::array kernels{
        KernelSpec{"pointwise", "triton", "fp32", "exact", {"add", "relu", "mul"}}
    };
    const std::array scenarios{
        Scenario{{128}, 60, 12, 5},
        Scenario{{512}, 25, 30, 14},
        Scenario{{2048}, 10, 100, 70},
        Scenario{{17}, 5, 50, 90},
    };
    DispatchPolicy policy{Specialize::Hybrid, true, 1.e12, 1., 0.5};
    const Portfolio profile = plan_specializations(kernels, scenarios, policy).front();
    assert(profile.reason.empty() && profile.adaptive);
    assert(profile.variants.size() == 4 && profile.variants.back().shape.empty());
    assert(
        profile.excluded_shapes.size() == 1 && profile.excluded_shapes.front() == InputShape{17}
    );
    assert(std::abs(*profile.baseline_us - 27.2) < 1.e-10);
    assert(std::abs(*profile.expected_us - 16.5) < 1.e-10);
    const Portfolio unsupported = plan_specializations(
                                      kernels,
                                      scenarios,
                                      policy,
                                      &proofline::resources::builtin_target("mi300x")
    )
                                      .front();
    assert(!unsupported.reason.empty() && unsupported.variants.empty());
    assert(unsupported.expected_us == profile.baseline_us);

    // Prioritize 60% * 7us over 10% * 30us. Split observations of the same
    // shape have a single guard, even when individual samples disagree.
    policy.max_variants = 1;
    policy.dynamic = false;
    policy.mode = Specialize::Aot;
    policy.setup_us = 100;
    policy.reuse = 100;
    const std::array duplicates{
        Scenario{{128}, 10, 10, 18},
        Scenario{{512}, 10, 100, 70},
        Scenario{{128}, 80, 10, 5},
    };
    const Portfolio limited = plan_specializations(kernels, duplicates, policy).front();
    assert(!limited.adaptive && limited.variants.size() == 1);
    assert(limited.variants.front().shape == InputShape{128});
    assert(std::abs(*limited.expected_us - 17.3) < 1.e-10);
    policy.dispatch_us = 3;
    const Portfolio reference = plan_specializations(kernels, duplicates, policy).front();
    assert(!reference.reason.empty() && reference.variants.empty());
    assert(reference.expected_us == reference.baseline_us);

    policy.mode = Specialize::Jit;
    assert(plan_specializations(kernels, {}, policy).front().variants.empty());
    policy.dynamic = true;
    const Portfolio dynamic = plan_specializations(kernels, {}, policy).front();
    assert(dynamic.variants.size() == 1 && dynamic.variants.front().shape.empty());
    assert(dynamic.adaptive && !dynamic.baseline_us && !dynamic.expected_us);
    const std::array invalid{Scenario{{32}, -1, 1, 2}};
    try {
        (void)plan_specializations(kernels, invalid, policy);
        assert(false);
    } catch (const std::invalid_argument&) {}

    // Unobserved bare GEMM offers zero fusion gain over cuBLAS and must be rejected.
    const auto& h100 = proofline::resources::builtin_target("h100");
    const std::array bare_gemm{KernelSpec{"gemm", "triton", "fp16", "algebraic", {}}};
    const std::array gemm_shape{Scenario{{128, 4096}, 1.}};
    const DispatchPolicy zero_overhead{Specialize::Hybrid, true, h100.bandwidth(), 10., 0., 0.};
    const Portfolio bare_plan = plan_specializations(bare_gemm, gemm_shape, zero_overhead, &h100).front();
    assert(bare_plan.variants.empty() && !bare_plan.reason.empty());
    assert(bare_plan.expected_us == bare_plan.baseline_us);
    assert(*bare_plan.baseline_us > 15.);

    // Unobserved large GEMM with a naive square-tile Triton kernel loses to cuBLAS + ReLU
    // once tile/precision/uncoalesced penalties are priced (preventing RTX 5090 / T4 SwiGLU regressions).
    const std::array fused_gemm{KernelSpec{"gemm", "triton", "fp16", "algebraic", {"relu"}}};
    const Portfolio large_fused = plan_specializations(fused_gemm, gemm_shape, zero_overhead, &h100).front();
    assert(large_fused.variants.empty() && !large_fused.reason.empty());
    assert(*large_fused.baseline_us > *bare_plan.baseline_us);

    // Small launch-bound GEMM + epilogue (where fusing removes a full 10us launch) IS accepted.
    const std::array small_gemm_shape{Scenario{{16, 64}, 1.}};
    const Portfolio small_fused =
        plan_specializations(fused_gemm, small_gemm_shape, zero_overhead, &h100).front();
    assert(small_fused.variants.size() == 2 && small_fused.variants.back().shape.empty());
    assert(*small_fused.expected_us < *small_fused.baseline_us);

    // T4 FP16 SwiGLU (8x128x1024) must be rejected (prevents 13.5x regression from naive ieee tile).
    const auto& t4 = proofline::resources::builtin_target("t4");
    const std::array t4_swiglu{KernelSpec{"gemm", "triton", "fp16", "numerical", {"silu"}}};
    const std::array t4_shape{Scenario{{8, 128, 1024}, 1.}};
    const DispatchPolicy t4_policy{Specialize::Aot, true, t4.bandwidth(), 10., 0., 0.};
    const Portfolio t4_plan = plan_specializations(t4_swiglu, t4_shape, t4_policy, &t4).front();
    assert(t4_plan.variants.empty() && !t4_plan.reason.empty());

    // RTX 5090 BF16 SwiGLU (8x128x1024) must also be rejected, while 5-op pointwise chain is accepted.
    const auto& rtx5090 = proofline::resources::builtin_target("rtx5090_measured");
    const std::array r5090_swiglu{KernelSpec{"gemm", "triton", "bf16", "numerical", {"silu"}}};
    const DispatchPolicy r5090_policy{Specialize::Aot, true, rtx5090.bandwidth(), 10.32, 0., 0.};
    const Portfolio r5090_gemm =
        plan_specializations(r5090_swiglu, t4_shape, r5090_policy, &rtx5090).front();
    assert(r5090_gemm.variants.empty() && !r5090_gemm.reason.empty());

    const std::array r5090_pw{
        KernelSpec{"pointwise", "triton", "bf16", "numerical", {"add", "relu", "mul", "sigmoid", "sub"}}
    };
    const std::array pw_shape{Scenario{{32, 256, 1024}, 1.}};
    const Portfolio r5090_pw_plan =
        plan_specializations(r5090_pw, pw_shape, r5090_policy, &rtx5090).front();
    assert(r5090_pw_plan.variants.size() == 2 && r5090_pw_plan.reason.empty());
    assert(*r5090_pw_plan.expected_us < *r5090_pw_plan.baseline_us);

    // Unobserved single-op pointwise has zero launch/stream savings and must be rejected.
    const std::array single_op{KernelSpec{"pointwise", "triton", "fp32", "exact", {"relu"}}};
    const std::array single_shape{Scenario{{128}, 1.}};
    const Portfolio single_plan =
        plan_specializations(single_op, single_shape, zero_overhead, &h100).front();
    assert(single_plan.variants.empty() && !single_plan.reason.empty());
    assert(single_plan.expected_us == single_plan.baseline_us);

    // Dynamic empty-scenario GEMMs (bare or fused) defer to cuBLAS without shape/timing evidence.
    const Portfolio dynamic_bare = plan_specializations(bare_gemm, {}, zero_overhead, &h100).front();
    assert(dynamic_bare.variants.empty() && !dynamic_bare.reason.empty());
    const Portfolio dynamic_fused = plan_specializations(fused_gemm, {}, zero_overhead, &h100).front();
    assert(dynamic_fused.variants.empty() && !dynamic_fused.reason.empty());

    // Standalone RMSNorm and Softmax fuse multi-step reductions even when ops is empty.
    for (const char* family : {"rmsnorm", "softmax"}) {
        const std::array norm_spec{KernelSpec{family, "triton", "fp16", "algebraic", {}}};
        const Portfolio norm_plan =
            plan_specializations(norm_spec, gemm_shape, zero_overhead, &h100).front();
        assert(norm_plan.variants.size() == 2 && norm_plan.reason.empty());
        assert(*norm_plan.expected_us < *norm_plan.baseline_us);
    }
}
