#include <array>
#include <cassert>
#include <proofline/transformation/dispatch_source.hpp>

int
main() {
    using namespace proofline::kernels;
    using namespace proofline::transformation;
    const KernelProgram program{KernelFamily::Pointwise, 1, {{Op::Relu, {0}}, {Op::Square, {1}}}};
    const std::array kernels{kernel_spec(program, Backend::Triton, "fp32", "exact")};
    const std::array scenarios{Scenario{{2, 31}, 1, 8, 3}, Scenario{{3, 31}, 1, 3, 10}};
    const DispatchPolicy policy{Specialize::Hybrid, true, 1.e12, 4};
    const auto plan = plan_specializations(kernels, scenarios, policy).front();
    const auto module = emit_dispatch(program, Backend::Triton, "fp32", "exact", plan, policy.mode);
    assert(module.guard.supported);
    assert(module.source.contains("run = dispatch_region"));
    assert(module.source.contains("excluded=((3,31,),"));
    assert(module.source.contains("mode='hybrid'"));
    assert(module.source.contains("capacity=7"));
}
