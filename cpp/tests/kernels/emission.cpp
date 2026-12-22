#include <cassert>
#include <proofline/kernels/emission.hpp>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;
    const KernelProgram pointwise{
        KernelFamily::Pointwise,
        1,
        {{Op::Constant, {}, 1.0}, {Op::Add, {0, 1}}, {Op::Relu, {2}}, {Op::Mul, {0, 3}}}
    };
    for (const auto backend : {Backend::Triton, Backend::Cuda}) {
        const auto result = emit_kernel(pointwise, backend, "fp32", "exact");
        assert(result.guard.supported);
        assert(result.source.contains("run = dispatch_region"));
        assert(result.source.contains(backend == Backend::Triton ? "@triton.jit" : "__global__"));
        assert(!result.source.contains("import proofline"));
        const KernelProgram softmax{KernelFamily::Softmax, 1, {}};
        assert(!emit_kernel(softmax, backend, "fp32", "exact").guard.supported);
        const std::vector<std::int64_t> shape{17, 127};
        const auto rows = emit_kernel(softmax, backend, "fp32", "algebraic", shape);
        assert(rows.guard.block == 128);
        assert(rows.source.contains("static={(17,127,): (128, 4)}"));
    }
    const auto rejects = [](const KernelProgram& program) {
        try {
            (void)kernel_spec(program, Backend::Triton, "fp32", "numerical");
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Neg, {1}}}}));
    assert(rejects({KernelFamily::Gemm, 2, {{Op::Relu, {1}}}}));
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Where, {0, 0, 0}}}}));
    assert(rejects({KernelFamily::Pointwise, 1, {{Op::Lt, {0, 0}}}}));
}
