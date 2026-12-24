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

    // The gated product consumes both inputs inside the reduction loop;
    // its weight and bias start after the entire pointwise input tuple.
    const KernelProgram gate{KernelFamily::Pointwise, 2, {{Op::Silu, {0}}, {Op::Mul, {2, 1}}}};
    const KernelProgram affine{KernelFamily::Gemm, 3, {{Op::Relu, {0}}}, {}, true, true};
    const KernelProgram matrix{KernelFamily::Gemm, 2, {}};
    const auto linear = emit_tiled_gemm(affine, "gate", &gate);
    const auto loop = linear.find("for step in range");
    const auto compute = linear.find("v2 = (v0 * tl.sigmoid(v0))");
    const auto masked = linear.find("tl.where(valid, v3, 0.0).to(x0.dtype.element_ty)");
    assert(loop < compute && compute < masked && masked < linear.find("tl.dot("));
    assert(linear.contains("def _kernel_gate(x0, x1, x2, x3, out, m, n, k: tl.constexpr,"));
    assert(linear.contains("tl.load(x2 + col[None, :] * k + inner[:, None]"));
    assert(linear.contains("tl.load(x3 + col, mask=col < n"));
    assert(linear.find("acc = acc + tl.load") < linear.find("tl.where(v0 < 0.0"));
    assert(linear.contains("n: int = args[2].shape[0]"));
    assert(linear.contains("tl.store(out +"));
    assert(linear.find("tl.store(") == linear.rfind("tl.store("));
    const auto plain = emit_tiled_gemm(matrix, "plain", &gate);
    assert(plain.contains("def _kernel_plain(x0, x1, x2, out, m, n, k: tl.constexpr,"));
    assert(plain.contains("tl.load(x2 + inner[:, None] * n + col[None, :]"));
    assert(plain.contains("n: int = args[2].shape[1]"));
    const auto direct = emit_tiled_gemm(matrix, "direct");
    assert(direct.contains("def _kernel_direct(x0, x1, out, m, n, k: tl.constexpr,"));
    assert(direct.contains("n: int = args[1].shape[1]"));
    const auto packed = emit_tiled_gemm(affine, "packed", &gate, true);
    assert(packed.contains("def _kernel_packed(x0, x1, x2, out, m, n, k: tl.constexpr,"));
    assert(packed.contains("k: int = args[0].shape[1] // 2"));
    assert(packed.contains("offsets = row[:, None] * 2 * k"));
    assert(packed.contains("tl.load(x0 + 1 * k + offsets"));
    assert(packed.contains("tl.load(x1 + col[None, :] * k + inner[:, None]"));
    const KernelProgram weighted{KernelFamily::RmsNorm, 2, {}, {}, false, true};
    const auto live = emit_dynamic_norm(weighted, "norm");
    assert(live.contains("epsilon: float = args[-1]"));
    assert(live.contains("[grid](*args[:-1], out, width, epsilon,"));
    assert(live.contains("weight = tl.load(x1"));
    LaunchDomain domain;
    domain.shapes = {{17, 127}};
    for (const auto backend : {Backend::Triton, Backend::Cuda}) {
        const auto binding = emit_binding(pointwise, backend, "fp32", "exact", domain, "a", "b");
        assert(binding.guard.supported);
        assert(binding.source.starts_with("dispatch_a = _Dispatch("));
        assert(binding.source.contains("'a', _launch_b,"));
        const auto site = emit_site(pointwise, backend, "fp32", "exact", domain, "a");
        const auto own = emit_binding(pointwise, backend, "fp32", "exact", domain, "a", "a");
        assert(site.source == emit_launcher(pointwise, backend, "a") + "\n\n" + own.source);
    }
    const auto invalid = [](auto&& emit) {
        try {
            (void)emit();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(invalid([&] { return emit_tiled_gemm(matrix, "invalid", &weighted); }));
    assert(invalid([&] { return emit_tiled_gemm(matrix, "x)", &gate); }));
    assert(invalid([&] { return emit_dynamic_norm(weighted, ""); }));
    assert(invalid([&] {
        return emit_dynamic_norm({KernelFamily::RmsNorm, 1, {}, 1e-5}, "fixed");
    }));
    assert(invalid([&] {
        return emit_binding(pointwise, Backend::Triton, "fp32", "exact", domain, "a", "b,a");
    }));
}
