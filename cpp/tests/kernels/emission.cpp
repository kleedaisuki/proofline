#include "../../src/kernels/emission_internal.hpp"

#include <cassert>
#include <proofline/kernels/emission.hpp>
#include <stdexcept>

namespace {
void
fixed_product() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram gate{KernelFamily::Pointwise, 2, {{Op::Silu, {0}}, {Op::Mul, {2, 1}}}};
    const KernelProgram gemm{KernelFamily::Gemm, 2, {}, {}, true};
    const auto emit = [&](bool direct, FixedProduct product) {
        return triton_graph_launcher(
            gemm,
            "p",
            TritonForm::PackedGemm,
            &gate,
            direct,
            false,
            {},
            {},
            {},
            false,
            product
        );
    };
    const auto packed = emit(true, {172, 64});
    assert(packed.starts_with("@triton.jit\ndef _kernel_p(x0, x1, out, m, BLOCK: tl.constexpr)"));
    assert(packed.contains("m: int = args[0].numel() // 344"));
    assert(packed.contains("offsets = row[:, None] * 344 + inner[None, :]"));
    assert(packed.contains("x0 + 172 + offsets"));
    assert(packed.contains("triton.cdiv(64, block)"));
    assert(packed.contains("(*args[0].shape[:-1], 64)"));
    assert(!packed.contains(".shape[-1]") && !packed.contains("args[1].shape"));
    // Prefill, the final query and decode share one definition. Only the
    // first use of a given geometry should need the product's tile table.
    const Guard guard = plan_kernel({"gemm", "triton", "fp32", "numerical", {}}, {});
    const auto phased = triton_graph_launcher(
        gemm,
        "p",
        TritonForm::PackedGemm,
        &gate,
        true,
        false,
        {},
        {},
        {},
        false,
        {172, 64},
        guard.buckets
    );
    const std::string selection =
        "block, warps = (16, 2) if m <= 16 else (32, 4) if m <= 32 else (64, 4)";
    assert(!packed.contains(selection));
    assert(phased.contains("def _launch_p(args: tuple[torch.Tensor, ...])"));
    assert(phased.contains(selection));
    assert(phased.find("return hit(args)") < phased.find(selection));
    assert(phased.find("numel() // 344") < phased.find(selection));
    assert(phased.find(selection) < phased.find("triton.cdiv(m, block)"));
    const auto bound = emit(false, {172, 64});
    assert(bound.starts_with("if triton is not None:\n    @triton.jit\n"));
    assert(bound.contains("run(args[0], args[1], out, m, block)"));
    assert(emit(true, {172, {}}).contains("out, m, n, BLOCK: tl.constexpr"));
    assert(emit(true, {{}, 64}).contains("out, m, k: tl.constexpr, BLOCK: tl.constexpr"));
    const auto cuda = cuda_graph_launcher(gemm, "g", true, {}, {}, {}, {172, 64});
    assert(cuda.contains("scalar* out, int m)"));
    assert(cuda.contains("m: int = x.numel() // 172"));
    assert(cuda.contains("(*x.shape[:-1], 64), (m,), grid"));
    assert(cuda_graph_launcher(gemm, "g", false, {}, {}, {}, {172, {}}).contains("(m, n), grid"));
    assert(cuda_graph_launcher(gemm, "g", false, {}, {}, {}, {{}, 64}).contains("(m, k), grid"));
}

void
output_order() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const InputMap transpose{{3, 37}, {1, 3}};
    const KernelProgram relu{KernelFamily::Pointwise, 1, {{Op::Relu, {0}}}};
    const auto fixed = triton_graph_launcher(
        relu,
        "p",
        TritonForm::Standard,
        nullptr,
        true,
        false,
        {},
        {},
        transpose
    );
    assert(fixed.contains("new_empty_strided((3,37,), (1,3,))"));
    assert(fixed.contains("tl.store(out + (offsets // 37) + (offsets % 37) * 3,"));
    assert(fixed.contains("mask = offsets < 111"));
    const auto cuda = cuda_graph_launcher(relu, "p", true, {}, {}, transpose);
    assert(cuda.contains("out[(idx / 37) + (idx % 37) * 3LL]"));
    assert(cuda.contains(".as_strided((3,37,), (1,3,))"));
    const auto dynamic = triton_graph_launcher(
        relu,
        "p",
        TritonForm::Standard,
        nullptr,
        false,
        true,
        {},
        {},
        {},
        true
    );
    assert(dynamic.contains("tl.store(out + offset_1,"));
    assert(dynamic.contains("LAYOUT[1]"));
    assert(dynamic.contains("_launch_p(values, block, warps, layout, out_strides)[0]"));
    assert(dynamic.contains("new_empty_strided(args[0].shape, out_strides)"));
}

void
fixed_input_maps() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const InputMap view{{2, 3, 1, 37}, {37, 74, 37, 1}};
    const InputMap sliced{{2, 3, 1, 37}, {0, 74, 0, 2}};
    const InputMap weight{{2, 3, 1, 37}, {0, 0, 0, 3}};
    const std::vector<InputMap> maps{view, sliced, weight};
    const KernelProgram add{KernelFamily::Pointwise, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    const KernelProgram rms{KernelFamily::RmsNorm, 3, add.program, 1e-4, false, true, {1}};
    const auto point = triton_graph_launcher(
        add,
        "p",
        TritonForm::Standard,
        nullptr,
        true,
        true,
        {},
        std::span(maps).first(2)
    );
    assert(!point.contains("LAYOUT") && !point.contains("_span"));
    assert(point.contains("args[0].new_empty((2,3,1,37,))"));
    assert(point.contains("(offsets // 111) * 37 + ((offsets // 37) % 3) * 74 + (offsets % 37)"));
    // Two coalesced axes separated by a singleton, repeated for each batch.
    assert(point.contains("x1 + (offsets % 111) * 2"));
    const auto norm =
        triton_graph_launcher(rms, "r", TritonForm::Standard, nullptr, true, false, {}, maps);
    assert(norm.contains("x2 + (offsets % 37) * 3"));
    assert(norm.contains("grid: tuple[int] = (6,)"));
    const auto cuda = cuda_graph_launcher(rms, "r", true, {}, maps);
    assert(cuda.contains("x2[((start + j) % 37) * 3LL]"));
    assert(cuda.contains("x1[(idx % 111) * 2LL]"));
    assert(!cuda.contains("_span"));

    const KernelProgram affine{KernelFamily::Gemm, 3, {}, {}, true, true};
    const std::vector<InputMap> factors{
        {{2, 3, 37}, {74, 148, 2}},
        {{17, 37}, {1, 17}},
        {{17}, {3}}
    };
    const auto dot = triton_graph_launcher(
        affine,
        "m",
        TritonForm::TiledGemm,
        nullptr,
        true,
        false,
        {},
        factors
    );
    assert(dot.contains("col[None, :] + inner[:, None].to(tl.int64) * 17"));
    assert(dot.contains("x2 + col * 3"));
    const auto linear = cuda_graph_launcher(affine, "m", true, {}, factors);
    assert(linear.contains("x0[(row / 3) * 74LL + (row % 3) * 148LL + (base + tx) * 2LL]"));
    assert(linear.contains("x1[col + b_row * 17LL]"));
    assert(linear.contains("x2[col * 3LL]"));
}

void
fixed_row_width() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram softmax{KernelFamily::Softmax, 1, {}};
    const KernelProgram norm{KernelFamily::RmsNorm, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    for (const bool direct : {true, false}) {
        const auto soft =
            triton_graph_launcher(softmax, "s", TritonForm::Standard, nullptr, direct, false, 37);
        assert(soft.contains("def _kernel_s(x0, out, BLOCK: tl.constexpr)"));
        assert(soft.contains("* 37 + col") && soft.contains("mask = col < 37"));
        assert(soft.contains("numel() // 37") && !soft.contains("width"));
        assert(soft.contains("_kernel_s[grid](*args, out, BLOCK=block"));
        const auto rms =
            triton_graph_launcher(norm, "r", TritonForm::DynamicNorm, nullptr, direct, false, 37);
        assert(rms.contains("axis=0) / 37") && !rms.contains("width"));
        assert(rms.contains("out, epsilon, span_1, n_1, BLOCK=block"));
        if (!direct) {
            assert(soft.contains("run(args[0], out, block)"));
            assert(rms.contains("run(args[0], args[1], out, epsilon, span_1, n_1, block)"));
        }
        const auto cuda_soft = cuda_graph_launcher(softmax, "s", direct, 37);
        assert(cuda_soft.contains("scalar* out) {"));
        assert(cuda_soft.contains("constexpr int width = 37;"));
        assert(cuda_soft.contains("__shared__ float row[width];"));
        assert(cuda_soft.contains("tuple(x.shape), (), x.numel() // 37"));
        assert(!cuda_soft.contains("shared_bytes=") && !cuda_soft.contains("x.shape[-1]"));
        const auto cuda_rms = cuda_graph_launcher(norm, "r", direct, 37);
        assert(cuda_rms.contains("scalar* out, int span_1, int n_1)"));
        assert(cuda_rms.contains("args[1].numel(),), x.numel() // 37"));
    }
}

void
graph_launchers() {
    using namespace proofline::kernels;
    using namespace proofline::kernels::emission;
    const KernelProgram add{KernelFamily::Pointwise, 2, {{Op::Add, {0, 1}}}, {}, false, false, {1}};
    const auto direct = triton_graph_launcher(add, "add", TritonForm::Standard, nullptr, true);
    assert(triton_graph_imports().contains("import triton.language as tl"));
    assert(!direct.contains("import triton"));
    assert(direct.contains("layout: tuple[_Layout, ...] | None = None"));
    assert(direct.contains("1 if layout is not None else _span(args[0], args[1])"));
    assert(direct.contains("_triton_runner") && !direct.contains("_lookup("));
    assert(direct.contains("return hit(args)"));
    const auto flat = triton_graph_launcher(add, "add", TritonForm::Standard, nullptr, true, false);
    assert(!flat.contains("LAYOUT") && !flat.contains("_Layout"));
    assert(flat.contains("span_1: int = _span(args[0], args[1])"));
    const auto bound = triton_graph_launcher(add, "add");
    assert(bound.contains("return out, warmed"));
    assert(bound.contains("_launch_add(values, block, warps, layout)[0]"));
    assert(!bound.contains("_prepare_") && !bound.contains(".prepare"));
    const KernelProgram norm{KernelFamily::RmsNorm, 2, add.program, {}, false, false, {1}};
    const auto live = triton_graph_launcher(norm, "norm", TritonForm::DynamicNorm);
    assert(live.contains("        epsilon: float = args[-1]"));
    assert(live.contains("run(args[0], args[1], out, width, epsilon, span_1, n_1, block)"));

    const auto base = cuda_graph_preamble();
    assert(base.contains("def _cuda_run(") && !base.contains("_Dispatch"));
    assert(!base.contains("_cuda_reduction"));
    assert(base + cuda_graph_reduction() == cuda_graph_preamble(true));
    const auto run = cuda_graph_launcher(add, "add", true);
    assert(run.contains("return _cuda_run(") && !run.contains("_CudaPrepared"));
    const auto bind = cuda_graph_launcher(add, "add");
    assert(bind.contains("return _cuda_prepare(") && !bind.contains("@_cuda_site"));
    assert(!cuda_graph_runtime().contains("_cuda_site"));
}
} // namespace

int
main() {
    graph_launchers();
    fixed_product();
    fixed_row_width();
    fixed_input_maps();
    output_order();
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
    assert(plain.contains("num_stages=1,"));
    assert(plain.contains("def _kernel_plain(x0, x1, x2, out, m, n, k: tl.constexpr,"));
    assert(plain.contains("tl.load(x2 + inner[:, None] * n + col[None, :]"));
    assert(plain.contains("n: int = args[2].shape[1]"));
    const auto direct = emit_tiled_gemm(matrix, "direct");
    assert(direct.contains("num_stages=3,"));
    assert(direct.contains("def _kernel_direct(x0, x1, out, m, n, k: tl.constexpr,"));
    assert(direct.contains("n: int = args[1].shape[1]"));
    const auto packed = emit_tiled_gemm(affine, "packed", &gate, true);
    assert(packed.contains("num_stages=1,"));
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
