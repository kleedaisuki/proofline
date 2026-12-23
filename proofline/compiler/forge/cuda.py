"""Cuda for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.forge.launches import _emit_pdl_cuda_snippet, _supports_pdl
from proofline.hardware.arch_specs import ArchCapability


def _render_cuda_cute_scaffold(
    family: str,
    cap: ArchCapability,
    bs: Mapping[str, Any],
    *,
    dtype: str,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    swizzle = str(bs.get("smem_swizzle", "CuTe Swizzle<3,3,3>"))
    regs = int(ov.get("max_regs_per_thread") or bs.get("est_regs_per_thread", 128))
    bm = int(ov.get("BLOCK_M") or bs.get("BLOCK_M", bs.get("Br", 128)))
    bn = int(ov.get("BLOCK_N") or bs.get("BLOCK_N", bs.get("Bc", 128)))
    bk = int(ov.get("BLOCK_K") or bs.get("BLOCK_K", 64))
    stages = int(ov.get("num_stages") or bs.get("num_stages", 3))
    fp32_accum = bool(ov.get("fp32_accum", True))
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    acc_type = "float" if fp32_accum else "__half"
    sfu_tag = " | fast_math_sfu=True" if fast_math_sfu else ""
    sfu_cuda_line = (
        "  // Fast-math SFU enabled: ex2.approx.ftz.f32 / rsqrt.approx.ftz.f32 (~2 ULP)\n"
        if fast_math_sfu
        else ""
    )
    arch: str = cap.arch
    a_low: str = arch.lower()
    pdl_line = "  cudaTriggerProgrammaticLaunchCompletion();\n" if _supports_pdl(a_low) else ""

    if cap.has_tcgen05:
        # Datacenter Blackwell (B200/GB200/B300): tcgen05.mma + 256 KB/SM TMEM + setmaxnreg + 2-CTA Cluster TMA multicast
        is_fp4 = dtype.lower() in ("nvfp4", "mxfp4", "fp4", "int4")
        mma_isa = "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale" if is_fp4 else "tcgen05.mma.cta_group::2.kind::f16"
        return (
            f"// Proofline Forge Blackwell CuTe/CUTLASS-4 Warp-Specialized Kernel | family={family} | arch={arch} | dtype={dtype}{sfu_tag}\n"
            f"// Solved tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, swizzle={swizzle}, max_regs={regs}, accum={acc_type}\n"
            "#include <cuda_runtime.h>\n"
            "#include <cuda_bf16.h>\n"
            "#include <cuda/barrier>\n"
            "#include <cute/tensor.hpp>\n\n"
            "using namespace cute;\n\n"
            f"template <int BM={bm}, int BN={bn}, int BK={bk}, int STAGES={stages}>\n"
            "__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)\n"
            f"void proofline_{family}_kernel(\n"
            "    CUtensorMap tma_a, CUtensorMap tma_b, __nv_bfloat16* __restrict__ C,\n"
            "    int M, int N, int K, int num_tiles) {\n"
            "  extern __shared__ __align__(128) char smem_buf[];\n"
            "  // Swizzled TMA ring-buffer layouts (128B GMMA/UTMMA swizzle => 1-way bank-conflict free)\n"
            "  auto sA_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  auto sB_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  __shared__ uint64_t full_mbar[STAGES], empty_mbar[STAGES], tmem_mbar[2];\n"
            "  const int warp_idx = threadIdx.x >> 5;\n"
            "  if (warp_idx == 0) {\n"
            "    // Producer Warp: Blackwell 2-CTA Cluster Multicast TMA loads (cp.async.bulk.tensor.2d.shared::cluster)\n"
            "    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\" ::: \"memory\");\n"
            "    for (int tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {\n"
            "      for (int kt = 0; kt < (K + BK - 1) / BK; ++kt) {\n"
            "        int stage = kt % STAGES;\n"
            "        // Issue TMA multicast load into sA_layout(_, _, stage) & sB_layout(_, _, stage)\n"
            "      }\n"
            "    }\n"
            "  } else if (warp_idx == 1) {\n"
            f"    // MMA Issue Warp: Blackwell asynchronous Tensor Memory ({mma_isa})\n"
            "    // Double-buffered TMEM accumulator (256 KB/SM) overlaps epilogue drain with next K-loop\n"
            "    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\" ::: \"memory\");\n"
            "  } else {\n"
            "    // Epilogue Warpgroup: tcgen05.ld TMEM -> registers -> fused epilogue -> TMA store\n"
            f"    asm volatile(\"setmaxnreg.inc.sync.aligned.u32 {min(240, max(128, regs))};\" ::: \"memory\");\n"
            "  }\n"
            f"{sfu_cuda_line}"
            f"{pdl_line}"
            "}\n\n"
            + _emit_pdl_cuda_snippet()
        )

    if cap.has_tma and not cap.has_wgmma:
        # GeForce/Workstation Blackwell (RTX 5090/5080/PRO 6000):
        # TMA async bulk loads + Swizzle<3,4,3> + warp-level mma.sync.aligned (block-scaled FP4/FP8 or BF16/FP16) + PDL
        dt_low = dtype.lower().replace("torch.", "").strip()
        if dt_low in ("nvfp4", "mxfp4", "fp4", "e2m1"):
            mma_isa = f"mma.sync.aligned.block_scale.m16n8k64.{acc_type}"
        elif dt_low in ("fp8", "fp8_e4m3", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2", "e4m3", "e5m2", "mxfp8"):
            mma_isa = f"mma.sync.aligned.block_scale.m16n8k64.{acc_type} (or mma.sync.aligned.m16n8k32.{acc_type} for unscaled FP8)"
        else:
            mma_isa = f"mma.sync.aligned.m16n8k16.{acc_type}"
        n_threads = max(128, min(512, int(ov.get("num_warps") or bs.get("num_warps", 4)) * 32))
        return (
            f"// Proofline Forge GeForce/Workstation Blackwell (sm120) CuTe TMA + mma.sync Kernel | family={family} | arch={arch} | dtype={dtype}{sfu_tag}\n"
            f"// Solved tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, swizzle={swizzle}, max_regs={regs}, accum={acc_type}\n"
            "// Arch profile: 100 KiB SMEM/SM (99 KiB/CTA opt-in), 48 warps/SM, 24 CTAs/SM, register-file accumulator\n"
            "#include <cuda_runtime.h>\n"
            "#include <cuda_bf16.h>\n"
            "#include <cuda/barrier>\n"
            "#include <cute/tensor.hpp>\n\n"
            "using namespace cute;\n\n"
            f"template <int BM={bm}, int BN={bn}, int BK={bk}, int STAGES={stages}>\n"
            f"__global__ __launch_bounds__({n_threads}, 1)\n"
            f"void proofline_{family}_kernel(\n"
            "    CUtensorMap tma_a, CUtensorMap tma_b, __nv_bfloat16* __restrict__ C,\n"
            "    int M, int N, int K, int num_tiles) {\n"
            "  extern __shared__ __align__(128) char smem_buf[];\n"
            "  // Swizzled TMA ring-buffer layouts (128B swizzle => bank-conflict free within 99 KiB/CTA SMEM cap)\n"
            "  auto sA_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  auto sB_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  __shared__ uint64_t full_mbar[STAGES], empty_mbar[STAGES];\n"
            "  // TMA async bulk tensor loads (cp.async.bulk.tensor.2d.shared::cta) with mbarrier phase flip across STAGES\n"
            "  for (int tile_id = blockIdx.x; tile_id < num_tiles; tile_id += gridDim.x) {\n"
            "    for (int kt = 0; kt < (K + BK - 1) / BK; ++kt) {\n"
            "      int stage = kt % STAGES;\n"
            "      // Issue TMA async bulk load into sA_layout(_, _, stage) & sB_layout(_, _, stage)\n"
            f"      // Warp-level synchronous MMA: {mma_isa} accumulating directly into {acc_type} registers\n"
            "    }\n"
            "  }\n"
            f"{sfu_cuda_line}"
            f"{pdl_line}"
            "}\n\n"
            + _emit_pdl_cuda_snippet()
        )

    if cap.has_wgmma:
        # Hopper architecture: Producer/Consumer Warp-Specialized TMA + wgmma.mma_async + setmaxnreg ping-pong
        return (
            f"// Proofline Forge Hopper CuTe/CUTLASS-3 Warp-Specialized Kernel | family={family} | arch={arch} | dtype={dtype}{sfu_tag}\n"
            f"// Solved tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, swizzle={swizzle}, max_regs={regs}, accum={acc_type}\n"
            "#include <cuda_runtime.h>\n"
            "#include <cuda_bf16.h>\n"
            "#include <cuda/barrier>\n"
            "#include <cute/tensor.hpp>\n\n"
            "using namespace cute;\n\n"
            f"template <int BM={bm}, int BN={bn}, int BK={bk}, int STAGES={stages}>\n"
            "__global__ __launch_bounds__(384, 1)\n"
            f"void proofline_{family}_kernel(\n"
            "    CUtensorMap tma_a, CUtensorMap tma_b, __nv_bfloat16* __restrict__ C,\n"
            "    int M, int N, int K, int num_tiles) {\n"
            "  extern __shared__ __align__(128) char smem_buf[];\n"
            "  auto sA_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  auto sB_layout = composition(Swizzle<3, 4, 3>{}, make_layout(make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));\n"
            "  __shared__ uint64_t full_mbar[STAGES], empty_mbar[STAGES];\n"
            "  const int wg_idx = threadIdx.x >> 7;  // 0 = TMA producer WG, 1..2 = Ping-Pong WGMMA consumer WGs\n"
            "  if (wg_idx == 0) {\n"
            "    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\" ::: \"memory\");\n"
            "    // Producer Warpgroup: TMA async bulk tensor copy with mbarrier phase flip across STAGES ring buffer\n"
            "  } else {\n"
            f"    asm volatile(\"setmaxnreg.inc.sync.aligned.u32 {min(232, max(128, regs))};\" ::: \"memory\");\n"
            f"    // Consumer Warpgroup: wgmma.mma_async.sync.aligned.m64n{min(256, bn)}k16.{acc_type} + ping-pong epilogue\n"
            "  }\n"
            f"{sfu_cuda_line}"
            f"{pdl_line}"
            "}\n\n"
            + _emit_pdl_cuda_snippet()
        )

    # Ampere / Ada / Generic CUDA: cp.async multi-stage ring buffer + CuTe Swizzle + mma.sync
    return (
        f"// Proofline Forge CUDA/CuTe Pipelined Kernel | family={family} | arch={arch} | dtype={dtype}{sfu_tag}\n"
        f"// Solved tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, swizzle={swizzle}, max_regs={regs}, accum={acc_type}\n"
        "#include <cuda_runtime.h>\n"
        "#include <cuda_bf16.h>\n"
        "#include <cute/tensor.hpp>\n\n"
        "using namespace cute;\n\n"
        f"template <int BM={bm}, int BN={bn}, int BK={bk}, int STAGES={stages}>\n"
        f"__global__ __launch_bounds__({int(ov.get('num_warps') or bs.get('num_warps', 4)) * 32}, 2)\n"
        f"void proofline_{family}_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ C, int M, int N, int K) {{\n"
        "  extern __shared__ __align__(128) __nv_bfloat16 smem[];\n"
        "  auto sA_layout = composition(Swizzle<3, 3, 3>{}, make_layout(make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));\n"
        "  auto sB_layout = composition(Swizzle<3, 3, 3>{}, make_layout(make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));\n"
        "  // Async cp.async.cg.shared.global (16B vectorized) into STAGES ring buffer\n"
        f"  // Warp-level mma.sync.aligned.m16n8k16 accumulating into {acc_type} registers\n"
        f"{sfu_cuda_line}"
        f"{pdl_line}"
        "}\n\n"
        + (_emit_pdl_cuda_snippet() if _supports_pdl(a_low) else "// Capture kernel chain in cudaGraph_t / cudaGraphExec_t to eliminate host launch latency.\n")
    )
