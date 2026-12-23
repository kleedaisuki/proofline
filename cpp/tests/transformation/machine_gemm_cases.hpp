#pragma once

#include "../../src/transformation/machine_tiles.hpp"

#include <cassert>
#include <cmath>
#include <limits>

inline void
test_machine_gemm() {
    using namespace proofline::transformation::machine;

    // Keep only compute as the limiting resource, to isolate tile and
    // grid quantization. One short extra wave can change a chain decision.
    Target target;
    target.peak_flops = 1e12;
    target.bandwidth = 1e30;
    target.shared_bytes = 100 * 1024;
    target.sms = 32;
    const Cost aligned = gemm(target, 512, 512, 512);
    const Cost ragged = gemm(target, 513, 513, 513);
    assert(ragged.work == 2. * 513 * 513 * 513);
    assert(ragged.us / aligned.us > ragged.work / aligned.work);
    const Cost one = gemm(target, 16, 4096, 16);
    const Cost wave = gemm(target, 16, 4096, 16, 32);
    const Cost tail = gemm(target, 16, 4096, 16, 33);
    assert(wave.us == one.us && tail.us > wave.us);
    assert(one.occupancy < wave.occupancy && tail.occupancy < wave.occupancy);

    // The emitted block shape and arithmetic path are fixed by codegen.
    // Its scalar throughput can be lower than the matrix engine's.
    target.scalar_flops = target.peak_flops / 4.;
    const Cost matrix = tiled_gemm(target, 512, 512, 512, 16, 2, 3, false);
    const Cost scalar = tiled_gemm(target, 512, 512, 512, 16, 2, 3, true);
    assert(matrix.work == scalar.work && scalar.us == matrix.us * 4.);
    assert(scalar.scratch == 2 * 16 * 16 * 3 * target.element_bytes);
    assert(scalar.peak_bytes == 0. && scalar.launches == 1);
    target.scalar_flops = 0.;

    // On a memory-limited target, reuse reduces off-chip traffic and
    // shrinking the allowed staging area increases L2 requests.
    target.peak_flops = 1e17;
    target.bandwidth = 1e12;
    target.cache_bandwidth = 5e12;
    target.launch_us = 1.;
    const Cost cold = gemm(target, 1024, 1024, 1024);
    target.cache_bytes = 1e9;
    const Cost cached = gemm(target, 1024, 1024, 1024);
    assert(cached.bytes == 3. * 1024 * 1024 * 4);
    assert(cold.bytes > cached.bytes && cold.us > cached.us);
    target.shared_bytes = 12000;
    const Cost tight = gemm(target, 1024, 1024, 1024);
    assert(tight.scratch <= target.shared_bytes && tight.us > cached.us);
    assert(tight.work == cached.work && tight.bytes == cached.bytes);
    target.shared_bytes = 64;
    const Cost unstaged = gemm(target, 1024, 1024, 1024);
    assert(unstaged.scratch == 0 && unstaged.us > tight.us);
    assert(unstaged.work == cached.work && unstaged.bytes == cached.bytes);
    const Cost vector = gemm(target, 1, 1024, 1024);
    assert(vector.scratch == 0 && vector.launches == 1);
    assert(vector.bytes == 4. * (1024 + 1024 * 1024 + 1024));

    assert(!gemm(target, 0, 4, 12).launches);
    assert(!gemm(target, 2, 4, 12, 0).launches);
    const Cost zero = gemm(target, 2, 0, 12);
    assert(zero.work == 0. && zero.bytes == 2 * 12 * 4 && zero.us >= target.launch_us);
    const Cost unknown = gemm(Target{}, 2, 4, 12);
    assert(unknown.work == 192 && unknown.us == 0. && unknown.peak_bytes == 0.);
    target.shared_bytes = 100 * 1024;
    assert(std::isfinite(gemm(target, std::numeric_limits<std::size_t>::max(), 48, 96).us));
    target.shared_bytes = 16 * 1024 * 1024;
    target.atom = {"mxu", 256, 256, 256};
    assert(gemm(target, 256, 256, 256).scratch == 2 * 256 * 256 * 4);

    // Two-shot reduction can make a wider output faster, even with more
    // work. Partial sums count as workspace whether L2 holds them or not.
    Target gpu;
    gpu.peak_flops = 17.5e12;
    gpu.bandwidth = 448e9;
    gpu.sms = 46;
    gpu.dram_seconds = 300e-9;
    gpu.launch_us = 1.;
    gpu.cache_bytes = 4 * 1024 * 1024;
    gpu.shared_bytes = 100 * 1024;
    const Cost tiny = gemm(gpu, 16, 4096, 16);
    const Cost split = gemm(gpu, 16, 4096, 32);
    const Cost fixed = tiled_gemm(gpu, 16, 4096, 32, 16, 2, 3, true);
    assert(tiny.launches == 1 && tiny.peak_bytes == 0.);
    assert(split.launches == 2 && split.work > tiny.work && split.us < tiny.us);
    assert(split.peak_bytes == 16 * 32 * 8 * sizeof(float));
    assert(fixed.launches == 1 && fixed.work == split.work && fixed.us > split.us);
    assert(fixed.peak_bytes == 0.);
    gpu.cache_bytes = 16 * 1024;
    const Cost cold_split = gemm(gpu, 16, 4096, 32);
    assert(cold_split.peak_bytes == split.peak_bytes);
    assert(cold_split.bytes == split.bytes + 2. * *split.peak_bytes);
}
