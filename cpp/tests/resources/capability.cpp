#include "proofline/resources/capability.hpp"
#include <cassert>
#include <stdexcept>
using namespace proofline::resources;

int
main() {
    const DeviceArchitecture device{"lab", "nvidia", false, 96.0, true, 0};
    const ArchitectureTemplate spec{
        "lab",
        "nvidia",
        {32, 64, 32, 1024, 255, 65536, 0, 4, 256, 128, 1024, 140 * 1024, 160 * 1024, true},
        256.0,
        true,
        true,
        0,
        0.0625,
        {{{"fp16", {"mma.fp16", 16, 8, 16}}, {"fp64", {"fma.rn.f64", 1, 1, 1}}},
         {{"half", "fp16"}},
         {{"w4a16", {"bf16", "fp16"}}}}
    };
    const EffectiveArchitecture cap = match_architecture(device, true).resolve(device, spec);
    assert(!cap.has_cluster_dsm && cap.has_tmem);
    assert(cap.carveout.smem_per_cta == 96 * 1024);
    assert(cap.isa.lookup("half", "other").atom.k == 16);
    assert(cap.isa.lookup("w4a16", "w4a16").eligibility == Eligibility::Dequantize);
    assert(cap.isa.lookup("fp64", "fp64").eligibility == Eligibility::Scalar);
    assert(cap.isa.lookup("int4", "int4").eligibility == Eligibility::Unsupported);
    const proofline::occupancy::Limits limits = cap.limits(256);
    assert(limits.register_words == 65536);
    assert(proofline::occupancy::evaluate(limits, {16, 32, 48 * 1024}).resident_ctas == 1);
    try {
        (void)cap.limits(257);
        assert(false);
    } catch (const std::invalid_argument&) {}
    const DeviceArchitecture matrix{"tpu_special", "unknown", false, std::nullopt, false, 192};
    const ArchitectureMatch fallback = match_architecture(matrix, false);
    assert(fallback.key == "tpu");
    ArchitectureTemplate tpu = spec;
    tpu.vendor = "google";
    tpu.mxu_min_dim = 128;
    tpu.isa.atoms["bf16"] = {"mxu{mxu}x{mxu}", 1, 1, 1};
    const EffectiveArchitecture effective = fallback.resolve(matrix, tpu);
    assert(effective.arch == matrix.arch && effective.vendor == "google");
    assert(effective.isa.atoms.at("bf16").family == "mxu192x192");
    assert(effective.isa.atoms.at("bf16").m == 192);
    assert(tpu.isa.atoms.at("bf16").m == 1);
}
