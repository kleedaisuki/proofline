#include "proofline/resources/profile.hpp"
#include <cassert>
#include <utility>

int
main() {
    using namespace proofline::resources;
    constexpr double gib = 1073741824.;
    Device device{
        .name = "lab",
        .architecture = "chip",
        .vendor = "lab",
        .source = "calibrated",
        .channels = {{"F", 100}, {"sparse_24_multiplier", 2}, {"supports_fp8", 0}},
        .overrides = {{"float32", 51}, {"experimental", 137}},
        .bandwidth = 8e9,
        .vram_bytes = 16 * gib,
        .available_bytes = 11 * gib,
        .host_bandwidth = 10e9,
        .unified_memory = true,
    };
    FormatPolicy policy;
    policy.plan.options["fp32"] = {{"F", .5, "", "", false}};
    policy.plan.options["fp8"] = {{"F", 2, "supports_fp8", "", false}};
    policy.formats = {{"fp8", {1, true}}, {"fp32", {4, false}}};
    policy.aliases = {{"float32", "fp32"}};

    const ResourceProfile profile(device, policy);
    assert(profile.peak_flops("float32", true) == 51);
    assert(profile.peak_flops("fp32") == 51);
    assert(profile.storage_bytes("float32") == 4);
    assert(profile.peak_flops("experimental", true) == 274);
    assert(profile.peak_flops("fp8") == 100 && profile.peak_flops("fp8", true) == 200);
    assert(profile.usable_vram_bytes(2, .8) == 9 * gib);
    assert(profile.usable_vram_bytes(1, .5) == 7 * gib);
    assert(profile.usable_vram_bytes(17) == 0.);
    assert(profile.sfu_flops(.125) == 51 * .125);
    assert(profile.spill_bandwidth(7e9) == 7e9);
    device.name = "rental";
    device.source = "spec";
    assert(ResourceProfile(device, policy).revision() == profile.revision());
    device.channels["supports_fp8"] = 1;
    const ResourceProfile newer(device, policy);
    assert(newer.revision() != profile.revision());
    assert(newer.peak_flops("fp8") == 200 && profile.peak_flops("fp8") == 100);
}
