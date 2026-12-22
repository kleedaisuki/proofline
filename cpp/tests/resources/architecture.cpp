#include "proofline/resources/architecture.hpp"
#include "proofline/resources/catalog.hpp"

#include <cassert>
#include <string_view>

int
main() {
    using namespace proofline::resources;

    for (const std::string_view key : builtin_targets()) {
        const auto& device = builtin_target(key);
        const auto arch = builtin_architecture(device);
        const auto limits = arch.limits(device);
        assert(limits.warp_size > 0 && limits.smem_per_cta <= limits.smem_per_sm);
        assert(
            arch.est_dram_latency_ns > 0 && arch.smem_banks > 0 && arch.smem_bank_width_bytes > 0
        );
    }
    const auto& h100 = builtin_target("h100");
    const auto hopper = builtin_architecture(h100);
    assert(hopper.has_wgmma && hopper.has_tma && hopper.has_cp_async);
    assert(!hopper.has_tcgen05 && !hopper.has_tmem);
    assert(hopper.isa.lookup("w4a16", "w4a16").eligibility == Eligibility::Dequantize);
    assert(hopper.isa.lookup("bf16", "bf16").atom.m == 64);
    assert(hopper.limits(h100).register_words == 65536);

    auto custom = h100.device();
    custom.architecture = "SM90A";
    custom.shared_bytes = 32 * 1024;
    custom.cluster_size = 1;
    const auto carved = builtin_architecture(ResourceProfile(custom, builtin_formats()));
    assert(carved.arch == "sm90" && carved.has_tma && !carved.has_cluster_dsm);
    assert(carved.limits(256).smem_per_cta == 32 * 1024);

    const auto tpu = builtin_architecture(builtin_target("tpu_v6e"));
    assert(tpu.vendor == "google" && tpu.isa.lookup("bf16", "bf16").atom.m == 256);
    const auto blackwell = builtin_architecture(builtin_target("b200"));
    assert(blackwell.has_tcgen05 && blackwell.has_tmem);
}
