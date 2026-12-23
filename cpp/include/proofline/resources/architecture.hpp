#pragma once

#include "proofline/resources/capability.hpp"
#include "proofline/resources/profile.hpp"

namespace proofline::resources {

// Per-ISA addressing and issue properties complement EffectiveArchitecture's
// per-device carveout. ISA features do not imply runtime toolchain support.
struct ArchitectureFeatures {
    double est_dram_latency_ns{}, est_l2_latency_ns{}, fp16_accum_peak_mult{};
    occupancy::Count smem_banks{}, smem_bank_width_bytes{}, sector_bytes{}, cacheline_bytes{};
    occupancy::Count max_vec_load_bytes{}, max_extended_vec_load_bytes{};
    bool has_cp_async{}, has_async_copy{}, has_tma{}, has_wgmma{}, has_tcgen05{};
    bool has_setmaxnreg{}, has_cluster_dsm_isa{}, has_l2_persisting_policy{}, approximate_exp{};
    std::optional<std::string> requires_arch_suffix;
};

struct BuiltinArchitecture : EffectiveArchitecture, ArchitectureFeatures {
    [[nodiscard]] occupancy::Limits
    limits(const ResourceProfile& profile) const {
        return EffectiveArchitecture::limits(profile.device().register_file_bytes / 1024.);
    }

    using EffectiveArchitecture::limits;
};

[[nodiscard]] BuiltinArchitecture builtin_architecture(const ResourceProfile& profile);
} // namespace proofline::resources
