#pragma once

#include "proofline/hardware.hpp"
#include "proofline/resources/memory_tier.hpp"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace proofline::resources {

// Physical facts only. Rates are per second, sizes in bytes, delays in seconds.
// The deployment customer owns tariffs and the number of rented machines.
struct Device {
    std::string name;
    std::string architecture;
    std::string vendor;
    // Provenance of the input record, not a claim that every channel was measured.
    std::string source;
    hardware::Channels channels;
    std::vector<std::pair<std::string, double>> overrides;
    double bandwidth{};
    double dispatch_seconds{};
    double graph_seconds{};
    double eager_seconds{};
    double cache_capacity{};
    double cache_bandwidth{};
    double vram_bytes{};
    std::optional<double> available_bytes;
    double host_bandwidth{};
    double interconnect_bandwidth{};
    bool unified_memory{};
    double sms{1};
    double cluster_size{1};
    double array_width{};
    double sm_sram_bytes{};
    double shared_bytes{};
    double register_file_bytes{};
    double tensor_memory_bytes{};
    double grid_sync_seconds{};
    double cluster_sync_seconds{};
    double unified_l1_smem_bytes{};
    double q_half_bytes{};
    std::vector<MemoryTier> memory_tiers{};
};

struct Format {
    double storage_bytes;
    bool sparse;
};

struct Rate {
    double dense;
    double sparse;
    double storage_bytes;
};

// A scoped policy is reusable across machines. Names are canonicalized at
// the language boundary (e.g. torch.float16 -> float16); aliases are explicit.
struct FormatPolicy {
    hardware::RatePlan plan;
    std::map<std::string, Format, std::less<>> formats;
    std::map<std::string, std::string, std::less<>> aliases;
};

// A placement-only query does not need to resolve the format or ISA catalogs.
[[nodiscard]] double available_bytes(
    double capacity_bytes,
    std::optional<double> wired_limit_bytes,
    double reserve_gib,
    double frac_cap
) noexcept;

class ResourceProfile {
public:
    ResourceProfile(Device device, const FormatPolicy& policy);

    [[nodiscard]] const Device&
    device() const noexcept {
        return device_;
    }

    [[nodiscard]] double
    bandwidth() const noexcept {
        return device_.bandwidth;
    }

    [[nodiscard]] double
    graph_seconds() const noexcept {
        return device_.graph_seconds;
    }

    [[nodiscard]] double
    eager_seconds() const noexcept {
        return device_.eager_seconds;
    }

    [[nodiscard]] double
    cache_capacity() const noexcept {
        return device_.cache_capacity;
    }

    [[nodiscard]] double
    cache_bandwidth() const noexcept {
        return device_.cache_bandwidth;
    }

    [[nodiscard]] double
    vram_bytes() const noexcept {
        return device_.vram_bytes;
    }

    [[nodiscard]] double
    usable_vram_bytes(double reserve_gib = 0, double frac_cap = 1) const noexcept;
    [[nodiscard]] double spill_bandwidth(double unified_spill_bps) const noexcept;
    [[nodiscard]] double peak_flops(std::string_view format, bool sparse = false) const;
    [[nodiscard]] double storage_bytes(std::string_view format) const;
    [[nodiscard]] double sfu_flops(double fallback_ratio) const;
    [[nodiscard]] bool supports(std::string_view feature) const;
    [[nodiscard]] double sm_onchip_bytes() const noexcept;
    [[nodiscard]] MemoryHierarchy memory_hierarchy(
        bool include_host_spill = true,
        double unified_spill_bps = 7e9,
        double usable_fraction = 1.0
    ) const;

    [[nodiscard]] const std::string&
    revision() const noexcept {
        return revision_;
    }

    [[nodiscard]] const std::map<std::string, Rate, std::less<>>&
    rates() const noexcept {
        return rates_;
    }

private:
    Device device_;
    Rate fallback_;
    std::map<std::string, Rate, std::less<>> rates_;
    std::string revision_;
};
} // namespace proofline::resources
