#pragma once

#include <proofline/resources/profile.hpp>
#include <utility>

namespace proofline::infrastructure {

// The shipped catalog and the host's resolved record use the same schema.
// Convert binary capacities and decimal rates at this boundary, once per device.
template <class Number, class Optional, class Text>
[[nodiscard]] resources::Device
read_device(
    const std::string& source,
    hardware::Channels channels,
    decltype(resources::Device::overrides) overrides,
    Number number,
    Optional optional,
    Text text
) {
    constexpr double gib = 1073741824.;
    const auto available = optional("usable_vram_gb");
    return {
        .name = text("name"),
        .architecture = text("arch"),
        .vendor = text("vendor"),
        .source = source,
        .channels = std::move(channels),
        .overrides = std::move(overrides),
        .bandwidth = number("BW"),
        .dispatch_seconds = number("t"),
        .graph_seconds = number("tau_graph"),
        .eager_seconds = optional("tau_eager").value_or(number("t")),
        .cache_capacity = number("sram_bytes"),
        .cache_bandwidth = optional("l2_bw_gbs").value_or(0.) * 1e9,
        .vram_bytes = number("vram_gb") * gib,
        .available_bytes = available ? std::optional<double>(*available * gib) : std::nullopt,
        .host_bandwidth = number("host_bw_gbs") * 1e9,
        .interconnect_bandwidth = number("interconnect_bw_gbs") * 1e9,
        .unified_memory = number("unified_memory") != 0.,
        .sms = number("sm_count"),
        .cluster_size = number("cluster_max_sms"),
        .array_width = number("mxu_dim"),
        .sm_sram_bytes = number("sm_sram_bytes"),
        .shared_bytes = number("smem_per_sm_kb") * 1024.,
        .register_file_bytes = number("regfile_per_sm_kb") * 1024.,
        .tensor_memory_bytes = number("tmem_per_sm_kb") * 1024.,
        .grid_sync_seconds = number("tau_grid_sync_us") / 1e6,
        .cluster_sync_seconds = number("tau_cluster_sync_us") / 1e6
    };
}
} // namespace proofline::infrastructure
