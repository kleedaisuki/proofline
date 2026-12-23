#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace proofline::kernels::schedule_tags {
inline constexpr std::array<std::string_view, 4> kinds{
    "data_parallel",
    "split_k_two_stage",
    "stream_k_persistent",
    "warp_specialized_persistent"
};
inline constexpr std::array<std::string_view, 4>
    metrics{"latency", "workspace", "occupancy", "wave"};

template <typename Enum, std::size_t N>
Enum
lookup(const std::array<std::string_view, N>& names, std::string_view name) {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) {
        throw std::invalid_argument("unknown schedule tag: " + std::string(name));
    }
    return static_cast<Enum>(it - names.begin());
}

} // namespace proofline::kernels::schedule_tags
