#pragma once

#include <proofline/resources/profile.hpp>

namespace proofline::resources {
// A read-only installation snapshot for native clients. Host-supplied profiles
// can be used directly instead, including Python's request-scoped overrides.
[[nodiscard]] const FormatPolicy& builtin_formats();
[[nodiscard]] std::vector<std::string_view> builtin_targets();
[[nodiscard]] std::string_view builtin_target_key(std::string_view name);
[[nodiscard]] const ResourceProfile& builtin_target(std::string_view name);
} // namespace proofline::resources
