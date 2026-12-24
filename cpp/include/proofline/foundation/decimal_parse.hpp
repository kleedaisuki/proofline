#pragma once

#include <optional>
#include <string_view>

namespace proofline::decimal {

// Consume one general-format binary64 value using a decimal point in every
// locale. Leave a unit suffix in text, or leave text unchanged on failure.
[[nodiscard]] std::optional<double> consume(std::string_view& text);

// Literal operands and bindings must occupy the entire input.
[[nodiscard]] inline std::optional<double>
parse(std::string_view text) {
    const std::optional<double> number = consume(text);
    return text.empty() ? number : std::nullopt;
}

} // namespace proofline::decimal
