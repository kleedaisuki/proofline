#pragma once

#include <compare>
#include <cstdint>
#include <string>
#include <utility>

namespace proofline::ptx {

// Exact, unwrapped PTX offset. Only an explicit machine instruction truncates
// it. A compact signed byte string also crosses arbitrary-width host integer
// APIs without decimal conversion; ordinary values fit in inline storage.
class Integer {
public:
    Integer(std::int64_t value = 0);
    static Integer word(std::uint64_t value);
    static Integer from_bytes(std::string bytes);

    [[nodiscard]] const std::string&
    bytes() const noexcept {
        return bytes_;
    }

    [[nodiscard]] std::uint64_t low() const noexcept;
    [[nodiscard]] Integer shift_right(unsigned count) const;
    // Counts and barrier phases are nonnegative.
    [[nodiscard]] std::pair<Integer, Integer> divmod(const Integer& positive_divisor) const;

    Integer&
    operator+=(const Integer& rhs) {
        return *this = *this + rhs;
    }

    Integer&
    operator-=(const Integer& rhs) {
        return *this = *this - rhs;
    }

    [[nodiscard]] std::strong_ordering operator<=>(const Integer&) const noexcept;
    [[nodiscard]] bool operator==(const Integer&) const = default;
    [[nodiscard]] Integer operator+(const Integer&) const;
    [[nodiscard]] Integer operator-(const Integer&) const;
    [[nodiscard]] Integer operator*(const Integer&) const;
    [[nodiscard]] Integer operator&(const Integer&) const;

private:
    struct Raw {};

    explicit Integer(Raw, std::string bytes);
    [[nodiscard]] unsigned extension() const noexcept;
    [[nodiscard]] unsigned digit(std::size_t index) const noexcept;
    [[nodiscard]] Integer combine(const Integer&, bool subtract) const;
    std::string bytes_;
};
} // namespace proofline::ptx
