#include <proofline/evidence/ptx_integer.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::ptx {

Integer::Integer(std::int64_t value) {
    // At least one byte, with exactly one significant sign bit.
    do {
        bytes_.push_back(static_cast<char>(value));
        value >>= 8;
    } while (value != (extension() ? -1 : 0));
}

Integer::Integer(Raw, std::string bytes)
    : bytes_(std::move(bytes)) {
    if (bytes_.empty())
        bytes_.push_back(0);
    while (bytes_.size() > 1) {
        const unsigned sign = digit(bytes_.size() - 2) >= 128 ? 255u : 0u;
        if (digit(bytes_.size() - 1) != sign)
            break;
        bytes_.pop_back();
    }
}

Integer
Integer::word(std::uint64_t value) {
    Integer result(static_cast<std::int64_t>(value));
    if (result.extension()) {
        // The signed constructor may have removed leading ff bytes (UINT64_MAX
        // becomes -1). Restore their width before adding the unsigned sign byte.
        result.bytes_.resize(sizeof(value), static_cast<char>(255));
        result.bytes_.push_back(0);
    }
    return result;
}

Integer
Integer::from_bytes(std::string bytes) {
    return Integer(Raw{}, std::move(bytes));
}

unsigned
Integer::extension() const noexcept {
    return static_cast<unsigned char>(bytes_.back()) >= 128 ? 255u : 0u;
}

unsigned
Integer::digit(std::size_t index) const noexcept {
    return index < bytes_.size() ? static_cast<unsigned char>(bytes_[index]) : extension();
}

std::uint64_t
Integer::low() const noexcept {
    std::uint64_t result = extension() ? ~std::uint64_t{0} : 0;
    for (std::size_t i = std::min<std::size_t>(bytes_.size(), 8); i > 0; --i)
        result = (result << 8) | digit(i - 1);
    return result;
}

Integer
Integer::shift_right(unsigned count) const {
    const std::size_t whole = count / 8;
    const unsigned shift = count % 8;
    if (whole >= bytes_.size())
        return extension() ? -1 : 0;
    std::string result(bytes_.size() - whole, 0);
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = static_cast<char>((digit(whole + i) | (digit(whole + i + 1) << 8)) >> shift);
    return from_bytes(std::move(result));
}

std::strong_ordering
Integer::operator<=>(const Integer& rhs) const noexcept {
    if (extension() != rhs.extension())
        return rhs.extension() <=> extension();
    if (bytes_.size() != rhs.bytes_.size())
        return extension() ? rhs.bytes_.size() <=> bytes_.size()
                           : bytes_.size() <=> rhs.bytes_.size();
    for (std::size_t i = bytes_.size(); i > 0; --i)
        if (digit(i - 1) != rhs.digit(i - 1))
            return digit(i - 1) <=> rhs.digit(i - 1);
    return std::strong_ordering::equal;
}

Integer
Integer::combine(const Integer& rhs, bool subtract) const {
    std::string bytes(std::max(bytes_.size(), rhs.bytes_.size()) + 1, 0);
    unsigned carry = subtract;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        carry += digit(i) + (rhs.digit(i) ^ (subtract ? 255u : 0u));
        bytes[i] = static_cast<char>(carry);
        carry >>= 8;
    }
    return from_bytes(std::move(bytes));
}

Integer
Integer::operator+(const Integer& rhs) const {
    return combine(rhs, false);
}

Integer
Integer::operator-(const Integer& rhs) const {
    return combine(rhs, true);
}

Integer
Integer::operator&(const Integer& rhs) const {
    std::string bytes(std::max(bytes_.size(), rhs.bytes_.size()), 0);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<char>(digit(i) & rhs.digit(i));
    return from_bytes(std::move(bytes));
}

Integer
Integer::operator*(const Integer& rhs) const {
    if (extension())
        return Integer{} - ((Integer{} - *this) * rhs);
    if (rhs.extension())
        return Integer{} - (*this * (Integer{} - rhs));
    std::string bytes(bytes_.size() + rhs.bytes_.size(), 0);
    for (std::size_t i = 0; i < bytes_.size(); ++i) {
        unsigned carry = 0;
        for (std::size_t j = 0; j < rhs.bytes_.size(); ++j) {
            carry += digit(i) * rhs.digit(j) + static_cast<unsigned char>(bytes[i + j]);
            bytes[i + j] = static_cast<char>(carry);
            carry >>= 8;
        }
        bytes[i + rhs.bytes_.size()] = static_cast<char>(carry);
    }
    return from_bytes(std::move(bytes));
}

std::pair<Integer, Integer>
Integer::divmod(const Integer& divisor) const {
    if (*this < 0 || divisor <= 0)
        throw std::invalid_argument("expected nonnegative count and positive divisor");
    if (*this < divisor)
        return {0, *this};
    if (bytes_.size() <= 8) {
        const std::uint64_t den = divisor.low();
        return {Integer::word(low() / den), Integer::word(low() % den)};
    }
    std::string quotient(bytes_.size(), 0);
    Integer remainder;
    for (std::size_t i = bytes_.size(); i-- > 0;) {
        unsigned byte = 0;
        for (unsigned j = 8; j-- > 0;) {
            remainder += remainder;
            if (digit(i) & (1u << j))
                remainder += 1;
            if (remainder >= divisor) {
                remainder -= divisor;
                byte |= 1u << j;
            }
        }
        quotient[i] = static_cast<char>(byte);
    }
    return {from_bytes(std::move(quotient)), std::move(remainder)};
}

} // namespace proofline::ptx
