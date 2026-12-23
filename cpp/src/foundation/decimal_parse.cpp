#include "proofline/foundation/decimal_parse.hpp"

#include <charconv>

// Apple's deployment SDKs and upstream libc++ before LLVM 20 provide
// integer from_chars but lack the floating-point overload.
#if defined(__APPLE__) || (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000)
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <locale.h>
#include <memory>
#include <string>
#include <type_traits>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#endif

namespace proofline::decimal {

std::optional<double>
consume(std::string_view& text) {
    if (text.empty())
        return {};
#if defined(__APPLE__) || (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000)
    // strtod_l needs a terminated buffer and accepts a wider grammar than
    // general-format from_chars. Keep the same prefix for e.g. 1EB and 0x1.
    if (std::string_view("+ \t\r\n\f\v").contains(text.front()))
        return {};
    const std::size_t sign = text.front() == '-' ? 1 : 0;
    if (text.substr(sign).starts_with("0x") || text.substr(sign).starts_with("0X")) {
        text.remove_prefix(sign + 1);
        return sign ? -0. : 0.;
    }
    static const std::unique_ptr<std::remove_pointer_t<locale_t>, decltype(&freelocale)> classic(
        newlocale(LC_NUMERIC_MASK, "C", nullptr),
        &freelocale
    );
    if (!classic)
        return {};
    const std::string buffer(text);
    char* end{};
    const int previous = errno;
    errno = 0;
    const double value = strtod_l(buffer.c_str(), &end, classic.get());
    const int error = errno;
    errno = previous;
    // Some libcs report ERANGE for representable subnormals as well.
    if (end == buffer.data() || (error == ERANGE && (value == 0. || !std::isfinite(value))))
        return {};
    text.remove_prefix(end - buffer.data());
#else
    double value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{})
        return {};
    text.remove_prefix(end - text.data());
#endif
    return value;
}

} // namespace proofline::decimal
