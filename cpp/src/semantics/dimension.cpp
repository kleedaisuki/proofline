#include "proofline/semantics/dimension.hpp"
#include "proofline/formula.hpp"
#include "proofline/foundation/decimal_parse.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace proofline::semantics {
namespace {
using expression::Formula;

struct Opaque {};

// This grammar is shared by constructor folding and the analysis projection.
// The latter uses binary64 work estimates; the former also checks intermediate
// integer values so cancellation cannot turn a rounded size into a known axis.
class Parser {
public:
    explicit Parser(std::string_view text, bool exact = false)
        : rest_(text),
          exact_(exact) {}

    Formula
    parse() {
        Formula result = sum();
        for (const std::string_view op : {"==", "!=", ">=", "<=", ">", "<"}) {
            if (take(op)) {
                result = Formula::apply(std::string(op), {result, sum()});
                break;
            }
        }
        space();
        if (!rest_.empty())
            throw Opaque{};
        return result;
    }

private:
    std::string_view rest_;
    bool exact_;
    unsigned depth_{};

    void
    space() {
        while (!rest_.empty() && std::string_view(" \t\r\n").find(rest_.front()) != rest_.npos)
            rest_.remove_prefix(1);
    }

    bool
    take(std::string_view token) {
        space();
        if (!rest_.starts_with(token))
            return false;
        rest_.remove_prefix(token.size());
        return true;
    }

    void
    require(std::string_view token) {
        if (!take(token))
            throw Opaque{};
    }

    Formula
    reduce(const Formula& value) const {
        if (!exact_)
            return value;
        const double n = value.compile().evaluate({});
        if (std::abs(n) >= 0x1p53 || std::trunc(n) != n)
            throw Opaque{};
        return n;
    }

    Formula
    sum() {
        Formula x = product();
        while (true) {
            if (take("+"))
                x = reduce(x + product());
            else if (take("-"))
                x = reduce(x - product());
            else
                return x;
        }
    }

    Formula
    product() {
        Formula x = atom();
        while (true) {
            if (take("*"))
                x = reduce(x * atom());
            else if (take("//"))
                x = reduce(expression::floor_divide(x, atom()));
            else if (take("%"))
                x = reduce(x % atom());
            else
                return x;
        }
    }

    static bool
    initial(unsigned char c) {
        return c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 128;
    }

    Formula
    atom() {
        bool negative = false;
        while (true) {
            if (take("-"))
                negative = !negative;
            else if (!take("+"))
                break;
        }
        if (++depth_ > 256)
            throw Opaque{};
        Formula result = primary();
        // Python binds power tighter than unary minus on its left and
        // accepts a signed factor on its right: -a**b**c = -(a**(b**c)).
        if (take("**")) {
            const Formula exponent = atom();
            if (!exact_) {
                result = Formula::call("pow", {result, exponent});
            } else {
                const double n = exponent.compile().evaluate({});
                if (n < 0.)
                    throw Opaque{}; // Negative powers promote to floating point.
                Formula base = result;
                result = 1.;
                for (auto k = static_cast<std::uint64_t>(n); k; k >>= 1) {
                    if (k & 1)
                        result = reduce(result * base);
                    if (k > 1)
                        base = reduce(base * base);
                }
            }
        }
        --depth_;
        return negative ? -result : result;
    }

    Formula
    primary() {
        if (take("(")) {
            Formula x = sum();
            require(")");
            return x;
        }
        if (rest_.empty())
            throw Opaque{};
        if (!initial(rest_.front())) {
            const char* begin = rest_.data();
            const char* end = begin;
            while (end != begin + rest_.size() && *end >= '0' && *end <= '9')
                ++end;
            const auto number = decimal::parse(std::string_view(begin, end));
            if (!number || (exact_ && *number >= 0x1p53))
                throw Opaque{};
            rest_.remove_prefix(end - begin);
            return *number;
        }
        const auto start = rest_;
        while (true) {
            if (rest_.empty() || !initial(rest_.front()))
                throw Opaque{};
            while (!rest_.empty()
                   && (initial(rest_.front()) || (rest_.front() >= '0' && rest_.front() <= '9')))
                rest_.remove_prefix(1);
            if (!rest_.starts_with("."))
                break;
            rest_.remove_prefix(1);
        }
        const std::string name(start.substr(0, start.size() - rest_.size()));
        if (!take("(")) {
            if (exact_)
                throw Opaque{};
            return expression::input(name);
        }
        const auto length = rest_.size();
        const Formula a = sum();
        const auto left = length - rest_.size();
        require(",");
        const auto right = rest_.size();
        const Formula b = sum();
        const bool shorter = left <= right - rest_.size();
        require(")");
        // Predicates belong at the root of a constraint and never serve as
        // dimensions. Keep nested predicates outside the tape vocabulary.
        if (name == "broadcastable" && depth_ == 1)
            return (a == b) || (a == 1) || (b == 1);
        if (name == "broadcast") {
            // Zero and one broadcast to zero. Test the smaller subtree so
            // left-folded broadcasts don't double the tape at every level.
            return reduce(
                shorter ? expression::choose(a == 1, b, a) : expression::choose(b == 1, a, b)
            );
        }
        if (name == "ceildiv" || name == "min" || name == "max")
            return reduce(Formula::call(name, {a, b}));
        throw Opaque{};
    }
};
} // namespace

std::optional<expression::Expression>
dimension_expression(std::string_view source) {
    try {
        return Parser(source).parse().compile(std::string(source));
    } catch (Opaque&) {
        return {};
    }
}

std::string
simplify_dimension(std::string_view source) {
    if (source.find_first_of("+-*/%()") == source.npos)
        return std::string(source);
    // A linked return shape can turn broadcast(a,b) into broadcast(64,64).
    // Keep the fast path for open arithmetic while allowing closed functions.
    if (source.find_first_not_of("0123456789+-*/%() \t\r\n") != source.npos
        && !source.contains("broadcast(")
        && !source.contains("min(")
        && !source.contains("max(")
        && !source.contains("ceildiv("))
        return std::string(source);
    try {
        const auto n = Parser(source, true).parse().compile().evaluate({});
        return std::to_string(static_cast<std::int64_t>(n));
    } catch (Opaque&) {
    } catch (std::domain_error&) {}
    return std::string(source);
}
} // namespace proofline::semantics
