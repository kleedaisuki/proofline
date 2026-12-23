#include "proofline/foundation/decimal_parse.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <string_view>

int
main() {
    using proofline::decimal::consume;
    using proofline::decimal::parse;
    std::string_view size = "1.25e+2MiB";
    assert(consume(size) == 125. && size == "MiB");
    size = "1EB";
    assert(consume(size) == 1. && size == "EB");
    // A view into an expression must stop at its own boundary.
    assert(parse(std::string_view("16384", 2)) == 16.);
    assert(parse("-.125") == -0.125);
    assert(parse("1e-5") == 1e-5);
    assert(parse("5e-324") == std::numeric_limits<double>::denorm_min());
    assert(std::signbit(parse("-0").value()));
    assert(!parse("1MiB") && !parse("1,5") && !parse("0x1p0"));
    for (const std::string_view input : {"", ".x", " 1", "+2", "1e9999", "2e-9999"}) {
        std::string_view rest = input;
        assert(!consume(rest) && rest == input);
    }
}
