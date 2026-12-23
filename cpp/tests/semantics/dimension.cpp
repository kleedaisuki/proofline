#include "proofline/semantics/dimension.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::semantics;
    assert(simplify_dimension("512 // 8") == "64");
    assert(simplify_dimension("((224 + 2 - 3) // 2) + 1") == "112");
    assert(simplify_dimension("-8 // 3") == "-3");
    assert(simplify_dimension("-8 % 3") == "1");
    assert(simplify_dimension("3 * (4 ** 2)") == "48");
    assert(simplify_dimension("-2**2") == "-4");
    assert(simplify_dimension("(-2)**2") == "4");
    assert(simplify_dimension("2 ** 3 ** 2") == "512");
    assert(simplify_dimension("2**-3") == "2**-3");
    assert(simplify_dimension("2**53") == "2**53");
    assert(simplify_dimension("scale**2") == "scale**2");
    const auto pixels = dimension_expression("channels * scale**2");
    assert(pixels && pixels->evaluate(std::array{3., 4.}) == 48.);
    assert(simplify_dimension("5 // 0") == "5 // 0");
    assert(simplify_dimension("9007199254740993 - 1") == "9007199254740993 - 1");
    assert(simplify_dimension("B*512") == "B*512");
    assert(simplify_dimension("broadcast(64, 64)") == "64");
    assert(simplify_dimension("broadcast(1, 0)") == "0");
    assert(simplify_dimension("2*ceildiv(25, 16)") == "4");
    assert(simplify_dimension("min(64, H)") == "min(64, H)");
    const auto work = dimension_expression("2*B*S*(self.dim//4) + 3");
    assert(work && work->names().size() == 3 && work->names()[2] == "self.dim");
    assert(work->evaluate(std::array{4., 128., 512.}) == 131075);
    const auto size = dimension_expression("broadcast(m, n)");
    const auto possible = dimension_expression("broadcastable(m, n)");
    assert(size && possible);
    assert(size->evaluate(std::array{1., 0.}) == 0);
    assert(size->evaluate(std::array{0., 1.}) == 0);
    assert(possible->evaluate(std::array{0., 1.}) == 1);
    assert(possible->evaluate(std::array{3., 2.}) == 0);
    assert(!dimension_expression("..."));
    assert(!dimension_expression("hidden()"));
    assert(!dimension_expression("B*"));
    assert(!dimension_expression("x.shape[-1]"));
}
