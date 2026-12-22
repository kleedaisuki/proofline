#include "proofline/expression.hpp"

#include <array>
#include <cassert>
#include <stdexcept>
#include <vector>

using proofline::expression::Expression;
using proofline::expression::Instruction;

int
main() {
    // Program frame can grow while bindings retain their original column positions.
    const std::vector<Instruction> code{
        {"load", 0},
        {"false", 6},
        {"load", 1},
        {"load", 0},
        {"/", 0},
        {"jump", 7},
        {"literal", 0}
    };
    const Expression expr("bytes / bandwidth if bandwidth else 0", {"bandwidth", "bytes"}, code);
    assert(expr.arity() == 2);
    assert(expr.evaluate(std::array{2.0, 12.0, 1.0}) == 6.0);
    assert(expr.evaluate(std::array{0.0, 12.0}) == 0.0);

    const auto rejects = [](const std::vector<Instruction>& instructions) {
        try {
            const Expression invalid("bad", {}, instructions);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(rejects({}));
    assert(rejects({{"load", 0}}));
    assert(rejects({{"jump", 0}}));
    assert(rejects({{"jump", 1.5}}));
    assert(rejects({{"foo", 0}}));
    assert(rejects({{"literal", 1}, {"chain", 2}}));
    assert(rejects({{"literal", 1}, {"false", 3}, {"literal", 2}}));
    assert(rejects({{"literal", 1}, {"preserve", 0}}));
    assert(rejects({{"literal", 1}, {"literal", 1}}));
    assert(rejects({{"literal", 1}, {"jump", 3}, {"literal", 1}}));

    std::vector<Instruction> wide(512, {"literal", 1.0});
    wide.insert(wide.end(), 511, {"+", 0});
    const Expression deep("deep stack", {}, wide);
    assert(deep.evaluate({}) == 512);
}
