#include "proofline/expression.hpp"
#include "proofline/formula.hpp"

#include <array>
#include <cassert>
#include <stdexcept>
#include <vector>

using proofline::expression::Expression;
using proofline::expression::Instruction;

int
main() {
    using proofline::expression::Formula;
    using proofline::expression::input;
    const Formula bytes = input("bytes");
    const Formula rate = input("rate");
    const Expression charge = choose(rate > 0, ceildiv(bytes, 16) / rate, 0).compile();
    assert(charge.evaluate(std::array{2., 17.}) == 1.);
    assert(charge.evaluate(std::array{0., 17.}) == 0.);
    const Expression chain = Formula::compare({"<", "<="}, {0, rate, bytes / rate}).compile();
    assert(chain.evaluate(std::array{0., 17.}) == 0.);
    assert(chain.evaluate(std::array{3., 17.}) == 1.);
    assert((rate && bytes / rate).compile().evaluate(std::array{0., 5.}) == 0.);
    assert((rate || bytes / rate).compile().evaluate(std::array{2., 5.}) == 2.);
    assert(Formula::call("max", {rate, bytes, 1}).compile().evaluate(std::array{3., 17.}) == 17.);
    assert((!rate).compile().evaluate(std::array{0.}) == 1.);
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

    const std::vector<std::string> columns{"bytes", "extra", "bandwidth"};
    const Expression rebound = expr.bind(columns);
    assert(expr.read_width() == 2 && rebound.read_width() == 3);
    const Expression first = bytes.compile().bind(columns);
    assert(first.read_width() == 1 && first.arity() == 3);
    assert(Formula(42.).compile().bind(columns).read_width() == 0);
    assert(rebound.evaluate(std::array{12.0, 0.0, 2.0}) == 6.0);
    assert(rebound.evaluate(std::array{12.0, 2.0, 0.0}) == 0.0);
    assert(expr.evaluate(std::array{2.0, 12.0}) == 6.0);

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
