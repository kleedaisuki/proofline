#include "transfer.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::ptx::registers {

Value
Transfer::floating() const {
    Value result;
    const Operation op = instruction.operation;
    const auto n = instruction.sources.size();
    const Value a = n ? operand(0, true) : Value{}, b = n > 1 ? operand(1, true) : Value{};
    if (op == Operation::Select) {
        result = join(a, b);
        const Test& test = lookup(instruction.sources[2]).predicate;
        if (test.kind == Predicate::NegativeInfinity || test.kind == Predicate::Finite) {
            const bool unsafe =
                test.kind == Predicate::NegativeInfinity ? test.positive : !test.positive;
            const Value& replacement = unsafe ? a : b;
            const Value& guarded = unsafe ? b : a;
            const bool safe = !(replacement.classes & (NaN | NegativeInfinity))
                              && !replacement.infinity_difference;
            const bool covered =
                !guarded.infinity_difference
                || (!guarded.origins.empty()
                    && ((guarded.origins.size() == 1 && *guarded.origins.begin() == test.operand)
                        || test.operand == source(unsafe ? 1 : 0)));
            if (safe && covered) {
                result.infinity_difference = false;
                result.origins.clear();
                result.classes &= ~(NaN | NegativeInfinity);
            }
        }
        return result;
    }
    const bool risk = a.classes & b.classes & NegativeInfinity;
    result.classes = (n ? a.classes : 0) | (n > 1 ? b.classes : 0);
    if (op == Operation::Maximum) {
        if (!risk)
            result.classes &= ~NegativeInfinity;
        if (a.floating && b.floating)
            result.floating = std::max(*a.floating, *b.floating);
        result.from_max = risk;
    } else if (op == Operation::Subtract) {
        if (risk) {
            result.classes |= NaN;
            result.infinity_difference = true;
            if (!b.from_max)
                result.origins.insert(source(0));
            if (b.from_max || !a.from_max)
                result.origins.insert(source(1));
        }
        if (a.floating && b.floating)
            result.floating = *a.floating - *b.floating;
    } else {
        bool propagated = a.ftz_exp || b.ftz_exp;
        for (std::size_t i = 2; i < n; ++i) {
            const Value term = operand(i, true);
            result.classes |= term.classes;
            propagated |= term.ftz_exp;
        }
        if (!result.classes)
            result.classes = Unknown;
        if (a.floating && b.floating && std::isfinite(*a.floating) && std::isfinite(*b.floating)) {
            if (starts("mul."))
                result.floating = *a.floating * *b.floating;
            else if (starts("add."))
                result.floating = *a.floating + *b.floating;
            else if (starts("min."))
                result.floating = std::min(*a.floating, *b.floating);
            else if (starts("div.") && *b.floating != 0)
                result.floating = *a.floating / *b.floating;
        }
        if (result.floating && std::isfinite(*result.floating)) {
            result.classes = classify(*result.floating, constants.minimum_normal);
            if (has(".ftz") && has(".f32") && result.classes == Subnormal) {
                result.floating = 0.;
                result.classes |= Zero;
            }
        }
        if (starts("ex2.approx") && has(".ftz")) {
            result.classes |= Zero | Subnormal;
            result.ftz_exp = true;
        }
        if ((starts("add.") || starts("fma.") || starts("mad.")) && propagated) {
            result.classes |= Subnormal;
            result.ftz_exp = true;
        }
    }
    return result;
}
} // namespace proofline::ptx::registers
