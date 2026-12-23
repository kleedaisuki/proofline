#include "transfer.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace proofline::ptx::registers {
namespace {
bool
lane(Scope scope) {
    return scope == Scope::Lane || scope == Scope::WarpLane;
}

Integer
narrow(const Integer& value, unsigned bits) {
    if (bits == 32)
        return static_cast<std::int32_t>(value.low());
    return Integer::word(value.low());
}

// A nonzero modular stride can still collide across the launch. The signed
// half-range bound implies the modular period bound as well: for stride s,
// |s| >= gcd(s,2^bits), so a full period traverses at least 2^bits.
void
scale(
    Value& result,
    const Value& source,
    const Integer& factor,
    unsigned bits,
    const Constants& constants,
    const Constant& addend = 0
) {
    result.scope = source.scope;
    Constant offset;
    if (source.offset && addend)
        offset = *source.offset * factor + *addend;
    if (!source.stride) {
        result.offset = offset;
        return;
    }
    const std::uint64_t raw = source.stride->low() * factor.low();
    const std::int64_t stride =
        bits == 32 ? static_cast<std::int32_t>(raw) : static_cast<std::int64_t>(raw);
    if (!stride) {
        result.scope = Scope::Cta;
        if (offset)
            result.integer = narrow(*offset, bits);
        return;
    }
    const Integer n = source.scope == Scope::WarpLane ? Integer(32)
                      : constants.max_threads && *constants.max_threads != 0
                          ? *constants.max_threads
                          : Integer(1024);
    const std::uint64_t magnitude = stride < 0 ? 0 - std::uint64_t(stride) : std::uint64_t(stride);
    const std::uint64_t limit = (std::uint64_t{1} << (bits - 1)) - 1;
    if (magnitude > limit || n > Integer::word(limit / magnitude + 1)) {
        result.scope = Scope::Divergent;
        return;
    }
    if (offset)
        result.offset = narrow(*offset, bits);
    result.stride = stride;
}

void
bitwise(const Transfer& step, Value& result, const Value& a, const Value& b, unsigned bits) {
    const bool known = a.integer && b.integer;
    result.multiply = a.multiply;
    if (step.starts("and.")) {
        if (a.integer == 0 || b.integer == 0) {
            result.scope = Scope::Cta;
            result.integer = 0;
            result.multiply.reset();
        } else if (known) {
            result.integer = *a.integer & *b.integer;
            result.scope = Scope::Cta;
        } else if (lane(result.scope))
            result.scope = Scope::Divergent;
    } else if (step.starts("shr.")) {
        if (a.axes == 1 && b.integer == 5) {
            result.scope = Scope::Warp;
            result.warp_id = true;
        } else if (known) {
            const auto shift = static_cast<std::uint32_t>(b.integer->low());
            if (step.has(".s32"))
                result.integer =
                    static_cast<std::int32_t>(a.integer->low()) >> std::min(shift, 31u);
            else if (step.has(".s64"))
                result.integer = a.integer->shift_right(std::min(shift, 63u));
            else if (shift >= bits)
                result.integer = 0;
            else if (bits == 64)
                result.integer = Integer::word(a.integer->low() >> shift);
            else
                result.integer = static_cast<std::uint32_t>(a.integer->low()) >> shift;
        } else if (lane(result.scope))
            result.scope = Scope::Divergent;
    } else if (step.starts("shl.")) {
        if (!b.integer) {
            if (lane(result.scope))
                result.scope = Scope::Divergent;
            return;
        }
        const auto shift = static_cast<std::uint32_t>(b.integer->low());
        if (shift >= bits) {
            result.integer = 0;
            result.scope = Scope::Cta;
            result.multiply.reset();
            return;
        }
        const auto factor = Integer::word(std::uint64_t{1} << shift);
        if (a.integer)
            result.integer = narrow(*a.integer * factor, bits);
        if (a.multiply && shift < 32)
            result.multiply->shift += shift;
        if (lane(a.scope))
            scale(result, a, factor, bits, step.constants);
    }
}

void
product(const Transfer& step, Value& result, const Value& a, const Value& b, unsigned bits) {
    const bool third = step.instruction.sources.size() >= 3;
    const bool mad = step.starts("mad.");
    const Value c = third ? step.operand(2) : Value{};
    result.dependent_y |= c.dependent_y;
    const Constant addend = mad && third ? c.integer : Constant(0);
    if (a.integer == 0 || b.integer == 0) {
        result.integer = addend.value_or(0);
        result.scope = Scope::Cta;
        return;
    }
    if (a.integer && b.integer && addend && (!mad || third))
        result.integer = narrow(*a.integer * *b.integer + *addend, 32);
    if (lane(a.scope) && b.integer)
        scale(result, a, *b.integer, bits, step.constants, addend);
    else if (lane(b.scope) && a.integer)
        scale(result, b, *a.integer, bits, step.constants, addend);
    if (!step.has("wide"))
        result.multiply = Product{step.site, a.integer, b.integer, addend.value_or(0), !addend};
}

bool
named(const Value& value) {
    return std::ranges::any_of(value.pointers, [](const Pointer& p) {
        return !p.symbol.starts_with('<');
    });
}

void
translate(const Transfer& step, Value& result, const Value& a, const Value& b) {
    const bool left = named(a) || (!named(b) && !a.pointers.empty());
    const Value& base = left ? a : b;
    const Value& displacement = left ? b : a;
    // OR/XOR and incompatible joins can retain a lane-dependent scope while
    // losing the affine stride. Only an exact layout can recover those cases.
    const bool private_lane =
        displacement.stride
        && ((displacement.scope == Scope::Lane && step.constants.one_dimensional)
            || (displacement.scope == Scope::WarpLane
                && step.constants.max_threads
                && *step.constants.max_threads <= 32));
    for (Pointer pointer : base.pointers) {
        if (displacement.integer && (step.starts("add.") || (step.starts("sub.") && left))) {
            if (pointer.offset)
                pointer.offset = step.starts("add.") ? *pointer.offset + *displacement.integer
                                                     : *pointer.offset - *displacement.integer;
        } else if (private_lane && !pointer.lane_private) {
            if (pointer.offset && displacement.offset)
                *pointer.offset += *displacement.offset;
            else
                pointer.offset.reset();
            pointer.lane_private = true;
            pointer.stride = displacement.stride;
        } else {
            pointer.offset.reset();
            pointer.lane_private = false;
            pointer.stride.reset();
        }
        result.pointers.insert(std::move(pointer));
    }
}

void
arithmetic(const Transfer& step, Value& result, const Value& a, const Value& b, unsigned bits) {
    const bool add = step.starts("add."), sub = step.starts("sub."), mul = step.starts("mul.");
    if (a.integer && b.integer) {
        if (add)
            result.integer = *a.integer + *b.integer;
        else if (sub)
            result.integer = *a.integer - *b.integer;
        else if (mul)
            result.integer = *a.integer * *b.integer;
    }
    if (!mul && (!a.pointers.empty() || !b.pointers.empty()))
        translate(step, result, a, b);
    else if ((lane(a.scope) && b.integer) || (lane(b.scope) && a.integer && (add || mul))) {
        const bool left = lane(a.scope) && b.integer;
        const Value& variable = left ? a : b;
        const Integer& constant = left ? *b.integer : *a.integer;
        result.scope = variable.scope;
        if (variable.offset) {
            if (add || sub) {
                result.offset = add ? *variable.offset + constant : *variable.offset - constant;
                result.stride = variable.stride;
            } else if (mul) {
                if (constant == 0) {
                    result.scope = Scope::Cta;
                    result.integer = 0;
                } else
                    scale(result, variable, constant, bits, step.constants);
            }
        }
    }
    result.multiply = a.multiply ? a.multiply : b.multiply;
    if (step.instruction.operation == Operation::Add && result.multiply && add) {
        const Constant& other = a.multiply ? b.integer : a.integer;
        if (other)
            result.multiply->addend += *other;
        else
            result.multiply->symbolic = true;
    }
    result.extended = a.extended ? a.extended : b.extended;
    if (step.instruction.operation == Operation::Arithmetic && result.extended && mul) {
        const Constant& other = a.extended ? b.integer : a.integer;
        if (other == 2 || other == 4 || other == 8 || other == 16)
            result.extended->shift += std::countr_zero(other->low());
    }
}
} // namespace

Value
Transfer::integer() const {
    const Value a = operand(0), b = operand(1);
    Value value;
    value.scope = combine(a.scope, b.scope);
    value.dependent_y = a.dependent_y || b.dependent_y;
    const unsigned bits = has("wide") || has(".s64") || has(".b64") || has(".u64") ? 64 : 32;
    if (instruction.operation == Operation::Bit)
        bitwise(*this, value, a, b, bits);
    else if (instruction.operation == Operation::Multiply)
        product(*this, value, a, b, bits);
    else
        arithmetic(*this, value, a, b, bits);
    if (bits == 32)
        value.lane_bits = binary_layout(a, b);
    if (value.integer)
        value.identity = Identity{Identity::Kind::Integer, {}};
    else if (value.scope == Scope::Cta)
        value.identity = Identity{Identity::Kind::Uniform, instruction.destinations.front(), site};
    return value;
}
} // namespace proofline::ptx::registers
