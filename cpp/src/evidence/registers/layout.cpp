#include "transfer.hpp"

#include <bit>
#include <cstdint>

namespace proofline::ptx::registers {
namespace {
using Kind = LaneBits::Kind;

bool
word(const Value& v) {
    return v.lane_bits
           && (v.lane_bits->kind == Kind::Linear || v.lane_bits->kind == Kind::Swizzled);
}

std::uint32_t
support(const LaneBits& bits) {
    std::uint32_t mask = bits.bias;
    for (const auto column : bits.columns)
        mask |= column;
    return mask;
}

LaneBits
combine_xor(LaneBits a, const LaneBits& b, Kind kind) {
    a.kind = kind;
    a.bias ^= b.bias;
    for (std::size_t i = 0; i < a.columns.size(); ++i)
        a.columns[i] ^= b.columns[i];
    return a;
}

std::optional<std::uint32_t>
literal(const Transfer& step, std::size_t operand) {
    const auto it = step.constants.integers.find(step.instruction.sources[operand]);
    if (it == step.constants.integers.end())
        return {};
    return static_cast<std::uint32_t>(it->second.low());
}
} // namespace

// Keep a compact linear transformation of the thread index through layout
// lowering. A bit permutation need not be injective until every field has
// been assembled. In particular, masked partial fields are often many-to-one.
std::optional<LaneBits>
Transfer::binary_layout(const Value& a, const Value& b) const {
    if (!a.lane_bits && !b.lane_bits)
        return {};
    const auto& op = instruction.opcode;
    if (op == "add.s32" || op == "add.u32") {
        const Value& base = word(a) ? b : a;
        const Value& offset = word(a) ? a : b;
        if (!base.lane_bits || !word(offset) || base.pointers.size() != 1)
            return {};
        // Reassociate (base + A) + B as base + (A XOR B) only when no
        // offset bit can produce a carry. The base itself stays symbolic.
        if (base.lane_bits->kind == Kind::Address) {
            if (support(*base.lane_bits) & support(*offset.lane_bits))
                return {};
        } else if (base.lane_bits->kind != Kind::Base || offset.lane_bits->kind != Kind::Swizzled)
            return {};
        return combine_xor(*base.lane_bits, *offset.lane_bits, Kind::Address);
    }
    if (word(a) && word(b) && (op == "or.b32" || op == "xor.b32")) {
        // OR is XOR only on disjoint possible-one bits.
        if (op == "or.b32" && (support(*a.lane_bits) & support(*b.lane_bits)))
            return {};
        return combine_xor(*a.lane_bits, *b.lane_bits, Kind::Swizzled);
    }
    const bool left = word(a);
    if (!left && !word(b))
        return {};
    const auto it = constants.integers.find(instruction.sources[left ? 1 : 0]);
    if (it == constants.integers.end())
        return {};
    const std::uint32_t literal = static_cast<std::uint32_t>(it->second.low());
    LaneBits result = *(left ? a : b).lane_bits;
    if (left && (op == "shl.b32" || op == "shr.u32" || op == "shr.b32")) {
        const bool shift_left = op == "shl.b32";
        const auto shift = [&](std::uint32_t word) {
            return literal >= 32 ? 0u : (shift_left ? word << literal : word >> literal);
        };
        result.bias = shift(result.bias);
        for (auto& column : result.columns)
            column = shift(column);
        if (!shift_left)
            result.kind = Kind::Swizzled;
        return result;
    }
    result.kind = Kind::Swizzled;
    if (op == "xor.b32") {
        result.bias ^= literal;
    } else if (op == "and.b32" || op == "or.b32") {
        const bool mask = op == "and.b32";
        result.bias = mask ? result.bias & literal : result.bias | literal;
        for (auto& column : result.columns)
            column &= mask ? literal : ~literal;
    } else {
        return {};
    }
    return result;
}

std::optional<LaneBits>
Transfer::negated_layout() const {
    const Value source = operand(0);
    // On the two-element subspace {0, 2^k}, negation maps the one nonzero
    // basis vector to a mask. With more bits, carries destroy linearity.
    if (!word(source) || !std::has_single_bit(support(*source.lane_bits)))
        return {};
    LaneBits result = *source.lane_bits;
    result.kind = Kind::Swizzled;
    result.bias = 0u - result.bias;
    for (auto& column : result.columns)
        column = 0u - column;
    return result;
}

std::optional<LaneBits>
Transfer::field_layout() const {
    // BF16 packing uses bfe.s32 to replicate a thread bit into a mask.
    // In-range sign extension, like extraction, is linear over the bits.
    const auto start = literal(*this, 1), width = literal(*this, 2);
    if (!start || !width || *start >= 32 || !*width || *width > 32 - *start)
        return {};
    const Value source = operand(0);
    if (!word(source))
        return {};
    const std::uint32_t mask = ~std::uint32_t{0} >> (32 - *width);
    const bool sign = instruction.opcode == "bfe.s32";
    const auto extract = [&](std::uint32_t bits) {
        const std::uint32_t field = (bits >> *start) & mask;
        return sign && (field >> (*width - 1)) ? field | ~mask : field;
    };
    LaneBits result = *source.lane_bits;
    result.kind = Kind::Swizzled;
    result.bias = extract(result.bias);
    for (auto& column : result.columns)
        column = extract(column);
    return result;
}

std::optional<LaneBits>
Transfer::predicate_layout(std::size_t slot) const {
    // Testing a whole word for zero is nonlinear. A word with just one
    // possible set bit, however, has a Boolean image; equality complements it.
    if (literal(*this, 1) != 0u)
        return {};
    const Value input = operand(0);
    if (!word(input) || !std::has_single_bit(support(*input.lane_bits)))
        return {};
    LaneBits result = *input.lane_bits;
    result.kind = Kind::Predicate;
    result.bias = (result.bias == 0) != (slot != 0);
    for (auto& column : result.columns)
        column = column != 0;
    return result;
}

std::optional<LaneBits>
Transfer::select_layout() const {
    const auto& condition = lookup(instruction.sources[2]).lane_bits;
    if (!condition || condition->kind != Kind::Predicate)
        return {};
    const auto yes = literal(*this, 0), no = literal(*this, 1);
    if (!yes || !no)
        return {};
    // selp A, B, p = B XOR (p * (A XOR B)).
    LaneBits result = *condition;
    result.kind = Kind::Swizzled;
    result.bias = result.bias ? *yes : *no;
    for (auto& column : result.columns)
        column = column ? *yes ^ *no : 0u;
    return result;
}
} // namespace proofline::ptx::registers
