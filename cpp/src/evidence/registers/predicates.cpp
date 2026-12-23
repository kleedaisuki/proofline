#include "transfer.hpp"

#include <cmath>

namespace proofline::ptx::registers {
namespace {
Test
negate(Test value) {
    switch (value.kind) {
    case Predicate::Constant:
    case Predicate::Leader:
    case Predicate::Finite:
    case Predicate::NegativeInfinity:
        value.positive = !value.positive;
        return value;
    case Predicate::ConditionalLeader:
        return {Predicate::Thread};
    case Predicate::Subset:
    case Predicate::SubsetGe:
        return {Predicate::Warp};
    default:
        return value;
    }
}

struct Boolean {
    Scope scope;
    Test test;
    std::optional<bool> known = std::nullopt;

    static Boolean
    fixed(bool value) {
        return {Scope::Cta, {Predicate::Constant, value}, value};
    }

    bool
    leader() const {
        return test.positive
               && (test.kind == Predicate::Leader || test.kind == Predicate::ConditionalLeader);
    }

    bool
    uniform() const {
        return test.kind == Predicate::Constant || test.kind == Predicate::Cta;
    }
};

enum class Modifier { Plain, And, Or, Xor };

Boolean
combine_slot(const Boolean& a, const Boolean& b, Modifier op) {
    if (op == Modifier::And) {
        if (a.known == false || b.known == false)
            return Boolean::fixed(false);
        if (a.known == true)
            return b;
        if (b.known == true)
            return a;
        if (a.leader() || b.leader()) {
            const bool exact = a.leader()
                               && b.leader()
                               && a.test.kind == Predicate::Leader
                               && b.test.kind == Predicate::Leader;
            return {
                Scope::Divergent,
                {exact ? Predicate::Leader : Predicate::ConditionalLeader,
                 true,
                 (a.leader() ? a.test.axes : 0) | (b.leader() ? b.test.axes : 0)}
            };
        }
    } else if (op == Modifier::Or) {
        if (a.known == true || b.known == true)
            return Boolean::fixed(true);
        if (a.known == false)
            return b;
        if (b.known == false)
            return a;
    } else if (a.known && b.known) {
        return Boolean::fixed(*a.known != *b.known);
    }
    if (a.uniform() && b.uniform())
        return {Scope::Cta, {Predicate::Cta}};
    if (op == Modifier::And && a.scope <= Scope::Warp && b.scope <= Scope::Warp)
        return {Scope::Warp, {Predicate::Thread}};
    return {Scope::Divergent, {Predicate::Thread}};
}

std::optional<bool>
known_comparison(const Transfer& step, std::string_view op, const Value& a, const Value& b) {
    std::strong_ordering order = std::strong_ordering::equal;
    if (a.integer && b.integer) {
        if (step.has(".u32") || step.has(".b32"))
            order = static_cast<std::uint32_t>(a.integer->low())
                    <=> static_cast<std::uint32_t>(b.integer->low());
        else if (step.has(".u64") || step.has(".b64"))
            order = a.integer->low() <=> b.integer->low();
        else if (step.has(".s32"))
            order = static_cast<std::int32_t>(a.integer->low())
                    <=> static_cast<std::int32_t>(b.integer->low());
        else
            order = *a.integer <=> *b.integer;
    } else if (step.instruction.sources[0] != step.instruction.sources[1])
        return {};
    if (op == "eq")
        return order == 0;
    if (op == "ne")
        return order != 0;
    if (op == "lt" || op == "lo")
        return order < 0;
    if (op == "le" || op == "ls")
        return order <= 0;
    if (op == "gt" || op == "hi")
        return order > 0;
    if (op == "ge" || op == "hs")
        return order >= 0;
    return {};
}

Boolean
base_test(const Transfer& step) {
    const std::string_view opcode = step.instruction.opcode;
    const auto dot = opcode.find('.');
    const auto op = dot == opcode.npos
                        ? std::string_view{}
                        : opcode.substr(dot + 1, opcode.find('.', dot + 1) - dot - 1);
    const Value a = step.operand(0), b = step.operand(1);
    if (!step.has(".f32") && !step.has(".f64") && !step.has(".f16") && !step.has(".bf16")) {
        const auto known = known_comparison(step, op, a, b);
        if (known)
            return Boolean::fixed(*known);
    } else if (a.floating == -INFINITY || b.floating == -INFINITY) {
        if (op == "eq" || op == "equ" || op == "ne" || op == "neu" || op == "gt" || op == "gtu") {
            const auto operand = step.source(b.floating && std::isinf(*b.floating) ? 0 : 1);
            return {
                Scope::Divergent,
                {Predicate::NegativeInfinity, op == "eq" || op == "equ", 0, {}, operand}
            };
        }
        return {Scope::Divergent, {}};
    }
    if (a.axes && b.integer) {
        const Integer& n = *b.integer;
        if ((op == "eq" && n == 0)
            || ((op == "lt" || op == "lo") && n == 1)
            || ((op == "le" || op == "ls") && n == 0))
            return {Scope::Divergent, {Predicate::Leader, true, a.axes}};
        if (op == "ne" && n == 0)
            return {Scope::Divergent, {Predicate::Leader, false, a.axes}};
        if (a.axes == 1 && n >= 32 && n.low() % 32 == 0) {
            if (op == "lt" || op == "lo")
                return {Scope::Warp, {Predicate::Subset, n == 32, 0, n}};
            if (op == "ge" || op == "hs")
                return {Scope::Warp, {Predicate::SubsetGe, false, 0, n}};
        }
        return {Scope::Divergent, {Predicate::Thread}};
    }
    if (a.warp_id && b.integer) {
        const Integer& n = *b.integer;
        const bool lt = op == "lt" || op == "lo";
        if ((op == "eq" && n == 0) || (lt && n == 1))
            return {Scope::Warp, {Predicate::Subset, true, 0, 32}};
        if (lt && n > 1)
            return {Scope::Warp, {Predicate::Subset, false, 0, n * 32}};
        return {Scope::Warp, {Predicate::Warp}};
    }
    if (a.scope == Scope::Cta && b.scope == Scope::Cta)
        return {Scope::Cta, {Predicate::Cta}};
    if (a.scope <= Scope::Warp && b.scope <= Scope::Warp)
        return {Scope::Warp, {Predicate::Warp}};
    return {Scope::Divergent, {Predicate::Thread}};
}

} // namespace

Value
Transfer::comparison(std::size_t slot) const {
    Value value;
    if (instruction.operation == Operation::Test) {
        value.scope = Scope::Divergent;
        const bool finite = has(".finite") || has(".number");
        if (finite || has(".infinite") || has(".nan") || has(".notanumber"))
            value.predicate = {Predicate::Finite, finite != (slot != 0), 0, {}, source(0)};
        return value;
    }
    Boolean base = base_test(*this);
    // PTX setp produces (cmp BOOL c, (!cmp) BOOL c), not complements
    // of the final result. The suppressed '_' slot retains its position.
    if (slot) {
        base.test = negate(base.test);
        if (base.known)
            base.known = !*base.known;
    }
    const Modifier op = has(".and.")   ? Modifier::And
                        : has(".or.")  ? Modifier::Or
                        : has(".xor.") ? Modifier::Xor
                                       : Modifier::Plain;
    if (op != Modifier::Plain) {
        Boolean condition{Scope::Divergent, {}};
        if (instruction.sources.size() >= 3) {
            const std::string& raw = instruction.sources[2];
            const bool invert = raw.starts_with('!');
            const Value& fact = lookup(invert ? raw.substr(1) : raw);
            condition =
                {fact.scope, invert ? negate(fact.predicate) : fact.predicate, fact.boolean};
            if (condition.known && invert)
                condition.known = !*condition.known;
            if (!condition.known && condition.test.kind == Predicate::Constant)
                condition.known = condition.test.positive;
        }
        base = combine_slot(base, condition, op);
    }
    value.scope = base.scope;
    value.predicate = base.test;
    value.boolean = base.known;
    return value;
}
} // namespace proofline::ptx::registers
