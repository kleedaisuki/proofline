#include "registers/transfer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace proofline::ptx::registers {
namespace {
constexpr unsigned
severity(Scope scope) {
    switch (scope) {
    case Scope::Cta:
        return 0;
    case Scope::Warp:
        return 1;
    case Scope::Lane:
    case Scope::WarpLane:
        return 2;
    default:
        return 3;
    }
}

void
write(Environment& env, const std::string& reg, Value candidate, bool predicated) {
    if (predicated) {
        const auto it = env.find(reg);
        if (it != env.end())
            candidate = join(*it->second, candidate);
        else {
            Value prior;
            if (!candidate.pointers.empty())
                prior.pointers.insert(Pointer{"<unknown_shared>", {}});
            candidate = join(prior, candidate);
        }
    }
    env.insert_or_assign(reg, std::make_shared<const Value>(std::move(candidate)));
}

bool
merge(Environment& state, const Environment& update) {
    bool changed = false;
    // A byte layout is a must fact: it has to be defined on every incoming
    // path, including paths on which the sparse register map lacks a key.
    const auto forget_layout = [](Fact& fact) {
        Value value = *fact;
        value.lane_bits.reset();
        fact = std::make_shared<const Value>(std::move(value));
    };
    for (auto& [name, fact] : state) {
        if (fact->lane_bits && !update.contains(name)) {
            forget_layout(fact);
            changed = true;
        }
    }
    for (const auto& [name, incoming] : update) {
        auto [it, inserted] = state.try_emplace(name, incoming);
        if (inserted) {
            if (incoming->lane_bits)
                forget_layout(it->second);
            changed = true;
        } else if (it->second != incoming) {
            Value value = join(*it->second, *incoming);
            if (value != *it->second) {
                it->second = std::make_shared<const Value>(std::move(value));
                changed = true;
            }
        }
    }
    return changed;
}

void
transfer_site(
    const Constants& constants,
    const Instruction& instruction,
    Site site,
    Environment& env
) {
    const std::vector<std::string>& dest = instruction.destinations;
    if (dest.empty())
        return;
    const Transfer transfer{constants, instruction, site, env};
    if (dest.size() == 1) {
        write(env, dest[0], transfer.assign(0), instruction.predicated);
        return;
    }
    // Both destinations of a dual predicate read the pre-instruction state,
    // even when one of the outputs aliases the input condition.
    std::vector<Value> values;
    values.reserve(dest.size());
    for (std::size_t i = 0; i < dest.size(); ++i)
        values.push_back(transfer.assign(i));
    for (std::size_t i = 0; i < dest.size(); ++i)
        if (!dest[i].empty())
            write(env, dest[i], std::move(values[i]), instruction.predicated);
}
} // namespace

Scope
combine(Scope a, Scope b) {
    return severity(a) >= severity(b) ? a : b;
}

Value
join(const Value& a, const Value& b) {
    Value value = a;
    if (a.definition != b.definition)
        value.definition.reset();
    value.scope = (severity(a.scope) == 2 && severity(b.scope) == 2 && a.scope != b.scope)
                      ? Scope::Divergent
                      : combine(a.scope, b.scope);
    if (a.integer != b.integer)
        value.integer.reset();
    if (a.boolean != b.boolean)
        value.boolean.reset();
    if (a.floating != b.floating)
        value.floating.reset();
    if (a.raw_word != b.raw_word)
        value.raw_word.reset();
    value.bit_move &= b.bit_move;
    value.classes |= b.classes;
    value.from_max |= b.from_max;
    value.infinity_difference |= b.infinity_difference;
    value.origins.insert(b.origins.begin(), b.origins.end());
    value.pointers.insert(b.pointers.begin(), b.pointers.end());
    if (a.predicate != b.predicate)
        value.predicate = {};
    if (a.identity != b.identity
        || (a.identity && a.identity->kind == Identity::Kind::Integer && !value.integer))
        value.identity.reset();
    value.axes &= b.axes;
    value.warp_id &= b.warp_id;
    if (a.offset != b.offset)
        value.offset.reset();
    if (a.stride != b.stride)
        value.stride.reset();
    if (a.lane_bits != b.lane_bits)
        value.lane_bits.reset();
    value.dependent_y |= b.dependent_y;
    if (!value.multiply)
        value.multiply = b.multiply;
    if (!value.extended)
        value.extended = b.extended;
    value.ftz_exp |= b.ftz_exp;
    return value;
}

unsigned
classify(double value, double minimum) {
    if (std::isnan(value))
        return NaN;
    if (std::isinf(value))
        return value < 0 ? NegativeInfinity : PositiveInfinity;
    if (value == 0)
        return Zero;
    return std::abs(value) < minimum ? Subnormal : Normal;
}

const Value&
Transfer::lookup(const std::string& name) const {
    static const Value empty;
    const auto it = env.find(name);
    return it == env.end() ? empty : *it->second;
}

Source
Transfer::source(std::size_t index) const {
    const std::string& name = instruction.sources.at(index);
    return {name, lookup(name).definition};
}

Value
Transfer::operand(std::size_t index, bool floating_context) const {
    const std::string& token = instruction.sources.at(index);
    Value value;
    if (token == "%tid.x" || token == "%tid.y" || token == "%tid.z" || token == "%laneid") {
        value.scope = token == "%laneid" ? Scope::WarpLane : Scope::Lane;
        if (value.scope == Scope::Lane)
            value.axes = 1u << (token.back() - 'x');
        value.offset = 0;
        value.stride = 1;
        if (token == "%tid.x" && constants.one_dimensional && !constants.shared.empty()) {
            LaneBits& bits = value.lane_bits.emplace();
            for (std::size_t bit = 0; bit < bits.columns.size(); ++bit)
                bits.columns[bit] = 1u << bit;
        }
    } else if (token == "%warpid") {
        value.scope = Scope::Warp;
        value.warp_id = true;
    } else if (
        token.starts_with("%ctaid.")
        || token.starts_with("%ntid.")
        || token.starts_with("%nctaid.")
        || token.starts_with("%gridid")
        || token.starts_with("%nwarpid")
    ) {
        value.dependent_y = token == "%ctaid.y";
        value.identity = Identity{Identity::Kind::Special, token};
    } else if (const auto i = constants.integers.find(token); i != constants.integers.end()) {
        const Integer& n = i->second;
        value.integer = n;
        if (n >= -0x80000000LL && n <= 0xffffffffLL)
            value.raw_word = static_cast<std::uint32_t>(n.low());
        value.classes = Finite;
        if (n >= -1000000000000000LL && n <= 1000000000000000LL) {
            value.floating = static_cast<double>(static_cast<std::int64_t>(n.low()));
            value.classes = classify(*value.floating, constants.minimum_normal);
        }
        value.identity = Identity{Identity::Kind::Integer, {}};
    } else if (const auto f = constants.floats.find(token); f != constants.floats.end()) {
        value.floating = f->second.first;
        value.classes = classify(*value.floating, constants.minimum_normal);
        value.identity = Identity{Identity::Kind::Floating, f->second.second};
    } else if (constants.shared.contains(token)) {
        value.pointers.insert(Pointer{token, 0});
        value.identity = Identity{Identity::Kind::Symbol, token};
        value.lane_bits.emplace().kind = LaneBits::Kind::Base;
    } else {
        value = lookup(token);
    }
    if (floating_context
        && has(".f32")
        && value.raw_word
        && (value.bit_move
            || ((token.starts_with("0x") || token.starts_with("0X"))
                && token.find_first_not_of("0123456789abcdefABCDEF", 2) == std::string::npos))) {
        value.floating = static_cast<double>(std::bit_cast<float>(*value.raw_word));
        value.classes = classify(*value.floating, constants.minimum_normal);
    }
    return value;
}

Value
Transfer::assign(std::size_t slot) const {
    const Operation op = instruction.operation;
    const std::size_t n = instruction.sources.size();
    Value value;
    if ((op == Operation::Move || op == Operation::Address) && n) {
        value = operand(0);
        if (!starts("mov.b32") && !starts("mov.s32") && !starts("mov.u32"))
            value.lane_bits.reset();
        if (op == Operation::Move) {
            if ((starts("mov.b32") || starts("mov.f32")) && value.integer && value.raw_word)
                value.bit_move = true;
            if (!value.identity && value.scope == Scope::Cta)
                value.identity =
                    Identity{Identity::Kind::Uniform, instruction.destinations[0], site};
        }
    } else if (op == Operation::Election) {
        value.scope = Scope::Divergent;
        value.predicate.kind = Predicate::Elect;
        value.predicate.argument = 0xffffffffLL;
        if (n) {
            auto it = constants.integers.find(instruction.sources[0]);
            if (it != constants.integers.end())
                value.predicate.argument = it->second;
        }
    } else if (op == Operation::Vote || op == Operation::Wait) {
        value.scope = Scope::Warp;
        value.predicate.kind = op == Operation::Vote ? Predicate::Warp : Predicate::Ready;
        if (op == Operation::Wait)
            value.predicate.operand.second = site;
    } else if ((op == Operation::Test && n) || (op == Operation::Compare && n >= 2)) {
        value = comparison(slot);
        if (instruction.opcode == "setp.eq.b32" && n == 2)
            value.lane_bits = predicate_layout(slot);
    } else if (
        (op == Operation::Select && n >= 3)
        || ((op == Operation::Maximum || op == Operation::Subtract) && n >= 2)
        || op == Operation::Float
    ) {
        value = floating();
        if (instruction.opcode == "selp.b32" && n == 3 && !value.lane_bits)
            value.lane_bits = select_layout();
    } else if (op == Operation::Convert && n) {
        const Value a = operand(0);
        value.scope = a.scope;
        value.integer = a.integer;
        value.boolean = a.boolean;
        value.floating = a.floating;
        value.raw_word = a.raw_word;
        value.bit_move = a.bit_move;
        value.offset = a.offset;
        value.stride = a.stride;
        value.classes = a.classes;
        value.pointers = a.pointers;
        value.dependent_y = a.dependent_y;
        value.identity = a.identity;
        value.extended = a.extended;
        if (a.multiply && (has("s64.s32") || has("u64.u32") || has("u64.s32") || has("s64.u32"))) {
            value.extended = a.multiply;
            value.extended->conversion = site;
        }
    } else if (
        n >= 2
        && (op == Operation::Bit
            || op == Operation::Multiply
            || op == Operation::Add
            || op == Operation::Arithmetic)
    ) {
        value = integer();
    } else {
        value.scope = op == Operation::Parameter ? Scope::Cta : Scope::Divergent;
        if (n == 3 && (instruction.opcode == "bfe.s32" || instruction.opcode == "bfe.u32"))
            value.lane_bits = field_layout();
        if (n == 1 && instruction.opcode == "neg.s32")
            value.lane_bits = negated_layout();
        if (instruction.loaded_pointer)
            value.pointers.insert(*instruction.loaded_pointer);
    }
    value.definition = site;
    return value;
}

Reaching
analyze(
    const SiteProgram& program,
    std::span<const Instruction> instructions,
    const Constants& constants,
    std::size_t budget
) {
    if (instructions.size() != program.size())
        throw std::invalid_argument("expected one register transfer per PTX instruction");
    Reaching result;
    result.inputs.resize(program.size());
    result.outgoing_constants.resize(program.exit());
    const auto transfer = [&](Block block, const Environment& entry) {
        Environment env = entry;
        for (const Site site : program.sites(block)) {
            const Instruction& ins = instructions[site];
            Environment& view = result.inputs[site];
            view.clear();
            for (const auto& name : ins.reads)
                if (const auto it = env.find(name); it != env.end())
                    view.emplace(name, it->second);
            transfer_site(constants, ins, site, env);
        }
        auto& outgoing = result.outgoing_constants[block];
        outgoing.clear();
        for (const auto& [reg, value] : env)
            if (value->integer)
                outgoing.emplace(reg, *value->integer);
        return env;
    };
    constexpr auto pass = [](Block, Block, const Environment& out) -> const Environment& {
        return out;
    };
    result.converged =
        forward_flow(program, Environment{}, budget, transfer, pass, merge).converged;
    return result;
}
} // namespace proofline::ptx::registers
