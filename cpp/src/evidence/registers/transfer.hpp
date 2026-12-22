#pragma once

#include <proofline/evidence/ptx_registers.hpp>

namespace proofline::ptx::registers {
[[nodiscard]] unsigned classify(double value, double minimum);
[[nodiscard]] Scope combine(Scope a, Scope b);
[[nodiscard]] Value join(const Value& a, const Value& b);

class Transfer {
public:
    const Constants& constants;
    const Instruction& instruction;
    Site site;
    const Environment& env;

    [[nodiscard]] const Value& lookup(const std::string& name) const;
    [[nodiscard]] Value operand(std::size_t index, bool floating = false) const;
    [[nodiscard]] Source source(std::size_t index) const;

    [[nodiscard]] bool
    has(std::string_view flag) const {
        return instruction.opcode.find(flag) != std::string::npos;
    }

    [[nodiscard]] bool
    starts(std::string_view head) const {
        return instruction.opcode.starts_with(head);
    }

    [[nodiscard]] Value assign(std::size_t slot) const;

    [[nodiscard]] Value comparison(std::size_t slot) const;
    [[nodiscard]] Value integer() const;
    [[nodiscard]] std::optional<LaneBits> binary_layout(const Value& a, const Value& b) const;
    [[nodiscard]] std::optional<LaneBits> field_layout() const;
    [[nodiscard]] std::optional<LaneBits> negated_layout() const;
    [[nodiscard]] std::optional<LaneBits> predicate_layout(std::size_t slot) const;
    [[nodiscard]] std::optional<LaneBits> select_layout() const;
    [[nodiscard]] Value floating() const;
};
} // namespace proofline::ptx::registers
